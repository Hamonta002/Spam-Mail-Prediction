"""Stage 4 (Advanced Extension): Benchmark a Hugging Face Transformer on the exact
same leak-free real email benchmark used by scripts/train_and_eval.py.

Optional dependencies (kept out of lightweight Streamlit Cloud requirements.txt):
    pip install -r requirements-transformer.txt

Run:
    python scripts/benchmark_transformer.py --model-name prajjwal1/bert-tiny --train-size 8000 --epochs 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = REPO_ROOT / "artifacts" / "metrics.json"
RANDOM_STATE = 42


def norm_key(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def ece_score(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs <= hi if hi == 1.0 else probs < hi)
        if mask.sum() > 0:
            ece += (mask.sum() / n) * abs(float(probs[mask].mean()) - float(y_true[mask].mean()))
    return float(ece)


def load_splits():
    ev = pd.read_parquet(REPO_ROOT / "data" / "raw" / "eval.parquet")
    te = pd.read_parquet(REPO_ROOT / "data" / "raw" / "test.parquet")
    for d in (ev, te):
        subj = d["subject"].fillna("").astype(str).str.strip()
        body = d["text"].fillna("").astype(str).str.strip()
        d["full_text"] = np.where(subj.str.len() > 0, "Subject: " + subj + "\n\n" + body, body)
        d["label"] = d["label"].astype(int)
        d["key"] = d["full_text"].map(norm_key)
    ev = ev[ev["key"].str.len() > 0].drop_duplicates(subset=["key"]).reset_index(drop=True)
    ev_keys = set(ev["key"])
    te = te[te["key"].str.len() > 0].drop_duplicates(subset=["key"]).copy()
    te = te[~te["key"].isin(ev_keys)].reset_index(drop=True)

    strat = ev["dataset_name"].astype(str) + "_" + ev["label"].astype(str)
    tr, val = train_test_split(
        ev[["full_text", "label", "dataset_name"]],
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=strat,
    )
    return tr.reset_index(drop=True), val.reset_index(drop=True), te[["full_text", "label"]].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="nreimers/MiniLM-L6-H384-uncased")
    parser.add_argument("--train-size", type=int, default=3200)
    parser.add_argument("--test-size", type=int, default=2000)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--unfreeze-last-layers", type=int, default=2)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | model: {args.model_name}")

    tr, val, te = load_splits()
    if args.train_size and args.train_size < len(tr):
        tr, _ = train_test_split(tr, train_size=args.train_size, random_state=RANDOM_STATE, stratify=tr["label"])
        tr = tr.reset_index(drop=True)
    if args.test_size and args.test_size < len(te):
        te_eval, _ = train_test_split(te, train_size=args.test_size, random_state=RANDOM_STATE, stratify=te["label"])
        te_eval = te_eval.reset_index(drop=True)
    else:
        te_eval = te

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=args.local_files_only)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2, local_files_only=args.local_files_only
    ).to(device)

    # Optional partial fine-tuning (speeds up CPU training dramatically while adapting top layers).
    if args.unfreeze_last_layers > 0 and device.type == "cpu":
        for p in model.parameters():
            p.requires_grad = False
        if hasattr(model, "bert"):
            layers = model.bert.encoder.layer
            for layer in layers[-args.unfreeze_last_layers :]:
                for p in layer.parameters():
                    p.requires_grad = True
            if model.bert.pooler is not None:
                for p in model.bert.pooler.parameters():
                    p.requires_grad = True
        for p in model.classifier.parameters():
            p.requires_grad = True
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_p = sum(p.numel() for p in model.parameters())
        print(f"Partial fine-tuning: top {args.unfreeze_last_layers} layers + head ({trainable:,}/{total_p:,} params)")

    class EmailDataset(Dataset):
        def __init__(self, texts, labels):
            self.encodings = tokenizer(
                list(texts),
                truncation=True,
                padding=False,
                max_length=args.max_length,
            )
            self.labels = list(labels)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            return {
                "input_ids": self.encodings["input_ids"][idx],
                "attention_mask": self.encodings["attention_mask"][idx],
                "labels": self.labels[idx],
            }

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def collate_fn(batch):
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids = [item["input_ids"] + [pad_id] * (max_len - len(item["input_ids"])) for item in batch]
        attention_mask = [item["attention_mask"] + [0] * (max_len - len(item["attention_mask"])) for item in batch]
        labels = [item["labels"] for item in batch]
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    print(f"Tokenizing train={len(tr)}, test={len(te_eval)} (max_length={args.max_length})...")
    train_ds = EmailDataset(tr["full_text"].str.slice(0, 3000), tr["label"])
    test_ds = EmailDataset(te_eval["full_text"].str.slice(0, 3000), te_eval["label"])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01
    )
    t0 = time.perf_counter()
    model.train()
    for epoch in range(1, args.epochs + 1):
        running_loss = 0.0
        t_ep = time.perf_counter()
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad()
            inputs = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**inputs)
            outputs.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(outputs.loss.item())
            if step % 25 == 0 or step == len(train_loader):
                print(
                    f"  Epoch {epoch}/{args.epochs} step {step}/{len(train_loader)} "
                    f"| loss={running_loss / step:.4f} ({time.perf_counter() - t_ep:.1f}s)",
                    flush=True,
                )
    train_seconds = time.perf_counter() - t0

    # Evaluate on held-out test set.
    model.eval()
    probs_all = []
    t_inf = time.perf_counter()
    with torch.no_grad():
        for batch in test_loader:
            labels_unused = batch.pop("labels")
            inputs = {k: v.to(device) for k, v in batch.items()}
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            probs_all.append(probs)
    inf_ms = ((time.perf_counter() - t_inf) * 1000.0) / len(te_eval)
    y_prob = np.concatenate(probs_all)
    y_true = te_eval["label"].to_numpy()
    y_pred = (y_prob >= 0.5).astype(int)
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()]
    p_clip = np.clip(y_prob, 1e-6, 1.0 - 1e-6)

    entry = {
        "model_name": args.model_name,
        "device": str(device),
        "train_rows": int(len(tr)),
        "epochs": int(args.epochs),
        "max_length": int(args.max_length),
        "train_seconds": round(train_seconds, 2),
        "inference_ms_per_msg": round(inf_ms, 3),
        "metrics": {
            "model": f"Transformer ({args.model_name})",
            "n_samples": int(len(y_true)),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
            "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
            "fpr": round(float(fp / max(1, fp + tn)), 4),
            "brier": round(float(brier_score_loss(y_true, p_clip)), 4),
            "log_loss": round(float(log_loss(y_true, p_clip, labels=[0, 1])), 4),
            "ece": round(float(ece_score(y_true, p_clip)), 4),
            "confusion_matrix": [[tn, fp], [fn, tp]],
        },
    }
    print(json.dumps(entry, indent=2))

    if METRICS_PATH.exists():
        payload = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        payload["transformer_benchmark"] = entry
        METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Updated {METRICS_PATH} with transformer_benchmark.")


if __name__ == "__main__":
    main()
