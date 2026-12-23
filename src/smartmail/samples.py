"""Curated example messages for the SmartMail AI interactive UI."""
from __future__ import annotations

from typing import Dict, List

EXAMPLE_MESSAGES: List[Dict[str, str]] = [
    {
        "id": "legit_work",
        "label": "Work email",
        "expected": "legitimate",
        "subject": "Q3 product roadmap review",
        "body": (
            "Hi everyone,\n\n"
            "I've uploaded the updated Q3 roadmap slides ahead of Thursday's meeting. "
            "Could you review the timeline section and leave any comments before Wednesday noon? "
            "We will finalize milestones together during the call.\n\n"
            "Best regards,\nNadia"
        ),
    },
    {
        "id": "phish_bank",
        "label": "Bank phishing",
        "expected": "spam",
        "subject": "URGENT: Your PayPal account has been suspended",
        "body": (
            "Dear Valued Customer,\n\n"
            "We detected unusual sign-in activity on your account. Your access will be permanently "
            "locked within 24 hours unless you verify your identity immediately.\n\n"
            "Verify here: http://paypa1-secure-login.xyz/verify?redirect=https://example.net\n\n"
            "Thank you,\nPayPal Security Team"
        ),
    },
    {
        "id": "obfuscated_spam",
        "label": "Obfuscated spam",
        "expected": "spam",
        "subject": "Fr3e m0n3y b0nus inside!!!",
        "body": (
            "C.o.n.g.r.a.t.u.l.a.t.i.o.n.s! You won $5,000 c\u200bash! "
            "C l i c k h3r3 n0w to cl4im your fr3e prize at bit.ly/claim-now-bonus "
            "before this l1mited offer expires!!!"
        ),
    },
    {
        "id": "ip_phish",
        "label": "IP credential link",
        "expected": "spam",
        "subject": "Microsoft 365 password expires today",
        "body": (
            "Dear User, your corporate mailbox password expires today. "
            "Keep your current password by confirming your login credentials at "
            "http://192.168.45.12:8080/office365/login.php immediately."
        ),
    },
    {
        "id": "href_mismatch",
        "label": "Deceptive HTML link",
        "expected": "spam",
        "subject": "Invoice #84921 payment update",
        "body": (
            "<html><body><p>Hello, please review your overdue invoice and update billing at "
            '<a href="http://evil-billing-check.top/invoice.zip">https://paypal.com/billing</a>'
            "</p></body></html>"
        ),
    },
    {
        "id": "gibberish",
        "label": "Gibberish",
        "expected": "uncertain",
        "subject": "",
        "body": "asdfghjkl qwertyuiop zxcvbnm pqrstvwxyz bdfghjklmnp",
    },
    {
        "id": "short_msg",
        "label": "Short message",
        "expected": "uncertain",
        "subject": "",
        "body": "ok thanks",
    },
    {
        "id": "non_english",
        "label": "Non-English script",
        "expected": "uncertain",
        "subject": "",
        "body": "مرحبا، يرجى تأكيد موعد الاجتماع غدا في الساعة العاشرة صباحا مع فريق العمل.",
    },
    {
        "id": "unseen_receipt",
        "label": "Unseen receipt format",
        "expected": "legitimate",
        "subject": "Your library checkout confirmation",
        "body": (
            "Hello,\n\n"
            "This automated notice confirms you borrowed 'Designing Data-Intensive Applications' "
            "from the Central Science Library. Return date: January 18, 2027. "
            "Renew anytime at the campus circulation desk. No action is required.\n\n"
            "Central Science Library"
        ),
    },
]
