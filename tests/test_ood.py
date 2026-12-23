from smartmail.ood import OODDetector


def _fit_sample_detector() -> OODDetector:
    corpus = [
        "Hi team please review the attached quarterly financial report before Friday meeting.",
        "Thank you for sending the updated thesis draft with the methodology section and figures.",
        "Urgent notification your account requires verification please confirm your password now.",
        "Limited time offer receive a discount on your annual subscription renewal today.",
        "Hello everyone the sprint planning call is rescheduled to Monday at ten in the morning.",
        "Good morning I reserved the conference room for our project presentation next Tuesday.",
    ] * 25
    return OODDetector().fit(corpus)


def test_flags_empty_and_symbols():
    det = _fit_sample_detector()
    r_empty = det.assess("", "", tfidf_known_terms=0)
    assert r_empty.is_ood is True
    assert r_empty.is_too_short is True

    r_sym = det.assess("123456 !@#$%^", "123456 !@#$%^", tfidf_known_terms=0)
    assert r_sym.is_ood is True
    assert r_sym.is_gibberish is True


def test_flags_gibberish_keyboard_mash_and_repetition():
    det = _fit_sample_detector()
    for txt in [
        "asdfghjkl qwertyuiop zxcvbnm",
        "aaaaa bbbbb ccccc ddddd",
        "xqzvwr bklmnpf ghtrydc zxcvbq",
        "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor.",
    ]:
        r = det.assess(txt, txt.lower(), tfidf_known_terms=0)
        assert r.is_ood is True, f"Expected OOD for {txt!r}, got {r}"


def test_flags_short_and_non_english():
    det = _fit_sample_detector()
    assert det.assess("hi", "hi", tfidf_known_terms=1).is_too_short is True
    assert det.assess("ok", "ok", tfidf_known_terms=1).is_ood is True

    r_ar = det.assess("مرحبا يرجى تأكيد موعد الاجتماع غدا صباحا", "مرحبا", tfidf_known_terms=0)
    assert r_ar.is_non_english_script is True
    assert r_ar.is_ood is True


def test_accepts_normal_english_email():
    det = _fit_sample_detector()
    msg = "Hi team, please review the updated project report and confirm our Friday meeting time."
    r = det.assess(msg, msg.lower(), tfidf_known_terms=8)
    assert r.is_ood is False
    assert r.is_gibberish is False
