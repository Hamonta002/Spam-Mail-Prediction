from smartmail.preprocessing import clean_and_validate_email, normalize_for_model


def test_empty_and_none_safe():
    res = clean_and_validate_email(None, subject=None)
    assert res.normalized_text == ""
    assert res.plain_text == ""

    res2 = clean_and_validate_email("   \n\t  ")
    assert res2.normalized_text == ""


def test_deleet_obfuscation():
    res = clean_and_validate_email("Fr3e m0n3y c1ick h3r3 n0w!!!")
    assert "free" in res.normalized_text
    assert "money" in res.normalized_text
    assert "click" in res.normalized_text
    assert "here" in res.normalized_text
    assert len(res.leet_replacements) >= 3


def test_separator_and_spaced_obfuscation():
    res = clean_and_validate_email("C.o.n.g.r.a.t.u.l.a.t.i.o.n.s! c l i c k here")
    assert "congratulations" in res.normalized_text
    assert "click" in res.normalized_text
    assert res.separator_obfuscations
    assert res.spaced_obfuscations


def test_invisible_and_homoglyph_cleaning():
    # Uses zero-width space + Cyrillic 'а' inside 'Pаypаl'
    res = clean_and_validate_email("U\u200br\u200bg\u200be\u200bn\u200bt: Pаypаl verification")
    assert res.invisible_char_count >= 5
    assert res.homoglyph_count >= 2
    assert "paypal" in res.normalized_text
    assert "urgent" in res.normalized_text


def test_sentinelization_and_html_stripping():
    html = (
        "<html><body><script>alert(1)</script>"
        "<p>Pay $500 via https://evil.xyz/login or email a@b.com #12345</p></body></html>"
    )
    res = clean_and_validate_email(html)
    assert res.has_html is True
    assert "alert" not in res.plain_text
    assert "__URL__" in res.normalized_text
    assert "__EMAIL__" in res.normalized_text
    assert "__MONEY__" in res.normalized_text
    assert "__NUM__" in res.normalized_text


def test_normal_words_not_mangled():
    norm = normalize_for_model("Q3 financial report meeting on 2nd Friday at 10am with v2 slides.")
    assert "financial" in norm
    assert "report" in norm
    assert "meeting" in norm
    assert "v2" in norm
