from smartmail.url_analyzer import analyze_urls, defang_url


def test_defang_url():
    assert defang_url("http://evil.xyz/login") == "hxxp://evil[.]xyz/login"
    assert defang_url("https://sub.bad.top/a/b") == "hxxps://sub[.]bad[.]top/a/b"


def test_ip_address_and_port():
    summary = analyze_urls("Login at http://192.168.1.50:8080/login.php now")
    assert summary.url_count == 1
    assert summary.has_ip_url is True
    assert summary.max_risk_score >= 70
    assert "non_standard_port" in summary.findings[0].flags


def test_brand_spoofing_and_suspicious_tld():
    summary = analyze_urls("Verify: http://paypa1-secure-login.xyz/verify?redirect=https://evil.org")
    assert summary.has_brand_spoof is True
    assert summary.has_suspicious_tld is True
    assert "open_redirect" in summary.findings[0].flags
    assert summary.overall_risk_level == "critical"


def test_subdomain_spoofing():
    summary = analyze_urls("Check http://dhl.com.parcel-reschedule.click/confirm")
    assert summary.has_brand_spoof is True
    assert summary.has_suspicious_tld is True


def test_defanged_typosquat():
    summary = analyze_urls("Use hxxp://arnazon-security-check[.]icu/auth")
    assert summary.url_count == 1
    assert summary.has_brand_spoof is True
    assert summary.max_risk_score >= 70


def test_html_href_mismatch_and_zip_download():
    msg = '<a href="http://evil-check.top/invoice.zip">https://chase.com/billing</a>'
    summary = analyze_urls(msg)
    assert summary.has_display_mismatch is True
    assert "dangerous_file_extension" in summary.findings[0].flags
    assert summary.overall_risk_level == "critical"


def test_shortener_and_userinfo_at_trick():
    s1 = analyze_urls("Claim at https://bit.ly/claim-now")
    assert s1.has_shortener is True
    assert s1.max_risk_score >= 25

    s2 = analyze_urls("Go to https://trusted.com@evil-login.xyz/reset")
    assert "userinfo_at_trick" in s2.findings[0].flags
    assert s2.max_risk_score >= 70


def test_official_https_link_stays_low_risk():
    summary = analyze_urls("Docs available at https://github.com/Hamonta002/Spam-Mail-Prediction")
    assert summary.url_count == 1
    assert summary.max_risk_score < 20
    assert summary.overall_risk_level == "low"


def test_malformed_ipv6_and_port_do_not_crash():
    summary = analyze_urls("Broken links: http://[bad::ipv6::url/test and http://example.com:99999/a")
    assert summary.url_count >= 1

