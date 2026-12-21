use super::validate_https_url;

#[test]
fn validate_https_url_accepts_github_issue_url() {
    let url = "https://github.com/jdominick05/nyxia/issues/new?template=hardware_report.yml";
    assert_eq!(validate_https_url(url), Ok(url));
}

#[test]
fn validate_https_url_rejects_unsafe_or_malformed_urls() {
    assert!(validate_https_url("http://github.com/jdominick05/nyxia").is_err());
    assert!(validate_https_url("file:///C:/Windows/System32/calc.exe").is_err());
    assert!(validate_https_url("https://").is_err());
    assert!(validate_https_url("https://github.com/foo bar").is_err());
    assert!(validate_https_url("https://github.com/foo\"bar").is_err());
    assert!(validate_https_url("https://github.com/foo'bar").is_err());
    assert!(validate_https_url("https://github.com/foo`bar").is_err());
    assert!(validate_https_url("https://github.com/foo\\bar").is_err());
    assert!(validate_https_url("https://github.com/foo\nbar").is_err());
}
