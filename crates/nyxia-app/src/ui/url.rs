/// Validate that `url` is a clean `https://` URL without shell/control characters.
pub fn validate_https_url(url: &str) -> Result<&str, String> {
    let rest = url
        .strip_prefix("https://")
        .ok_or_else(|| "Only https:// URLs are permitted.".to_string())?;
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    if host.is_empty() {
        return Err("URL host must not be empty.".to_string());
    }
    for ch in url.chars() {
        if ch.is_ascii_control() || ch.is_whitespace() {
            return Err("URL contains invalid control or whitespace characters.".to_string());
        }
        if matches!(ch, '"' | '\'' | '`' | '\\') {
            return Err(format!("URL contains disallowed character '{ch}'."));
        }
    }
    Ok(url)
}

/// Open an external `https://` URL in the user's default browser without invoking a shell.
pub fn open_external_https_url(url: &str) -> Result<(), String> {
    let validated = validate_https_url(url)?;

    #[cfg(target_os = "windows")]
    let spawn_res = std::process::Command::new("rundll32.exe")
        .args(["url.dll,FileProtocolHandler", validated])
        .spawn();

    #[cfg(target_os = "linux")]
    let spawn_res = std::process::Command::new("xdg-open")
        .arg(validated)
        .spawn();

    #[cfg(target_os = "macos")]
    let spawn_res = std::process::Command::new("open").arg(validated).spawn();

    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    let spawn_res: std::io::Result<std::process::Child> = Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "unsupported platform for external URL launch",
    ));

    spawn_res
        .map(|_| ())
        .map_err(|e| format!("Failed to launch browser: {e}"))
}
