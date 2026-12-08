//! Minimal HTTP/1.1 GET client over `std::net::TcpStream`, with `https://` support via `curl -K -`.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::process::{Command, Stdio};
use std::time::Duration;

/// Parse `http://host:port/path` into `(host, port, path)`.
fn parse_http_url(url: &str) -> Option<(String, u16, String)> {
    let rest = url.strip_prefix("http://")?;
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let (host, port) = if let Some(stripped) = host_port.strip_prefix('[') {
        let end = stripped.find(']')?;
        let h = &stripped[..end];
        let after = &stripped[end + 1..];
        let p = after
            .strip_prefix(':')
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(80);
        (h.to_string(), p)
    } else if let Some(colon) = host_port.rfind(':') {
        let h = &host_port[..colon];
        let p = host_port[colon + 1..].parse::<u16>().ok()?;
        (h.to_string(), p)
    } else {
        (host_port.to_string(), 80)
    };
    Some((host, port, path.to_string()))
}

fn decode_chunked(raw: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(raw.len());
    let mut pos = 0;
    while pos < raw.len() {
        let line_end = raw[pos..].windows(2).position(|w| w == b"\r\n")?;
        let size_line = std::str::from_utf8(&raw[pos..pos + line_end]).ok()?;
        let hex = size_line.split(';').next()?.trim();
        let size = usize::from_str_radix(hex, 16).ok()?;
        pos += line_end + 2;
        if size == 0 {
            break;
        }
        if pos + size > raw.len() {
            out.extend_from_slice(&raw[pos..]);
            break;
        }
        out.extend_from_slice(&raw[pos..pos + size]);
        pos += size;
        if raw.get(pos..pos + 2) == Some(b"\r\n") {
            pos += 2;
        }
    }
    Some(out)
}

/// Fast TCP connect check for port scanning.
pub fn port_open(host: &str, port: u16, timeout: Duration) -> bool {
    let Ok(addrs) = (host, port).to_socket_addrs() else {
        return false;
    };
    for addr in addrs {
        if TcpStream::connect_timeout(&addr, timeout).is_ok() {
            return true;
        }
    }
    false
}

/// Perform an HTTPS GET via system `curl`, passing URL and Bearer token over stdin (`-K -`)
/// so credentials never appear in process arguments or `ps`.
fn get_https_text(url: &str, timeout: Duration, bearer: Option<&str>) -> Option<String> {
    let max_time = format!("{:.2}", timeout.as_secs_f64().max(0.5));
    let mut child = Command::new("curl")
        .args(["-fsSL", "--max-time", &max_time, "-K", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    if let Some(mut stdin) = child.stdin.take() {
        let escaped_url = url.replace('\\', "\\\\").replace('"', "\\\"");
        let _ = writeln!(stdin, "url = \"{escaped_url}\"");
        let _ = writeln!(stdin, "header = \"User-Agent: infertop\"");
        let _ = writeln!(stdin, "header = \"Accept: */*\"");
        if let Some(tok) = bearer {
            let clean = tok.trim().replace(['\r', '\n'], "");
            if !clean.is_empty() {
                let escaped_tok = clean.replace('\\', "\\\\").replace('"', "\\\"");
                let _ = writeln!(stdin, "header = \"Authorization: Bearer {escaped_tok}\"");
            }
        }
    }

    let output = child.wait_with_output().ok()?;
    if !output.status.success() || output.stdout.is_empty() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Perform an HTTP/HTTPS GET and return the UTF-8 response body on 2xx/3xx.
pub fn get_text(url: &str, timeout: Duration, bearer: Option<&str>) -> Option<String> {
    if url.starts_with("https://") {
        return get_https_text(url, timeout, bearer);
    }

    let (host, port, path) = parse_http_url(url)?;
    let addr: SocketAddr = (host.as_str(), port).to_socket_addrs().ok()?.next()?;
    let mut stream = TcpStream::connect_timeout(&addr, timeout).ok()?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let auth_line = match bearer.map(str::trim).filter(|s| !s.is_empty()) {
        Some(tok) => {
            let clean = tok.replace(['\r', '\n'], "");
            format!("Authorization: Bearer {clean}\r\n")
        }
        None => String::new(),
    };

    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUser-Agent: infertop\r\nAccept: */*\r\n{auth_line}Connection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).ok()?;

    let mut buf = Vec::with_capacity(8192);
    let _ = stream.read_to_end(&mut buf);
    if buf.is_empty() {
        return None;
    }

    let hdr_end = buf.windows(4).position(|w| w == b"\r\n\r\n")?;
    let hdr_text = std::str::from_utf8(&buf[..hdr_end]).ok()?;
    let status_line = hdr_text.lines().next()?;
    let status_code: u16 = status_line.split_whitespace().nth(1)?.parse().ok()?;
    if status_code >= 400 {
        return None;
    }

    let is_chunked = hdr_text.lines().any(|line| {
        let low = line.to_ascii_lowercase();
        low.starts_with("transfer-encoding:") && low.contains("chunked")
    });

    let body = &buf[hdr_end + 4..];
    if is_chunked {
        let decoded = decode_chunked(body)?;
        Some(String::from_utf8_lossy(&decoded).into_owned())
    } else {
        Some(String::from_utf8_lossy(body).into_owned())
    }
}

pub fn get_json(url: &str, timeout: Duration, bearer: Option<&str>) -> Option<serde_json::Value> {
    let text = get_text(url, timeout, bearer)?;
    serde_json::from_str(&text).ok()
}
