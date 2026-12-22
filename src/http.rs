//! Minimal HTTP/1.1 GET client over `std::net::TcpStream`, with `https://` support via `curl -K -`.

use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_CHUNK_LINE_BYTES: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BodyFraming {
    Empty,
    Chunked,
    ContentLength(usize),
    CloseDelimited,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChunkStatus {
    Incomplete,
    Complete,
    Malformed,
}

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

/// Parse `Transfer-Encoding` and `Content-Length` headers into one consistent framing mode.
/// Per RFC 9112 §6.3, `Transfer-Encoding: chunked` takes precedence over `Content-Length`.
fn parse_body_framing<'a>(lines: impl Iterator<Item = &'a str>) -> Option<BodyFraming> {
    let mut is_chunked = false;
    let mut content_len: Option<usize> = None;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let name_low = name.trim().to_ascii_lowercase();
        if name_low == "transfer-encoding" {
            if value
                .split(',')
                .any(|tok| tok.trim().eq_ignore_ascii_case("chunked"))
            {
                is_chunked = true;
            }
        } else if name_low == "content-length" {
            for part in value.split(',') {
                let trimmed = part.trim();
                if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                let parsed = trimmed.parse::<usize>().ok()?;
                if let Some(prev) = content_len {
                    if prev != parsed {
                        return None;
                    }
                } else {
                    content_len = Some(parsed);
                }
            }
        }
    }
    if is_chunked {
        Some(BodyFraming::Chunked)
    } else if let Some(cl) = content_len {
        Some(BodyFraming::ContentLength(cl))
    } else {
        Some(BodyFraming::CloseDelimited)
    }
}

/// Inspect an HTTP/1.1 chunked body buffer without allocating.
fn chunked_body_status(raw: &[u8]) -> ChunkStatus {
    let mut pos = 0;
    while pos < raw.len() {
        let Some(line_end) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            return if raw.len() - pos > MAX_CHUNK_LINE_BYTES {
                ChunkStatus::Malformed
            } else {
                ChunkStatus::Incomplete
            };
        };
        if line_end > MAX_CHUNK_LINE_BYTES {
            return ChunkStatus::Malformed;
        }
        let Ok(size_line) = std::str::from_utf8(&raw[pos..pos + line_end]) else {
            return ChunkStatus::Malformed;
        };
        let hex = size_line.split(';').next().unwrap_or("").trim();
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return ChunkStatus::Malformed;
        }
        let Ok(size) = usize::from_str_radix(hex, 16) else {
            return ChunkStatus::Malformed;
        };
        pos += line_end + 2;
        if size == 0 {
            let rest = &raw[pos..];
            if rest.starts_with(b"\r\n") || rest.windows(4).any(|w| w == b"\r\n\r\n") {
                return ChunkStatus::Complete;
            }
            if rest.len() > MAX_HEADER_BYTES {
                return ChunkStatus::Malformed;
            }
            return ChunkStatus::Incomplete;
        }
        let Some(payload_end) = pos.checked_add(size) else {
            return ChunkStatus::Malformed;
        };
        let Some(next) = payload_end.checked_add(2) else {
            return ChunkStatus::Malformed;
        };
        if next > raw.len() {
            return ChunkStatus::Incomplete;
        }
        if &raw[payload_end..next] != b"\r\n" {
            return ChunkStatus::Malformed;
        }
        pos = next;
    }
    ChunkStatus::Incomplete
}

/// Strictly decode an HTTP/1.1 chunked body; returns `None` on truncation or malformed delimiters.
fn decode_chunked(raw: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(raw.len());
    let mut pos = 0;
    while pos < raw.len() {
        let line_end = raw[pos..].windows(2).position(|w| w == b"\r\n")?;
        if line_end > MAX_CHUNK_LINE_BYTES {
            return None;
        }
        let size_line = std::str::from_utf8(&raw[pos..pos + line_end]).ok()?;
        let hex = size_line.split(';').next()?.trim();
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let size = usize::from_str_radix(hex, 16).ok()?;
        pos += line_end + 2;
        if size == 0 {
            let rest = &raw[pos..];
            if rest.starts_with(b"\r\n") || rest.windows(4).any(|w| w == b"\r\n\r\n") {
                return Some(out);
            }
            return None;
        }
        let payload_end = pos.checked_add(size)?;
        let next = payload_end.checked_add(2)?;
        if next > raw.len() || &raw[payload_end..next] != b"\r\n" {
            return None;
        }
        out.extend_from_slice(&raw[pos..payload_end]);
        pos = next;
    }
    None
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
    let deadline = Instant::now() + timeout;
    let addr: SocketAddr = (host.as_str(), port).to_socket_addrs().ok()?.next()?;
    let rem = deadline.saturating_duration_since(Instant::now());
    if rem.is_zero() {
        return None;
    }
    let mut stream = TcpStream::connect_timeout(&addr, rem).ok()?;
    let _ = stream.set_nodelay(true);
    let rem = deadline.saturating_duration_since(Instant::now());
    if rem.is_zero() {
        return None;
    }
    let _ = stream.set_write_timeout(Some(rem));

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

    // Read incrementally under an overall deadline and return immediately once Content-Length
    // or a complete chunked terminator arrives (avoids waiting an extra SSH RTT for TCP FIN).
    let mut buf = Vec::with_capacity(16384);
    let mut tmp = [0u8; 8192];
    let mut hdr_start: usize = 0;
    let mut hdr_scan: usize = 0;
    let mut parsed: Option<(usize, BodyFraming)> = None;

    loop {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return None;
        }
        let _ = stream.set_read_timeout(Some(rem));
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                while parsed.is_none() {
                    let search_from = hdr_scan.saturating_sub(3).max(hdr_start);
                    if let Some(rel) = buf[search_from..].windows(4).position(|w| w == b"\r\n\r\n") {
                        let end = search_from + rel;
                        if end - hdr_start > MAX_HEADER_BYTES {
                            return None;
                        }
                        let hdr_text = std::str::from_utf8(&buf[hdr_start..end]).ok()?;
                        let mut lines = hdr_text.lines();
                        let status_line = lines.next()?;
                        let status_code: u16 =
                            status_line.split_whitespace().nth(1)?.parse().ok()?;
                        if (100..200).contains(&status_code) {
                            // Consume informational 1xx header block (e.g. 100 Continue, 103 Early Hints)
                            hdr_start = end + 4;
                            hdr_scan = hdr_start;
                            continue;
                        }
                        if !(200..400).contains(&status_code) {
                            return None;
                        }
                        let framing = if status_code == 204 || status_code == 304 {
                            BodyFraming::Empty
                        } else {
                            parse_body_framing(lines)?
                        };
                        if let BodyFraming::ContentLength(cl) = framing {
                            if cl > MAX_BODY_BYTES {
                                return None;
                            }
                        }
                        parsed = Some((end + 4, framing));
                    } else {
                        if buf.len() - hdr_start > MAX_HEADER_BYTES {
                            return None;
                        }
                        hdr_scan = buf.len();
                        break;
                    }
                }
                if let Some((body_start, framing)) = parsed {
                    let body = &buf[body_start..];
                    if body.len() > MAX_BODY_BYTES + MAX_HEADER_BYTES {
                        return None;
                    }
                    match framing {
                        BodyFraming::Empty => break,
                        BodyFraming::ContentLength(cl) => {
                            if body.len() >= cl {
                                break;
                            }
                        }
                        BodyFraming::Chunked => match chunked_body_status(body) {
                            ChunkStatus::Complete => break,
                            ChunkStatus::Malformed => return None,
                            ChunkStatus::Incomplete => {}
                        },
                        BodyFraming::CloseDelimited => {}
                    }
                }
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }

    let (body_start, framing) = parsed?;
    let body = &buf[body_start..];
    match framing {
        BodyFraming::Empty => Some(String::new()),
        BodyFraming::Chunked => {
            let decoded = decode_chunked(body)?;
            Some(String::from_utf8_lossy(&decoded).into_owned())
        }
        BodyFraming::ContentLength(cl) => {
            if body.len() < cl {
                return None;
            }
            Some(String::from_utf8_lossy(&body[..cl]).into_owned())
        }
        BodyFraming::CloseDelimited => Some(String::from_utf8_lossy(body).into_owned()),
    }
}

pub fn get_json(url: &str, timeout: Duration, bearer: Option<&str>) -> Option<serde_json::Value> {
    let text = get_text(url, timeout, bearer)?;
    serde_json::from_str(&text).ok()
}
