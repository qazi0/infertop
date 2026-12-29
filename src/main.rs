//! CLI entry point for infertop.

use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::thread;
use std::time::{Duration, Instant};

use infertop::backends::{
    discover_servers, fetch_static_metadata, normalize_url, poll_server, DEFAULT_PORTS,
};
use infertop::config::load_config;
use infertop::models::TrackerState;
use infertop::render::{compose_cards, display_width, render_card, resolve_layout};
use infertop::term::{terminal_size, wait_for_key, Key, TerminalGuard};
use infertop::themes::{get_theme, next_theme};

const VERSION: &str = env!("CARGO_PKG_VERSION");

struct CliArgs {
    urls: Vec<String>,
    ports: Option<Vec<u16>>,
    theme: Option<String>,
    interval: Option<f64>,
    max_tps: Option<f64>,
    titles: Vec<String>,
    compact: Option<bool>,
    layout: Option<String>,
    once: bool,
    no_color: Option<bool>,
    config: Option<PathBuf>,
    api_key: Option<String>,
    api_key_file: Option<String>,
    timeout: f64,
}

fn print_help() {
    println!(
        "infertop {VERSION} - Lightweight terminal monitor for live LLM inference servers\n\
         \n\
         USAGE:\n\
         \x20   infertop [OPTIONS]\n\
         \n\
         OPTIONS:\n\
         \x20   --url <URL|PORT>      Target server URL or port (repeatable, http:// or https://)\n\
         \x20   --api-key <TOKEN>     Bearer token for authenticated endpoints (or INFERTOP_API_KEY)\n\
         \x20   --api-key-file <PATH> File containing Bearer token (e.g. ~/.config/conduit/key)\n\
         \x20   --ports <LIST>        Comma-separated local ports for auto-discovery\n\
         \x20   --theme <NAME>        Theme: midnight (default), emerald, amber, mono\n\
         \x20   --interval <SECS>     Refresh interval in seconds (default: 0.5)\n\
         \x20   --max-tps <NUM>       Maximum tok/s scale for the speedometer bar\n\
         \x20   --title <TEXT>        Custom card title (repeatable, matched to --url)\n\
         \x20   --compact             Compact card mode\n\
         \x20   --layout <MODE>       Multi-server layout: auto, stack, or grid\n\
         \x20   --once                Render a single snapshot and exit\n\
         \x20   --no-color            Disable ANSI colors (also respects NO_COLOR)\n\
         \x20   --config <PATH>       Path to TOML config file\n\
         \x20   --timeout <SECS>      HTTP poll timeout in seconds (default: 4.0)\n\
         \x20   -V, --version         Print version\n\
         \x20   -h, --help            Print help"
    );
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let mut args = CliArgs {
        urls: Vec::new(),
        ports: None,
        theme: None,
        interval: None,
        max_tps: None,
        titles: Vec::new(),
        compact: None,
        layout: None,
        once: false,
        no_color: None,
        config: None,
        api_key: None,
        api_key_file: None,
        timeout: 4.0,
    };

    let mut iter = env::args().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(None);
            }
            "-V" | "--version" => {
                println!("infertop {VERSION}");
                return Ok(None);
            }
            "--once" => args.once = true,
            "--compact" => args.compact = Some(true),
            "--no-color" => args.no_color = Some(true),
            "--url" => {
                let v = iter.next().ok_or("--url requires a value")?;
                args.urls.push(v);
            }
            "--title" => {
                let v = iter.next().ok_or("--title requires a value")?;
                args.titles.push(v);
            }
            "--ports" => {
                let v = iter.next().ok_or("--ports requires a value")?;
                let mut parsed = Vec::new();
                for part in v.split(',') {
                    let p = part.trim();
                    if !p.is_empty() {
                        parsed.push(
                            p.parse::<u16>()
                                .map_err(|_| format!("invalid port '{p}' in --ports"))?,
                        );
                    }
                }
                args.ports = Some(parsed);
            }
            "--theme" => {
                args.theme = Some(iter.next().ok_or("--theme requires a value")?);
            }
            "--interval" => {
                let v = iter.next().ok_or("--interval requires a value")?;
                let secs = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --interval '{v}'"))?;
                if secs <= 0.0 {
                    return Err("--interval must be greater than 0".to_string());
                }
                args.interval = Some(secs);
            }
            "--max-tps" => {
                let v = iter.next().ok_or("--max-tps requires a value")?;
                let n = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --max-tps '{v}'"))?;
                if n <= 0.0 {
                    return Err("--max-tps must be greater than 0".to_string());
                }
                args.max_tps = Some(n);
            }
            "--layout" => {
                let v = iter.next().ok_or("--layout requires a value")?;
                if !matches!(v.as_str(), "auto" | "stack" | "grid") {
                    return Err(format!("invalid --layout '{v}' (use auto, stack, or grid)"));
                }
                args.layout = Some(v);
            }
            "--config" => {
                let v = iter.next().ok_or("--config requires a value")?;
                args.config = Some(PathBuf::from(v));
            }
            "--api-key" => {
                args.api_key = Some(iter.next().ok_or("--api-key requires a value")?);
            }
            "--api-key-file" => {
                args.api_key_file = Some(iter.next().ok_or("--api-key-file requires a value")?);
            }
            "--timeout" => {
                let v = iter.next().ok_or("--timeout requires a value")?;
                let secs = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --timeout '{v}'"))?;
                if secs <= 0.0 {
                    return Err("--timeout must be greater than 0".to_string());
                }
                args.timeout = secs;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    Ok(Some(args))
}

fn expand_tilde(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/") {
        if let Ok(home) = env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(path)
}

fn resolve_bearer(
    cli_key: Option<&str>,
    cli_file: Option<&str>,
    cfg_key: Option<&str>,
    cfg_file: Option<&str>,
) -> Result<Option<String>, String> {
    if let Some(k) = cli_key.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok(Some(k.to_string()));
    }
    if let Some(path) = cli_file {
        let p = expand_tilde(path);
        let raw = fs::read_to_string(&p)
            .map_err(|e| format!("failed to read --api-key-file {}: {e}", p.display()))?;
        let trimmed = raw.trim();
        return Ok((!trimmed.is_empty()).then(|| trimmed.to_string()));
    }
    if let Ok(env_k) = env::var("INFERTOP_API_KEY") {
        let trimmed = env_k.trim();
        if !trimmed.is_empty() {
            return Ok(Some(trimmed.to_string()));
        }
    }
    if let Some(k) = cfg_key.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok(Some(k.to_string()));
    }
    if let Some(path) = cfg_file {
        let p = expand_tilde(path);
        let raw = fs::read_to_string(&p)
            .map_err(|e| format!("failed to read api_key_file {}: {e}", p.display()))?;
        let trimmed = raw.trim();
        return Ok((!trimmed.is_empty()).then(|| trimmed.to_string()));
    }
    Ok(None)
}

fn enrich_static_metadata(trackers: &mut [TrackerState], timeout: Duration, bearer: Option<&str>) {
    for tr in trackers {
        if tr.metadata_fetched {
            continue;
        }
        let Some(ref backend) = tr.backend else {
            continue;
        };
        let needs_model = tr
            .last_snapshot
            .as_ref()
            .is_some_and(|s| s.model == "unknown");
        if needs_model || matches!(backend.as_str(), "sglang" | "vllm" | "tessera") {
            let meta = fetch_static_metadata(&tr.url, backend, timeout, bearer);
            tr.cached_model = meta.model.clone();
            tr.cached_subtitle = meta.subtitle.clone();
            tr.cached_max_ctx = meta.max_ctx;
            if let Some(ref mut snap) = tr.last_snapshot {
                if snap.model == "unknown" {
                    if let Some(m) = meta.model {
                        snap.model = m;
                    }
                }
                if snap.subtitle_extra.is_empty() {
                    if let Some(s) = meta.subtitle {
                        snap.subtitle_extra = s;
                    }
                }
                if snap.max_context_tokens.is_none() {
                    snap.max_context_tokens = meta.max_ctx;
                }
            }
        }
        tr.metadata_fetched = true;
    }
}

fn poll_all(
    trackers: &mut [TrackerState],
    timeout: Duration,
    start: Instant,
    bearer: Option<&str>,
) {
    if trackers.len() == 1 {
        let tr = &mut trackers[0];
        let snap = poll_server(&tr.url, tr.backend.as_deref(), timeout, bearer);
        let now = start.elapsed().as_secs_f64();
        tr.update(snap, now);
        return;
    }

    let targets: Vec<(String, Option<String>)> = trackers
        .iter()
        .map(|tr| (tr.url.clone(), tr.backend.clone()))
        .collect();

    let results = thread::scope(|s| {
        let handles: Vec<_> = targets
            .into_iter()
            .map(|(url, hint)| {
                s.spawn(move || {
                    let snap = poll_server(&url, hint.as_deref(), timeout, bearer);
                    (snap, start.elapsed().as_secs_f64())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("poll worker panicked"))
            .collect::<Vec<_>>()
    });

    for (tr, (snap, now)) in trackers.iter_mut().zip(results) {
        tr.update(snap, now);
    }
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(Some(a)) => a,
        Ok(None) => return ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("infertop: {e}");
            return ExitCode::from(2);
        }
    };

    let cfg = load_config(args.config.as_deref());

    let theme_name = args.theme.as_deref().unwrap_or(&cfg.theme);
    let interval = args.interval.unwrap_or(cfg.interval);
    let max_tps = args.max_tps.or(cfg.max_tps);
    let mut compact = args.compact.unwrap_or(cfg.compact);
    let mut layout = args.layout.unwrap_or(cfg.layout);
    let env_no_color = env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty());
    let no_color = args.no_color.unwrap_or(cfg.no_color || env_no_color);
    let timeout = Duration::from_secs_f64(args.timeout);

    let mut theme = match get_theme(theme_name, no_color) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("infertop: {e}");
            return ExitCode::from(2);
        }
    };

    let bearer = match resolve_bearer(
        args.api_key.as_deref(),
        args.api_key_file.as_deref(),
        cfg.api_key.as_deref(),
        cfg.api_key_file.as_deref(),
    ) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("infertop: {e}");
            return ExitCode::from(2);
        }
    };

    let start = Instant::now();
    let raw_urls = if !args.urls.is_empty() {
        args.urls
    } else {
        cfg.urls
    };

    let mut trackers: Vec<TrackerState> = Vec::new();
    if !raw_urls.is_empty() {
        for (i, raw) in raw_urls.iter().enumerate() {
            let norm = normalize_url(raw);
            let title = args
                .titles
                .get(i)
                .cloned()
                .or_else(|| cfg.titles.get(&norm).cloned())
                .or_else(|| cfg.titles.get(raw).cloned());
            trackers.push(TrackerState::new(norm, title));
        }
    } else {
        let ports: Vec<u16> = if let Some(p) = args.ports {
            p
        } else if !cfg.ports.is_empty() {
            cfg.ports
        } else {
            DEFAULT_PORTS.to_vec()
        };

        let discovered = discover_servers(&ports, "127.0.0.1", timeout);
        let now = start.elapsed().as_secs_f64();
        for (i, snap) in discovered.into_iter().enumerate() {
            let title = args
                .titles
                .get(i)
                .cloned()
                .or_else(|| cfg.titles.get(&snap.url).cloned());
            let mut tr = TrackerState::new(snap.url.clone(), title);
            tr.update(snap, now);
            trackers.push(tr);
        }

        if trackers.is_empty() {
            let ports_str = ports
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            eprintln!(
                "{}infertop: no live inference servers found on ports {ports_str}.{}",
                theme.danger, theme.reset
            );
            eprintln!(
                "{}Pass --url http://host:port or start a vLLM, Splash, llama.cpp, or SGLang server.{}",
                theme.muted, theme.reset
            );
            return ExitCode::FAILURE;
        }
    }

    if trackers[0].last_snapshot.is_none() {
        poll_all(&mut trackers, timeout, start, bearer.as_deref());
    }

    // One-time static metadata enrichment (SGLang /get_server_info, /v1/models name & Ctx)
    enrich_static_metadata(&mut trackers, timeout, bearer.as_deref());

    let render_frame = |trackers: &[TrackerState], theme, compact: bool, layout: &str| -> String {
        let (term_cols, _) = terminal_size();
        let (_, card_w) = resolve_layout(trackers.len(), term_cols, compact, layout);
        let cards: Vec<Vec<String>> = trackers
            .iter()
            .map(|tr| render_card(tr, theme, max_tps, compact, interval, Some(card_w)))
            .collect();
        compose_cards(&cards, term_cols, layout)
    };

    if args.once {
        let frame = render_frame(&trackers, theme, compact, &layout);
        let mut out = io::stdout().lock();
        let _ = writeln!(out, "{frame}");
        return ExitCode::SUCCESS;
    }

    let _guard = TerminalGuard::enter(no_color);
    let interval_dur = Duration::from_secs_f64(interval);
    let mut prev_lines: usize = 0;
    let mut prev_term_size: Option<(usize, usize)> = None;

    loop {
        let cur_term_size = terminal_size();
        let (term_cols, term_rows) = cur_term_size;
        let resized = prev_term_size.is_some_and(|prev| prev != cur_term_size);
        prev_term_size = Some(cur_term_size);

        let frame = render_frame(&trackers, theme, compact, &layout);
        let frame_w = frame.lines().next().map(display_width).unwrap_or(78);

        let left_bar = format!(
            " {}{}[q]{}{}uit{}  {}{}[t]{}{}heme: {}{}  {}{}[c]{}{}ompact{}  {}{}[l]{}{}ayout: {}{}",
            theme.bold,
            theme.text,
            theme.reset,
            theme.muted,
            theme.reset,
            theme.bold,
            theme.text,
            theme.reset,
            theme.muted,
            theme.name,
            theme.reset,
            theme.bold,
            theme.text,
            theme.reset,
            theme.muted,
            theme.reset,
            theme.bold,
            theme.text,
            theme.reset,
            theme.muted,
            layout,
            theme.reset,
        );
        let right_ver = format!("infertop v{VERSION} ");
        let gap = frame_w.saturating_sub(display_width(&left_bar) + right_ver.len());
        let footer = if gap >= 2 {
            format!(
                "\n\n{left_bar}{}{}{}{}\n",
                " ".repeat(gap),
                theme.track,
                right_ver,
                theme.reset
            )
        } else {
            format!("\n\n{left_bar}\n")
        };

        let output = format!("{frame}{footer}");
        let mut buf = String::with_capacity(output.len() + 64);
        if !no_color {
            buf.push_str("\x1b[?2026h");
        }
        if resized || (prev_lines > 0 && prev_lines >= term_rows) {
            // Terminal zoomed/resized or frame exceeded viewport: clean viewport reset prevents wrapped ghosts
            buf.push_str("\x1b[H\x1b[2J");
        } else if prev_lines > 0 {
            let up = prev_lines.min(term_rows.saturating_sub(1).max(1));
            buf.push_str(&format!("\x1b[{up}A\r\x1b[J"));
        }
        let _ = term_cols;
        buf.push_str(&output);
        if !no_color {
            buf.push_str("\x1b[?2026l");
        }

        {
            let mut out = io::stdout().lock();
            if out.write_all(buf.as_bytes()).is_err() || out.flush().is_err() {
                break;
            }
        }
        prev_lines = output.bytes().filter(|&b| b == b'\n').count();

        let deadline = Instant::now() + interval_dur;
        let mut redraw_now = false;
        loop {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            if let Some(key) = wait_for_key(deadline - now) {
                match key {
                    Key::Quit => return ExitCode::SUCCESS,
                    Key::Theme if !no_color => {
                        theme = next_theme(theme);
                        redraw_now = true;
                        break;
                    }
                    Key::Theme => {}
                    Key::Compact => {
                        compact = !compact;
                        redraw_now = true;
                        break;
                    }
                    Key::Layout => {
                        layout = match layout.as_str() {
                            "auto" => "stack".to_string(),
                            "stack" => "grid".to_string(),
                            _ => "auto".to_string(),
                        };
                        redraw_now = true;
                        break;
                    }
                }
            }
        }

        if !redraw_now {
            poll_all(&mut trackers, timeout, start, bearer.as_deref());
            enrich_static_metadata(&mut trackers, timeout, bearer.as_deref());
        }
    }

    ExitCode::SUCCESS
}
