//! Truecolor rounded-card terminal HUD renderer with strict 1-cell border alignment.

use std::collections::VecDeque;

use crate::backends::backend_display_name;
use crate::models::TrackerState;
use crate::themes::Theme;

pub const SPARK_CHARS: &[char] = &[' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

pub const STANDARD_WIDTH: usize = 78;
pub const COMPACT_WIDTH: usize = 64;
pub const MIN_CARD_WIDTH: usize = 56;
pub const MAX_SINGLE_WIDTH: usize = 80;
pub const MAX_GRID_CARD_WIDTH: usize = 80;
pub const GRID_MIN_CARD_WIDTH: usize = 64;

pub fn fmt_commas(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

pub fn fmt_gib(bytes: u64) -> String {
    format!("{:.2} GiB", (bytes as f64) / 1_073_741_824.0)
}

/// Strip ANSI CSI SGR escape sequences (`\x1b[...m`).
pub fn strip_ansi(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for nc in chars.by_ref() {
                if nc == 'm' {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Terminal cell width of a single Unicode scalar value (all HUD glyphs are 1-cell wide).
#[inline]
pub fn char_width(ch: char) -> usize {
    let cp = ch as u32;
    if cp < 0x20 || (0x7f..0xa0).contains(&cp) {
        return 0;
    }
    // Common CJK / Emoji wide ranges
    if (0x1100..=0x115f).contains(&cp)
        || (0x2e80..=0x303e).contains(&cp)
        || (0x3041..=0x33ff).contains(&cp)
        || (0x3400..=0x4dbf).contains(&cp)
        || (0x4e00..=0xa4cf).contains(&cp)
        || (0xac00..=0xd7a3).contains(&cp)
        || (0xf900..=0xfaff).contains(&cp)
        || (0xfe10..=0xfe6f).contains(&cp)
        || (0xff01..=0xff60).contains(&cp)
        || (0xffe0..=0xffe6).contains(&cp)
        || (0x1f300..=0x1faff).contains(&cp)
    {
        return 2;
    }
    1
}

/// Return terminal cell width of `text` after stripping ANSI escapes.
pub fn display_width(text: &str) -> usize {
    let mut width = 0;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for nc in chars.by_ref() {
                if nc == 'm' {
                    break;
                }
            }
        } else {
            width += char_width(c);
        }
    }
    width
}

pub fn truncate_plain(text: &str, max_cells: usize) -> String {
    if max_cells == 0 {
        return String::new();
    }
    if display_width(text) <= max_cells {
        return text.to_string();
    }
    if max_cells <= 3 {
        return ".".repeat(max_cells);
    }
    let limit = max_cells - 3;
    let mut out = String::with_capacity(max_cells);
    let mut used = 0;
    for ch in text.chars() {
        let w = char_width(ch);
        if used + w > limit {
            break;
        }
        out.push(ch);
        used += w;
    }
    out.push_str("...");
    out
}

pub fn resolve_layout(
    num_cards: usize,
    term_columns: usize,
    compact: bool,
    layout: &str,
) -> (bool, usize) {
    let gap = 2;
    let min_pair = GRID_MIN_CARD_WIDTH * 2 + gap;
    let use_grid =
        num_cards >= 2 && (layout == "grid" || (layout == "auto" && term_columns >= min_pair));

    if use_grid {
        let avail = term_columns.saturating_sub(gap) / 2;
        let cap = if compact { COMPACT_WIDTH } else { MAX_GRID_CARD_WIDTH };
        return (true, avail.min(cap).max(MIN_CARD_WIDTH));
    }

    let cap = if compact { COMPACT_WIDTH } else { MAX_SINGLE_WIDTH };
    (false, term_columns.min(cap).max(MIN_CARD_WIDTH))
}

fn gradient_bar(value: f64, vmax: f64, width: usize, t: Theme, mode: &str) -> String {
    let frac = if vmax > 0.0 {
        (value / vmax).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let filled = (frac * (width as f64)).round() as usize;
    let denom = width.saturating_sub(1).max(1) as f64;
    let mut out = String::with_capacity(width * 24);
    for i in 0..width {
        if i < filled {
            let p = (i as f64) / denom;
            let col = match mode {
                "speed" => {
                    if p < 0.45 {
                        t.speed_1
                    } else if p < 0.75 {
                        t.speed_2
                    } else if p < 0.90 {
                        t.speed_3
                    } else {
                        t.speed_4
                    }
                }
                "kv" => {
                    if p < 0.60 {
                        t.ok
                    } else if p < 0.85 {
                        t.warn
                    } else {
                        t.danger
                    }
                }
                _ => {
                    if p >= 0.40 {
                        t.ok
                    } else {
                        t.warn
                    }
                }
            };
            out.push_str(col);
            out.push('█');
        } else {
            out.push_str(t.track);
            out.push('░');
        }
    }
    out.push_str(t.reset);
    out
}

fn sparkline(samples: &VecDeque<f64>, width: usize, vmax: f64, t: Theme) -> String {
    let mut data: Vec<f64> = Vec::with_capacity(width);
    if samples.len() < width {
        data.resize(width - samples.len(), 0.0);
        data.extend(samples.iter().copied());
    } else {
        data.extend(samples.iter().skip(samples.len() - width).copied());
    }

    let win_peak = data.iter().copied().fold(0.0_f64, f64::max);
    let hi = vmax.max(win_peak).max(1.0);
    let t_mid = hi * 0.45;
    let t_high = hi * 0.75;
    let t_peak = hi * 0.90;
    let max_idx = (SPARK_CHARS.len() - 1) as f64;

    let mut out = String::with_capacity(width * 24);
    for v in data {
        let idx = ((v / hi) * max_idx).round().clamp(0.0, max_idx) as usize;
        let col = if v <= 0.1 {
            t.track
        } else if v < t_mid {
            t.speed_1
        } else if v < t_high {
            t.speed_2
        } else if v < t_peak {
            t.speed_3
        } else {
            t.speed_4
        };
        out.push_str(col);
        out.push(SPARK_CHARS[idx]);
    }
    out.push_str(t.reset);
    out
}

fn pad_line(content: &str, box_w: usize, t: Theme) -> String {
    let inner_w = box_w - 2;
    let vis_w = display_width(content);
    let (body, actual_w) = if vis_w > inner_w {
        let trunc = truncate_plain(&strip_ansi(content), inner_w);
        let w = display_width(&trunc);
        (trunc, w)
    } else {
        (content.to_string(), vis_w)
    };
    let pad = inner_w.saturating_sub(actual_w);
    let mut line = String::with_capacity(body.len() + pad + 48);
    line.push_str(t.border);
    line.push('│');
    line.push_str(t.reset);
    line.push_str(&body);
    for _ in 0..pad {
        line.push(' ');
    }
    line.push_str(t.border);
    line.push('│');
    line.push_str(t.reset);
    line
}

pub fn render_card(
    state: &TrackerState,
    t: Theme,
    max_tps: Option<f64>,
    compact: bool,
    interval: f64,
    width: Option<usize>,
) -> Vec<String> {
    let box_w = match width {
        Some(w) => w.max(MIN_CARD_WIDTH),
        None => {
            if compact {
                COMPACT_WIDTH
            } else {
                STANDARD_WIDTH
            }
        }
    };
    let inner_w = box_w - 2;
    let hbar = "─".repeat(inner_w);
    let top = format!("{}╭{}╮{}", t.border, hbar, t.reset);
    let sep = format!("{}├{}┤{}", t.border, hbar, t.reset);
    let bot = format!("{}╰{}╯{}", t.border, hbar, t.reset);

    let Some(snap) = state.last_snapshot.as_ref().filter(|s| s.error.is_none()) else {
        let title = state
            .title
            .as_deref()
            .unwrap_or_else(|| backend_display_name(state.backend.as_deref().unwrap_or("Inference")));
        let pill = "✕ OFFLINE";
        let left_w = 4 + display_width(title);
        let gap = inner_w.saturating_sub(left_w + display_width(pill) + 2).max(1);
        let hdr = format!(
            "{}│{}{}{}  ◆ {}{}{}{}{}{}{}  {}│{}",
            t.border,
            t.reset,
            t.bold,
            t.title,
            title,
            t.reset,
            " ".repeat(gap),
            t.bold,
            t.danger,
            pill,
            t.reset,
            t.border,
            t.reset
        );
        let err_msg = state
            .last_snapshot
            .as_ref()
            .and_then(|s| s.error.as_deref())
            .unwrap_or("waiting for server...");
        let sub = pad_line(
            &format!("{}{}{}", t.muted, truncate_plain(&format!("  {}", state.url), inner_w - 1), t.reset),
            box_w,
            t,
        );
        let body = pad_line(
            &format!("{}{}{}", t.danger, truncate_plain(&format!("  Status: {err_msg}"), inner_w - 1), t.reset),
            box_w,
            t,
        );
        return vec![top, hdr, sub, sep, body, bot];
    };

    let backend_name = backend_display_name(&snap.backend);
    let title = state.title.as_deref().unwrap_or(backend_name);
    // Auto-scale bar & sparkline to this server's observed peak unless --max-tps is pinned
    let scale = max_tps.unwrap_or_else(|| {
        state
            .peak_decode_tps
            .max(state.smoothed_decode_tps)
            .max(snap.median_decode_tps.unwrap_or(0.0))
            .max(50.0)
    });

    let is_active =
        snap.running_requests > 0 || state.live_decode_tps > 0.5 || state.live_prefill_tps > 1.0;
    let (pill_txt, pill_col) = if state.stale {
        ("○ RETRYING", t.warn)
    } else if snap.notice.is_some() {
        ("● ONLINE", t.accent)
    } else if is_active {
        ("● GENERATING", t.ok)
    } else {
        ("○ IDLE", t.muted)
    };

    let fixed_hdr_w = 4 + display_width(title) + 5 + display_width(pill_txt) + 3;
    let max_model_w = inner_w.saturating_sub(fixed_hdr_w).max(8);
    let short_model = truncate_plain(&snap.model, max_model_w);
    let hdr_left_w = 4 + display_width(title) + 5 + display_width(&short_model);
    let hdr_gap = inner_w
        .saturating_sub(hdr_left_w + display_width(pill_txt) + 2)
        .max(1);
    let hdr = format!(
        "{}│{}{}{}  ◆ {}{}  {}|{}  {}{}{}{}{}{}{}{}{}  {}│{}",
        t.border,
        t.reset,
        t.bold,
        t.title,
        title,
        t.reset,
        t.muted,
        t.reset,
        t.bold,
        t.text,
        short_model,
        t.reset,
        " ".repeat(hdr_gap),
        t.bold,
        pill_col,
        pill_txt,
        t.reset,
        t.border,
        t.reset
    );

    // Subtitle
    let mut sub_parts = vec![snap.url.clone()];
    if !snap.subtitle_extra.is_empty() {
        sub_parts.push(snap.subtitle_extra.clone());
    }
    if let Some(ctx) = snap.max_context_tokens {
        let ctx_str = if ctx >= 1024 && ctx % 1024 == 0 {
            format!("{}K", ctx / 1024)
        } else {
            fmt_commas(ctx)
        };
        sub_parts.push(format!("Ctx: {ctx_str}"));
    }
    if let Some(ref th) = snap.thermal_state {
        sub_parts.push(format!("Thermal: {th}"));
    }
    let sub_plain = truncate_plain(&format!("  {}", sub_parts.join(" | ")), inner_w - 1);
    let sub = pad_line(&format!("{}{}{}", t.muted, sub_plain, t.reset), box_w, t);

    // Online-only server without /metrics (e.g. Ollama, LM Studio, or SGLang without --enable-metrics)
    if let Some(ref notice) = snap.notice {
        let mut out = vec![top, hdr, sub, sep.clone()];
        if let (Some(used), Some(limit)) = (snap.memory_used_bytes, snap.memory_limit_bytes.filter(|&l| l > 0)) {
            let mem_bar_w = if compact { 14 } else { 18 };
            let mem_bar = gradient_bar(used as f64, limit as f64, mem_bar_w, t, "kv");
            out.push(pad_line(
                &format!(
                    "  {}VRAM{}          [{}] {}{}{} {}/ {}{}",
                    t.text,
                    t.reset,
                    mem_bar,
                    t.bold,
                    t.text,
                    fmt_gib(used),
                    t.muted,
                    fmt_gib(limit),
                    t.reset
                ),
                box_w,
                t,
            ));
        }
        let msg = truncate_plain(&format!("  {notice}"), inner_w - 1);
        out.push(pad_line(&format!("{}{}{}", t.warn, msg, t.reset), box_w, t));
        out.push(sep);
        let status_lbl = if snap.backend == "ollama" {
            "Serving /api/ps"
        } else {
            "Serving /v1/models"
        };
        out.push(pad_line(
            &format!("  {}Status:{} {}{}{}{}", t.muted, t.reset, t.bold, t.accent, status_lbl, t.reset),
            box_w,
            t,
        ));
        out.push(bot);
        return out;
    }

    // Speedometer bar
    let display_tps = if state.smoothed_decode_tps > 0.0 {
        state.smoothed_decode_tps
    } else {
        state.live_decode_tps
    };
    let spd_num = format!("{display_tps:6.1} tok/s");
    let spd_ref = if state.peak_decode_tps <= 0.1 {
        if let Some(med) = snap.median_decode_tps.filter(|&v| v > 0.0) {
            format!("(Avg {med:5.1})")
        } else {
            format!("(Peak {:5.1})", state.peak_decode_tps)
        }
    } else {
        format!("(Peak {:5.1})", state.peak_decode_tps)
    };
    let spd_fixed = 19 + spd_num.len() + 1 + spd_ref.len() + 2;
    let spd_bar_w = inner_w.saturating_sub(spd_fixed).clamp(12, 48);
    let spd_bar = gradient_bar(display_tps, scale, spd_bar_w, t, "speed");
    let spd_line = pad_line(
        &format!(
            "  {}{}Decode Speed{}  [{}] {}{}{} {}{}{}",
            t.bold, t.text, t.reset, spd_bar, t.bold, t.accent, spd_num, t.muted, spd_ref, t.reset
        ),
        box_w,
        t,
    );

    let mut lines = Vec::with_capacity(14);
    lines.push(top);
    lines.push(hdr);
    lines.push(sub);
    lines.push(sep.clone());
    lines.push(spd_line);

    // Rolling sparkline with active window average (hidden in compact mode)
    if !compact {
        // "  History (24s) [" (17) + "]  avg 1234" (11) + 2 right margin = 30
        let sp_w = inner_w.saturating_sub(30).clamp(18, 60);
        let window_s = ((sp_w as f64) * interval).round() as u64;
        let sp = sparkline(&state.history, sp_w, scale, t);
        let active_samples: Vec<f64> = state
            .history
            .iter()
            .rev()
            .take(sp_w)
            .copied()
            .filter(|&v| v > 0.5)
            .collect();
        let avg_tps = if !active_samples.is_empty() {
            active_samples.iter().sum::<f64>() / (active_samples.len() as f64)
        } else {
            0.0
        };
        let lbl = format!("History ({window_s}s)");
        let avg_lbl = format!("avg {avg_tps:.0}");
        lines.push(pad_line(
            &format!(
                "  {}{:<13}{} [{}]  {}{}{}",
                t.muted, lbl, t.reset, sp, t.muted, avg_lbl, t.reset
            ),
            box_w,
            t,
        ));
    }

    // Resource / cache bars
    let extra_cols = box_w.saturating_sub(STANDARD_WIDTH);
    let bar_w = ((if compact { 18 } else { 24 }) + extra_cols / 2).clamp(14, 36);
    let mut metric_lines = Vec::with_capacity(5);

    if let Some(kv_pct) = snap.kv_cache_pct {
        let kv_bar = gradient_bar(kv_pct, 100.0, bar_w, t, "kv");
        let detail = if !snap.kv_cache_detail.is_empty() && !compact {
            format!("  {}{}{}", t.muted, snap.kv_cache_detail, t.reset)
        } else {
            String::new()
        };
        metric_lines.push(pad_line(
            &format!(
                "  {}KV Cache{}      [{}] {}{}{:5.1}%{}{}",
                t.text, t.reset, kv_bar, t.bold, t.text, kv_pct, t.reset, detail
            ),
            box_w,
            t,
        ));
    }

    if let (Some(used), Some(limit)) = (snap.memory_used_bytes, snap.memory_limit_bytes.filter(|&l| l > 0)) {
        let mem_bar_w = ((if compact { 14 } else { 18 }) + extra_cols / 2).clamp(12, 30);
        let mem_bar = gradient_bar(used as f64, limit as f64, mem_bar_w, t, "kv");
        let peak_str = match snap.memory_peak_bytes {
            Some(pk) if pk > 0 && !compact => format!(" (Peak {})", fmt_gib(pk)),
            _ => String::new(),
        };
        metric_lines.push(pad_line(
            &format!(
                "  {}Memory{}        [{}] {}{}{} {}/ {}{}{}",
                t.text,
                t.reset,
                mem_bar,
                t.bold,
                t.text,
                fmt_gib(used),
                t.muted,
                fmt_gib(limit),
                peak_str,
                t.reset
            ),
            box_w,
            t,
        ));
    }

    if let Some(spec_pct) = snap.spec_accept_pct {
        let spec_bar = gradient_bar(spec_pct, 100.0, bar_w, t, "pct");
        let tok_step = snap.spec_tok_per_step.or(state.live_tok_per_step);
        let step_txt = match tok_step {
            Some(ts) if !compact => format!("  {}({ts:4.2} tok/step avg){}", t.muted, t.reset),
            _ => String::new(),
        };
        metric_lines.push(pad_line(
            &format!(
                "  {}{:<12}{}  [{}] {}{}{:5.1}%{}{}",
                t.text, snap.spec_label, t.reset, spec_bar, t.bold, t.ok, spec_pct, t.reset, step_txt
            ),
            box_w,
            t,
        ));
    }

    if let Some(pc_pct) = snap.prefix_cache_pct {
        let pc_bar = gradient_bar(pc_pct, 100.0, bar_w, t, "pct");
        let hits_txt = match snap.prefix_cache_hits {
            Some(hits) if !compact => format!("  {}({} hit tokens){}", t.muted, fmt_commas(hits), t.reset),
            _ => String::new(),
        };
        metric_lines.push(pad_line(
            &format!(
                "  {}Prefix Cache{}  [{}] {}{}{:5.1}%{}{}",
                t.text, t.reset, pc_bar, t.bold, t.warn, pc_pct, t.reset, hits_txt
            ),
            box_w,
            t,
        ));
    }

    if let Some(ttft) = snap.ttft_p50_ms {
        if !compact {
            let mut parts = vec![format!(
                "{}TTFT p50:{} {}{}{:5.0} ms{}",
                t.muted, t.reset, t.bold, t.warn, ttft, t.reset
            )];
            if state.live_prefill_tps > 0.0 {
                parts.push(format!(
                    "{}Prefill:{} {}{}{} tok/s{}",
                    t.muted,
                    t.reset,
                    t.bold,
                    t.ok,
                    fmt_commas(state.live_prefill_tps.round() as u64),
                    t.reset
                ));
            } else if let Some(med) = snap.median_decode_tps {
                parts.push(format!(
                    "{}Med:{} {}{}{:5.1} tok/s{}",
                    t.muted, t.reset, t.bold, t.ok, med, t.reset
                ));
            }
            if let Some(ref pres) = snap.memory_pressure {
                parts.push(format!(
                    "{}Pressure:{} {}{}{}{}",
                    t.muted, t.reset, t.bold, t.text, pres, t.reset
                ));
            }
            let sep_pipe = format!("  {}|{}  ", t.muted, t.reset);
            metric_lines.push(pad_line(&format!("  {}", parts.join(&sep_pipe)), box_w, t));
        }
    }

    if !metric_lines.is_empty() {
        lines.push(sep.clone());
        lines.extend(metric_lines);
    }

    // Footer / active requests
    lines.push(sep);
    if !snap.active_requests.is_empty() && !compact {
        for req in snap.active_requests.iter().take(4) {
            let rid = truncate_plain(&req.request_id, 12);
            lines.push(pad_line(
                &format!(
                    "  {}[#{}]{} {}phase={}{}{}{}{}  {}prompt={}{}{}{}  {}out={}{}{}{}{}",
                    t.accent,
                    rid,
                    t.reset,
                    t.muted,
                    t.reset,
                    t.bold,
                    t.ok,
                    req.phase,
                    t.reset,
                    t.muted,
                    t.reset,
                    t.text,
                    fmt_commas(req.prompt_tokens),
                    t.reset,
                    t.muted,
                    t.reset,
                    t.bold,
                    t.text,
                    fmt_commas(req.generated_tokens),
                    t.reset
                ),
                box_w,
                t,
            ));
        }
    } else {
        let mut footer_parts = Vec::with_capacity(3);
        if snap.prompt_tokens_total.is_some() || state.live_prefill_tps > 0.0 {
            footer_parts.push(format!(
                "{}Prefill:{} {}{}{:6.0} tok/s{}",
                t.muted, t.reset, t.bold, t.text, state.live_prefill_tps, t.reset
            ));
        }
        let run_col = if snap.running_requests > 0 { t.ok } else { t.text };
        footer_parts.push(format!(
            "{}Active:{} {}{}{} run{} {}/ {} wait{}",
            t.muted,
            t.reset,
            t.bold,
            run_col,
            snap.running_requests,
            t.reset,
            t.muted,
            snap.waiting_requests,
            t.reset
        ));
        let gen_total = snap
            .total_gen_tokens
            .or_else(|| (state.session_gen_tokens > 0).then_some(state.session_gen_tokens));
        if let Some(gt) = gen_total {
            footer_parts.push(format!(
                "{}Gen:{} {}{}{} tok{}",
                t.muted,
                t.reset,
                t.bold,
                t.text,
                fmt_commas(gt),
                t.reset
            ));
        }
        let sep_pipe = format!("  {}|{}  ", t.muted, t.reset);
        lines.push(pad_line(&format!("  {}", footer_parts.join(&sep_pipe)), box_w, t));
    }

    lines.push(bot);
    lines
}

fn stretch_card(card: &[String], target_height: usize) -> Vec<String> {
    if card.len() >= target_height || card.len() < 3 {
        return card.to_vec();
    }
    let extra = target_height - card.len();
    let width = display_width(&card[0]);
    let inner_w = width.saturating_sub(2);
    let border_prefix = card[1].split('│').next().unwrap_or("");
    let reset_suffix = card[0].rsplit('╮').next().unwrap_or("");
    let spacer = format!(
        "{border_prefix}│{reset_suffix}{}{border_prefix}│{reset_suffix}",
        " ".repeat(inner_w)
    );

    let mut insert_at = card.len() - 1;
    for i in (1..card.len() - 1).rev() {
        let plain = strip_ansi(&card[i]);
        if plain.starts_with('├') && plain.ends_with('┤') {
            insert_at = i;
            break;
        }
    }

    let mut out = Vec::with_capacity(target_height);
    out.extend_from_slice(&card[..insert_at]);
    for _ in 0..extra {
        out.push(spacer.clone());
    }
    out.extend_from_slice(&card[insert_at..]);
    out
}

pub fn compose_cards(cards: &[Vec<String>], term_columns: usize, layout: &str) -> String {
    if cards.is_empty() {
        return String::new();
    }
    if cards.len() == 1 {
        return cards[0].join("\n");
    }

    let card_w = display_width(&cards[0][0]);
    let gap = "  ";
    let use_grid = layout == "grid" || (layout == "auto" && term_columns >= card_w * 2 + gap.len());

    if !use_grid {
        return cards
            .iter()
            .map(|c| c.join("\n"))
            .collect::<Vec<_>>()
            .join("\n\n");
    }

    let mut rows = Vec::new();
    for pair in cards.chunks(2) {
        if pair.len() == 1 {
            rows.push(pair[0].join("\n"));
            continue;
        }
        let h = pair[0].len().max(pair[1].len());
        let left = stretch_card(&pair[0], h);
        let right = stretch_card(&pair[1], h);
        let merged: Vec<String> = left
            .iter()
            .zip(right.iter())
            .map(|(l, r)| format!("{l}{gap}{r}"))
            .collect();
        rows.push(merged.join("\n"));
    }

    rows.join("\n\n")
}
