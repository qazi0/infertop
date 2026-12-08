//! Infernix Prometheus `/metrics` parser.

use crate::models::ServerSnapshot;
use crate::prometheus::parse_prometheus;
use crate::render::fmt_commas;

pub fn parse_infernix_metrics(text: &str, url: &str) -> ServerSnapshot {
    let doc = parse_prometheus(text);
    let mut snap = ServerSnapshot::new("infernix", url);

    if let Some(m) = doc.first_label("model_name", Some("infernix_model_info")) {
        snap.model = m;
    }

    let mut extra = Vec::new();
    let spec_backend = doc.first_label("speculative_backend", Some("infernix_model_info"));
    if let Some(ref sb) = spec_backend {
        if !sb.is_empty() && !sb.eq_ignore_ascii_case("none") {
            extra.push(sb.to_ascii_uppercase());
        }
    }
    if let Some(kv) = doc.first_label("kv", Some("infernix_model_info")) {
        if !kv.is_empty() {
            extra.push(format!("KV {kv}"));
        }
    }
    if let Some(lanes) = doc.sum("infernix_max_concurrency") {
        if lanes > 0.0 {
            extra.push(format!("{} lanes", lanes as u64));
        }
    }
    snap.subtitle_extra = extra.join(" | ");

    if let Some(ctx) = doc.sum("infernix_max_context_tokens") {
        if ctx > 0.0 {
            snap.max_context_tokens = Some(ctx as u64);
        }
    }

    snap.running_requests = doc.sum("infernix_requests_running").unwrap_or(0.0).max(0.0) as u64;
    snap.waiting_requests = doc.sum("infernix_requests_waiting").unwrap_or(0.0).max(0.0) as u64;

    snap.generation_tokens_total = doc
        .sum("infernix_generation_tokens_total")
        .or_else(|| doc.sum("infernix_decode_tokens_total"));
    snap.prompt_tokens_total = doc
        .sum("infernix_prefill_tokens_total")
        .or_else(|| doc.sum("infernix_prompt_tokens_total"));
    snap.total_gen_tokens = snap.generation_tokens_total.map(|v| v.max(0.0) as u64);

    // Device KV cache usage from page counters
    if let (Some(used), Some(cap)) = (
        doc.sum("infernix_device_kv_used_pages"),
        doc.sum("infernix_device_kv_capacity_pages"),
    ) {
        if cap > 0.0 {
            snap.kv_cache_pct = Some(((used / cap) * 100.0).clamp(0.0, 100.0));
            snap.kv_cache_detail = format!("({}/{} pages)", fmt_commas(used as u64), fmt_commas(cap as u64));
        }
    }

    // Speculative / DFlash2 acceptance
    let rounds = doc.sum("infernix_spec_decode_rounds_total");
    let draft_tok = doc.sum("infernix_spec_decode_draft_tokens_total");
    let acc_tok = doc.sum("infernix_spec_decode_accepted_tokens_total");
    if rounds.is_some() || draft_tok.is_some() {
        let d_tok = draft_tok.unwrap_or(0.0);
        let a_tok = acc_tok.unwrap_or(0.0);
        let r_cnt = rounds.unwrap_or(0.0);
        snap.spec_accept_pct = Some(if d_tok > 0.0 {
            (100.0 * a_tok / d_tok).clamp(0.0, 100.0)
        } else {
            0.0
        });
        snap.spec_tok_per_step = Some(if r_cnt > 0.0 { 1.0 + (a_tok / r_cnt) } else { 0.0 });
    }

    // Prefix cache hit rate
    if let (Some(cached), Some(total_prompt)) = (
        doc.sum("infernix_prompt_tokens_cached_total"),
        doc.sum("infernix_prompt_tokens_total"),
    ) {
        snap.prefix_cache_pct = Some(if total_prompt > 0.0 {
            ((cached / total_prompt) * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        });
        snap.prefix_cache_hits = Some(cached.max(0.0) as u64);
    }

    snap
}
