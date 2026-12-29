//! Tessera Prometheus `/metrics` parser.

use crate::models::ServerSnapshot;
use crate::prometheus::parse_prometheus;

fn fmt_compact_tokens(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", (n as f64) / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.0}K", (n as f64) / 1_000.0)
    } else {
        n.to_string()
    }
}

pub fn parse_tessera_metrics(text: &str, url: &str) -> ServerSnapshot {
    let doc = parse_prometheus(text);
    let mut snap = ServerSnapshot::new("tessera", url);

    if let Some(m) = doc.first_label("model_name", None) {
        snap.model = m;
    }

    snap.running_requests = doc.sum("tessera:requests_running").unwrap_or(0.0).max(0.0) as u64;
    snap.waiting_requests = doc.sum("tessera:requests_waiting").unwrap_or(0.0).max(0.0) as u64;

    snap.generation_tokens_total = doc.sum("tessera:generation_tokens_total");
    snap.gen_counter_realtime = snap.generation_tokens_total.is_some();
    snap.total_gen_tokens = snap.generation_tokens_total.map(|v| v.max(0.0) as u64);

    let total_prompt = doc.sum("tessera:prompt_tokens_total");
    let cached_prompt = doc.sum("tessera:prompt_tokens_cached_total");
    // Report uncached compute prefill tokens when cached prompt counter is available
    snap.prompt_tokens_total = match (total_prompt, cached_prompt) {
        (Some(tot), Some(cached)) => Some((tot - cached).max(0.0)),
        (Some(tot), None) => Some(tot.max(0.0)),
        _ => None,
    };

    if let (Some(cached), Some(tot)) = (cached_prompt, total_prompt) {
        snap.prefix_cache_pct = Some(if tot > 0.0 {
            ((cached / tot) * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        });
        snap.prefix_cache_hits = Some(cached.max(0.0) as u64);
    }

    // Tessera exposes KV cache active/pool tokens via vllm:kv_* compatibility gauges
    let kv_active = doc
        .sum("tessera:kv_active_tokens")
        .or_else(|| doc.sum("vllm:kv_active_tokens"));
    let kv_cap = doc
        .sum("tessera:kv_cache_size_tokens")
        .or_else(|| doc.sum("vllm:kv_cache_size_tokens"));
    if let (Some(active), Some(cap)) = (kv_active, kv_cap) {
        if cap > 0.0 {
            let active_clamped = active.max(0.0);
            let active_u64 = active_clamped as u64;
            snap.kv_cache_pct = Some(((active_clamped / cap) * 100.0).clamp(0.0, 100.0));
            snap.kv_cache_detail = if active_u64 > 0 {
                format!(
                    "({} / {} tok)",
                    fmt_compact_tokens(active_u64),
                    fmt_compact_tokens(cap as u64)
                )
            } else {
                format!("({} Pool)", fmt_compact_tokens(cap as u64))
            };
        }
    }

    // Speculative decoding (general drafter/suffix spec counters, or DFly2 counters)
    let spec_draft = doc.sum("tessera:spec_draft_tokens_total");
    let spec_acc = doc.sum("tessera:spec_accepted_tokens_total");
    let spec_steps = doc.sum("tessera:spec_verify_steps_total");
    let spec_draft_us = doc.sum("tessera:spec_draft_us_total");
    let spec_verify_us = doc.sum("tessera:spec_verify_us_total");

    let dfly_draft = doc.sum("tessera:dfly_drafted_total");
    let dfly_acc = doc.sum("tessera:dfly_accepted_total");
    let dfly_emitted = doc.sum("tessera:dfly_emitted_total");
    let dfly_rounds = doc.sum("tessera:dfly_rounds_total");

    if spec_draft.unwrap_or(0.0) > 0.0 || spec_steps.unwrap_or(0.0) > 0.0 {
        let d_tok = spec_draft.unwrap_or(0.0);
        let a_tok = spec_acc.unwrap_or(0.0).max(0.0);
        let steps = spec_steps.unwrap_or(0.0);
        snap.spec_accept_pct = Some(if d_tok > 0.0 {
            (100.0 * a_tok / d_tok).clamp(0.0, 100.0)
        } else {
            0.0
        });
        snap.spec_tok_per_step = Some(if steps > 0.0 { 1.0 + (a_tok / steps) } else { 0.0 });
    } else if dfly_draft.unwrap_or(0.0) > 0.0 || dfly_rounds.unwrap_or(0.0) > 0.0 {
        let d_tok = dfly_draft.unwrap_or(0.0);
        let a_tok = dfly_acc.unwrap_or(0.0).max(0.0);
        let rounds = dfly_rounds.unwrap_or(0.0);
        snap.spec_label = "DFly2 Accept".to_string();
        snap.spec_accept_pct = Some(if d_tok > 0.0 {
            (100.0 * a_tok / d_tok).clamp(0.0, 100.0)
        } else {
            0.0
        });
        snap.spec_tok_per_step = Some(if rounds > 0.0 {
            dfly_emitted
                .filter(|&e| e > 0.0)
                .map(|e| e / rounds)
                .unwrap_or_else(|| 1.0 + (a_tok / rounds))
        } else {
            0.0
        });
    }

    // Active spec-decode step timing (emitted tokens = accepted + verify steps; time = draft + verify)
    if let (Some(a_tok), Some(steps), Some(d_us), Some(v_us)) =
        (spec_acc, spec_steps, spec_draft_us, spec_verify_us)
    {
        snap.itl_count_total = Some((a_tok + steps).max(0.0));
        snap.itl_seconds_total = Some(((d_us + v_us) / 1_000_000.0).max(0.0));
    }

    // Lifetime average per-request decode speed (shown when idle before a live peak is recorded)
    if let (Some(tpot_cnt), Some(tpot_sum)) = (
        doc.sum("tessera:time_per_output_token_seconds_count"),
        doc.sum("tessera:time_per_output_token_seconds_sum"),
    ) {
        if tpot_cnt > 0.0 && tpot_sum > 0.0 {
            snap.median_decode_tps = Some(tpot_cnt / tpot_sum);
        }
    }

    snap
}
