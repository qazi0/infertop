use serde_json::json;

use infertop::backends::infernix::parse_infernix_metrics;
use infertop::backends::llamacpp::parse_llamacpp;
use infertop::backends::ollama::parse_ollama_ps;
use infertop::backends::sglang::parse_sglang_metrics;
use infertop::backends::splash::parse_splash_status;
use infertop::backends::tgi::parse_tgi_metrics;
use infertop::backends::trtllm::parse_trtllm_metrics;
use infertop::backends::vllm::parse_vllm_metrics;
use infertop::backends::{detect_metrics_backend, normalize_url, parse_openai_models};
use infertop::config::parse_config_toml;
use infertop::models::{ServerSnapshot, TrackerState};
use infertop::render::{
    char_width, compose_cards, display_width, render_card, resolve_layout, strip_ansi,
    COMPACT_WIDTH, SPARK_CHARS, STANDARD_WIDTH,
};
use infertop::themes::{get_theme, ALL_THEMES};

const SAMPLE_VLLM: &str = r#"
# HELP vllm:num_requests_running Running requests
vllm:num_requests_running{engine="0",model_name="qwen4-35b-a3b-fp8"} 2.0
vllm:num_requests_waiting{engine="0",model_name="qwen4-35b-a3b-fp8"} 1.0
vllm:kv_cache_usage_perc{engine="0",model_name="qwen4-35b-a3b-fp8"} 0.245
vllm:generation_tokens_total{engine="0",model_name="qwen4-35b-a3b-fp8"} 12500.0
vllm:prompt_tokens_total{engine="0",model_name="qwen4-35b-a3b-fp8"} 48000.0
vllm:prefix_cache_queries_total{engine="0",model_name="qwen4-35b-a3b-fp8"} 40000.0
vllm:prefix_cache_hits_total{engine="0",model_name="qwen4-35b-a3b-fp8"} 30000.0
vllm:spec_decode_num_drafts_total{engine="0",model_name="qwen4-35b-a3b-fp8"} 1000.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="qwen4-35b-a3b-fp8"} 3000.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="qwen4-35b-a3b-fp8"} 1500.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="qwen4-35b-a3b-fp8",position="0"} 800.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="qwen4-35b-a3b-fp8",position="1"} 500.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="qwen4-35b-a3b-fp8",position="2"} 200.0
vllm:cache_config_info{block_size="16",kv_cache_size_tokens="2069557"} 1.0
"#;

const SAMPLE_SGLANG: &str = r#"
sglang:num_running_reqs{model_name="deepseek-r1-distill-32b"} 3
sglang:num_queue_reqs{model_name="deepseek-r1-distill-32b"} 2
sglang:generation_tokens_total{model_name="deepseek-r1-distill-32b"} 98000
sglang:prompt_tokens_total{model_name="deepseek-r1-distill-32b"} 210000
sglang:gen_throughput{model_name="deepseek-r1-distill-32b"} 188.4
sglang:token_usage{model_name="deepseek-r1-distill-32b"} 0.42
sglang:cache_hit_rate{model_name="deepseek-r1-distill-32b"} 0.685
sglang:spec_accept_rate{model_name="deepseek-r1-distill-32b"} 0.72
sglang:spec_accept_length{model_name="deepseek-r1-distill-32b"} 3.16
"#;

const SAMPLE_LLAMACPP: &str = r#"
llamacpp:prompt_tokens_total 8400
llamacpp:tokens_predicted_total 2150
llamacpp:prompt_tokens_seconds 650.5
llamacpp:predicted_tokens_seconds 84.2
llamacpp:requests_processing 1
llamacpp:requests_deferred 0
llamacpp:kv_cache_usage_ratio 0.312
llamacpp:kv_cache_tokens 4096
"#;

fn sample_splash_json() -> serde_json::Value {
    json!({
        "schema_version": 8,
        "ready": true,
        "maximum_context_tokens": 262144,
        "memory_pressure": "nominal",
        "thermal_state": "nominal",
        "admission": {"waiting": 1},
        "instance": {"model": "mlx-community/Qwen4-35B-A3B-4bit", "port": 8123},
        "memory_plan": {"device": {"device_name": "Apple M5 Pro"}},
        "memory_actual": {
            "current_bytes": 24_u64 * 1024 * 1024 * 1024,
            "peak_bytes": 25_u64 * 1024 * 1024 * 1024
        },
        "memory_governor": {"limit_bytes": 32_u64 * 1024 * 1024 * 1024},
        "cache": {
            "hit_rate": 0.923,
            "token_hit_rate": 0.958,
            "kv_hit_tokens": 770432
        },
        "metrics": {
            "itl_ms": {"p50": 8.0, "samples": 12000},
            "ttft_ms": {"p50": 110.0, "samples": 13},
            "prefill_tokens_per_second": 2412.5,
            "decode_tokens_per_second": 162.7,
            "decode_output_tokens": 150832,
            "draft_acceptance_rate": 0.464,
            "current_prefill_batch": {"valid": true, "tokens_per_second": 1841.7},
            "current_decode_batch": {"valid": true, "tokens_per_second": 164.4}
        },
        "requests": {"submitted": 13, "completed": 12, "output_tokens": 45000},
        "active_requests": [
            {
                "id": 13,
                "phase": "decode",
                "prompt_tokens": 103819,
                "generated_tokens": 1000,
                "age_ms": 10000.0
            }
        ]
    })
}

fn sample_slots_json() -> serde_json::Value {
    json!([
        {
            "id": 0,
            "n_ctx": 32768,
            "is_processing": true,
            "model": "qwen2.5-coder-32b-q4_k_m.gguf",
            "n_prompt_tokens_processed": 1200,
            "next_token": [{"n_decoded": 340}]
        },
        {
            "id": 1,
            "n_ctx": 32768,
            "is_processing": false,
            "model": "qwen2.5-coder-32b-q4_k_m.gguf"
        }
    ])
}

#[test]
fn test_vllm_parser_and_rates() {
    let snap = parse_vllm_metrics(SAMPLE_VLLM, "http://127.0.0.1:18000");
    assert_eq!(snap.backend, "vllm");
    assert_eq!(snap.model, "qwen4-35b-a3b-fp8");
    assert_eq!(snap.running_requests, 2);
    assert_eq!(snap.waiting_requests, 1);
    assert!((snap.kv_cache_pct.unwrap() - 24.5).abs() < 1e-6);
    assert_eq!(snap.kv_cache_detail, "(2.07M Pool)");
    assert!((snap.prefix_cache_pct.unwrap() - 75.0).abs() < 1e-6);
    assert_eq!(snap.spec_label, "MTP=3 Accept");
    assert!((snap.spec_accept_pct.unwrap() - 50.0).abs() < 1e-6);
    assert!((snap.spec_tok_per_step.unwrap() - 2.5).abs() < 1e-6);

    let mut tr = TrackerState::new("http://127.0.0.1:18000", None);
    tr.update(snap, 100.0);
    let s2_text = SAMPLE_VLLM
        .replace("12500.0", "12600.0")
        .replace("48000.0", "48500.0");
    tr.update(parse_vllm_metrics(&s2_text, "http://127.0.0.1:18000"), 100.5);
    assert!((tr.live_decode_tps - 200.0).abs() < 1e-6);
    assert!((tr.live_prefill_tps - 1000.0).abs() < 1e-6);
}

#[test]
fn test_splash_age_ms_guard_and_fallbacks() {
    let data = sample_splash_json();
    let snap = parse_splash_status(&data, "http://127.0.0.1:8123");
    assert_eq!(snap.model, "mlx-community/Qwen4-35B-A3B-4bit");
    assert_eq!(snap.subtitle_extra, "Apple M5 Pro");
    assert_eq!(snap.reported_decode_tps, Some(164.4));
    assert_eq!(snap.reported_prefill_tps, Some(1841.7));
    assert!((snap.prefix_cache_pct.unwrap() - 95.8).abs() < 1e-6);
    assert!((snap.spec_accept_pct.unwrap() - 46.4).abs() < 1e-6);

    let mut tr = TrackerState::new("http://127.0.0.1:8123", None);
    tr.update(snap, 10.0);
    assert!((tr.live_decode_tps - 164.4).abs() < 1e-6);

    // 80ms age delta (< 150ms guard) must not spike
    let mut jitter = data.clone();
    jitter["active_requests"][0]["generated_tokens"] = json!(1040);
    jitter["active_requests"][0]["age_ms"] = json!(10080.0);
    tr.update(parse_splash_status(&jitter, "http://127.0.0.1:8123"), 10.1);
    assert!((tr.live_decode_tps - 164.4).abs() < 1e-6);

    // 500ms server age delta with 80 new tokens -> exact 160.0 tok/s, ignoring client dt jitter
    let mut step3 = data.clone();
    step3["metrics"]["itl_ms"]["samples"] = json!(12020);
    step3["active_requests"][0]["generated_tokens"] = json!(1120);
    step3["active_requests"][0]["age_ms"] = json!(10580.0);
    tr.update(parse_splash_status(&step3, "http://127.0.0.1:8123"), 10.2);
    assert!((tr.live_decode_tps - 160.0).abs() < 1e-6);
    assert!((tr.live_tok_per_step.unwrap() - 4.0).abs() < 1e-6);

    // Minimal schema_version 8 fallback: never uses itl_ms.samples as total_gen_tokens
    let minimal = json!({
        "schema_version": 8,
        "instance": {"model": "qwen4-35b"},
        "metrics": {"itl_ms": {"p50": 8.0, "samples": 500}},
        "active_requests": [{"id": 1, "phase": "decode", "prompt_tokens": 1000, "generated_tokens": 200, "age_ms": 2000.0}]
    });
    let msnap = parse_splash_status(&minimal, "http://127.0.0.1:8123");
    assert_eq!(msnap.total_gen_tokens, None);
    assert!((msnap.median_decode_tps.unwrap() - 125.0).abs() < 1e-6);
}

#[test]
fn test_llamacpp_and_sglang_parsers() {
    let slots = sample_slots_json();
    let l_snap = parse_llamacpp(Some(SAMPLE_LLAMACPP), Some(&slots), "http://127.0.0.1:8080");
    assert_eq!(l_snap.model, "qwen2.5-coder-32b-q4_k_m.gguf");
    assert_eq!(l_snap.running_requests, 1);
    assert_eq!(l_snap.kv_cache_detail, "(4,096 tok)");
    assert_eq!(l_snap.active_requests.len(), 1);

    // Live llama-server build with prompt_tokens_cached_total + spec_decode_* + prefill slot
    let live_llamacpp = r#"
llamacpp:prompt_tokens_total 210772
llamacpp:prompt_tokens_cached_total 6.48551e+06
llamacpp:prompt_seconds_total 331.882
llamacpp:tokens_predicted_total 51421
llamacpp:tokens_predicted_seconds_total 660.63
llamacpp:n_tokens_max 117946
llamacpp:spec_decode_num_draft_tokens_total 69043
llamacpp:spec_decode_num_accepted_tokens_total 37503
llamacpp:spec_decode_num_drafts_total 13809
llamacpp:predicted_tokens_seconds 0
llamacpp:requests_processing 1
llamacpp:requests_deferred 0
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 10686
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 8604
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="2"} 7127
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="3"} 5963
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="4"} 5123
"#;
    let live_slots = json!([{
        "id": 0,
        "n_ctx": 131072,
        "is_processing": true,
        "n_prompt_tokens": 24729,
        "n_prompt_tokens_processed": 22654,
        "next_token": [{"n_decoded": 0}]
    }]);
    let l2 = parse_llamacpp(Some(live_llamacpp), Some(&live_slots), "http://127.0.0.1:8000");
    assert!(l2.prefix_cache_pct.unwrap() > 96.0);
    assert_eq!(l2.prefix_cache_hits, Some(6_485_510));
    assert_eq!(l2.spec_label, "Spec K=5");
    assert!((l2.spec_accept_pct.unwrap() - 54.318).abs() < 0.05);
    assert!((l2.spec_tok_per_step.unwrap() - 3.7158).abs() < 0.01);
    assert!(l2.median_decode_tps.unwrap() > 77.0);
    assert!(l2.kv_cache_pct.unwrap() > 17.0);
    assert_eq!(l2.active_requests[0].phase, "prefill");
    assert_eq!(l2.reported_decode_tps, None);

    let s_snap = parse_sglang_metrics(SAMPLE_SGLANG, "http://127.0.0.1:30000");
    assert_eq!(s_snap.model, "deepseek-r1-distill-32b");
    assert_eq!(s_snap.running_requests, 3);
    assert!((s_snap.prefix_cache_pct.unwrap() - 68.5).abs() < 1e-6);
    assert!((s_snap.spec_accept_pct.unwrap() - 72.0).abs() < 1e-6);

    // SGLang realtime_tokens_total preferred over completion-only generation_tokens_total
    let sglang_rt = r#"
sglang:num_running_reqs{model_name="qwen4-35b-a3b-fp8"} 1.0
sglang:generation_tokens_total{model_name="qwen4-35b-a3b-fp8"} 44.0
sglang:realtime_tokens_total{mode="decode",model_name="qwen4-35b-a3b-fp8"} 31562.0
sglang:realtime_tokens_total{mode="prefill_compute",model_name="qwen4-35b-a3b-fp8"} 36835.0
sglang:gen_throughput{model_name="qwen4-35b-a3b-fp8"} 163.7
"#;
    let rt_snap = parse_sglang_metrics(sglang_rt, "http://127.0.0.1:18000");
    assert_eq!(rt_snap.generation_tokens_total, Some(31562.0));
    assert_eq!(rt_snap.prompt_tokens_total, Some(36835.0));
    assert_eq!(rt_snap.total_gen_tokens, Some(31562));
    assert_eq!(rt_snap.reported_decode_tps, Some(163.7));

    // SGLang without --enable-metrics detected via /v1/models fallback
    let models_json = json!({
        "object": "list",
        "data": [{"id": "qwen4-35b-a3b-fp8", "owned_by": "sglang", "max_model_len": 262144}]
    });
    let fallback = parse_openai_models(&models_json, "http://127.0.0.1:18000").unwrap();
    assert_eq!(fallback.backend, "sglang");
    assert_eq!(fallback.model, "qwen4-35b-a3b-fp8");
    assert_eq!(fallback.max_context_tokens, Some(262144));
    assert!(fallback.notice.as_deref().unwrap().contains("--enable-metrics"));

    // Ollama /api/ps
    let ollama_json = json!({
        "models": [{
            "name": "qwen2.5-coder:32b",
            "size": 20_u64 * 1024 * 1024 * 1024,
            "size_vram": 18_u64 * 1024 * 1024 * 1024,
            "context_length": 32768,
            "details": {"quantization_level": "Q4_K_M"}
        }]
    });
    let o_snap = parse_ollama_ps(&ollama_json, "http://127.0.0.1:11434");
    assert_eq!(o_snap.backend, "ollama");
    assert_eq!(o_snap.model, "qwen2.5-coder:32b");
    assert_eq!(o_snap.max_context_tokens, Some(32768));
    assert!(o_snap.subtitle_extra.contains("Q4_K_M"));
    assert!(o_snap.subtitle_extra.contains("90% GPU"));

    // TensorRT-LLM / Triton /metrics
    let trt_text = r#"
nv_trt_llm_request_metrics{model="llama-3-70b",request_type="active"} 4
nv_trt_llm_request_metrics{model="llama-3-70b",request_type="waiting"} 1
nv_trt_llm_kv_cache_block_metrics{model="llama-3-70b",kv_cache_block_type="fraction"} 0.375
trtllm_generation_tokens_total{model="llama-3-70b"} 42000
"#;
    assert_eq!(detect_metrics_backend(trt_text), Some("trtllm"));
    let t_snap = parse_trtllm_metrics(trt_text, "http://127.0.0.1:8002");
    assert_eq!(t_snap.model, "llama-3-70b");
    assert_eq!(t_snap.running_requests, 4);
    assert_eq!(t_snap.waiting_requests, 1);
    assert!((t_snap.kv_cache_pct.unwrap() - 37.5).abs() < 1e-6);

    // Hugging Face TGI /metrics
    let tgi_text = r#"
tgi_batch_current_size 2
tgi_queue_size 3
tgi_request_generated_tokens_sum 15000
tgi_request_input_length_sum 60000
tgi_request_mean_time_per_token_duration_sum 10.0
tgi_request_mean_time_per_token_duration_count 1000.0
"#;
    assert_eq!(detect_metrics_backend(tgi_text), Some("tgi"));
    let h_snap = parse_tgi_metrics(tgi_text, "http://127.0.0.1:8080");
    assert_eq!(h_snap.running_requests, 2);
    assert_eq!(h_snap.waiting_requests, 3);
    assert_eq!(h_snap.total_gen_tokens, Some(15000));
    assert!((h_snap.median_decode_tps.unwrap() - 100.0).abs() < 1e-6);

    // Infernix /metrics
    let infernix_text = r#"
infernix_model_info{model_name="qwen4-35b-a3b-fast",speculative_backend="dflash2",kv="int8"} 1
infernix_max_concurrency 8
infernix_max_context_tokens 262144
infernix_requests_running 2
infernix_requests_waiting 1
infernix_generation_tokens_total 479442
infernix_prefill_tokens_total 1294992
infernix_prompt_tokens_total 33060732
infernix_prompt_tokens_cached_total 31765740
infernix_device_kv_used_pages 23106
infernix_device_kv_capacity_pages 32776
infernix_spec_decode_rounds_total 182991
infernix_spec_decode_draft_tokens_total 489308
infernix_spec_decode_accepted_tokens_total 277161
"#;
    assert_eq!(detect_metrics_backend(infernix_text), Some("infernix"));
    let i_snap = parse_infernix_metrics(infernix_text, "http://127.0.0.1:18000");
    assert_eq!(i_snap.backend, "infernix");
    assert_eq!(i_snap.model, "qwen4-35b-a3b-fast");
    assert_eq!(i_snap.max_context_tokens, Some(262144));
    assert!(i_snap.subtitle_extra.contains("DFLASH2"));
    assert!(i_snap.kv_cache_pct.unwrap() > 70.0);
    assert!(i_snap.spec_accept_pct.unwrap() > 56.0);
    assert!(i_snap.prefix_cache_pct.unwrap() > 96.0);
}

#[test]
fn test_config_and_discovery_helpers() {
    assert_eq!(normalize_url("8000"), "http://127.0.0.1:8000");
    assert_eq!(normalize_url("localhost:8123/"), "http://localhost:8123");
    assert_eq!(
        normalize_url("https://llm.example.com/v1/"),
        "https://llm.example.com"
    );
    assert_eq!(detect_metrics_backend("vllm:num_requests_running 1"), Some("vllm"));
    assert_eq!(detect_metrics_backend("sglang:token_usage 0.2"), Some("sglang"));
    assert_eq!(detect_metrics_backend("llamacpp:tokens_predicted_total 5"), Some("llamacpp"));

    let cfg = parse_config_toml(
        r#"
theme = "emerald"
interval = 0.25
max_tps = 300.0
compact = true
layout = "grid"
urls = ["http://127.0.0.1:8123", "http://127.0.0.1:18000"]
ports = [8000, 8123, 18000]
api_key_file = "~/.config/llm.key"

[titles]
"http://127.0.0.1:8123" = "Splash M5 Pro"
"#,
    );
    assert_eq!(cfg.theme, "emerald");
    assert_eq!(cfg.interval, 0.25);
    assert_eq!(cfg.max_tps, Some(300.0));
    assert!(cfg.compact);
    assert_eq!(cfg.layout, "grid");
    assert_eq!(cfg.ports, vec![8000, 8123, 18000]);
    assert_eq!(cfg.api_key_file.as_deref(), Some("~/.config/llm.key"));
    assert_eq!(cfg.titles.get("http://127.0.0.1:8123").map(String::as_str), Some("Splash M5 Pro"));
}

#[test]
fn test_ui_glyphs_and_border_alignment() {
    for ch in "╭─╮│├┤╰╯◆●○✕█░".chars().chain(SPARK_CHARS.iter().copied()) {
        assert_eq!(char_width(ch), 1, "glyph {ch:?} is not 1-cell wide");
    }

    let snaps = vec![
        parse_vllm_metrics(SAMPLE_VLLM, "http://127.0.0.1:18000"),
        parse_splash_status(&sample_splash_json(), "http://127.0.0.1:8123"),
        parse_llamacpp(Some(SAMPLE_LLAMACPP), Some(&sample_slots_json()), "http://127.0.0.1:8080"),
        parse_sglang_metrics(SAMPLE_SGLANG, "http://127.0.0.1:30000"),
        ServerSnapshot::with_error("vllm", "http://127.0.0.1:7777", "connection refused"),
    ];

    let trackers: Vec<TrackerState> = snaps
        .into_iter()
        .map(|snap| {
            let mut tr = TrackerState::new(snap.url.clone(), None);
            tr.update(snap, 10.0);
            tr.live_decode_tps = 142.5;
            tr.smoothed_decode_tps = 142.5;
            tr.peak_decode_tps = 210.4;
            tr.history.push_back(210.4);
            tr
        })
        .collect();

    for &theme in ALL_THEMES {
        for compact in [false, true] {
            let expected_w = if compact { COMPACT_WIDTH } else { STANDARD_WIDTH };
            for tr in &trackers {
                let lines = render_card(tr, theme, None, compact, 0.5, None);
                for (i, line) in lines.iter().enumerate() {
                    let plain = strip_ansi(line);
                    assert_eq!(
                        display_width(&plain),
                        expected_w,
                        "width mismatch on line {i} for {} (theme={}, compact={compact}): {plain:?}",
                        tr.url,
                        theme.name
                    );
                }
            }
        }
    }

    // Plain no-color has zero ANSI escape sequences
    let plain_theme = get_theme("midnight", true).unwrap();
    for tr in &trackers {
        for line in render_card(tr, plain_theme, None, false, 0.5, None) {
            assert!(!line.contains("\x1b["));
            assert_eq!(display_width(&line), STANDARD_WIDTH);
        }
    }

    // Responsive widths + uniform grid bottom alignment
    for term_cols in [60, 80, 100, 140, 180, 220] {
        let (use_grid, card_w) = resolve_layout(2, term_cols, false, "auto");
        let cards: Vec<Vec<String>> = trackers[..2]
            .iter()
            .map(|tr| render_card(tr, plain_theme, None, false, 0.5, Some(card_w)))
            .collect();
        let rendered = compose_cards(&cards, term_cols, "auto");
        let expected_w = if use_grid { card_w * 2 + 2 } else { card_w };
        for line in rendered.lines() {
            if !line.is_empty() {
                assert_eq!(display_width(line), expected_w);
            }
        }
        if use_grid {
            let last = rendered.lines().last().unwrap();
            assert_eq!(last.matches('╰').count(), 2);
            assert_eq!(last.matches('╯').count(), 2);
        }
        assert!(rendered.contains("Peak 210.4"));
        assert!(!rendered.contains("max 210"));
    }
}
