use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::json;

use infertop::backends::infernix::parse_infernix_metrics;
use infertop::backends::llamacpp::parse_llamacpp;
use infertop::backends::ollama::parse_ollama_ps;
use infertop::backends::sglang::parse_sglang_metrics;
use infertop::backends::splash::parse_splash_status;
use infertop::backends::tessera::parse_tessera_metrics;
use infertop::backends::tgi::parse_tgi_metrics;
use infertop::backends::trtllm::parse_trtllm_metrics;
use infertop::backends::vllm::parse_vllm_metrics;
use infertop::backends::{
    detect_metrics_backend, fetch_static_metadata, normalize_url, parse_openai_models,
};
use infertop::config::parse_config_toml;
use infertop::http;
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

    // Cached prompt leaves n_prompt_tokens_processed < n_prompt_tokens while decoding (n_decoded > 0)
    let cached_decode_slots = json!([{
        "id": 0,
        "n_ctx": 131072,
        "is_processing": true,
        "n_prompt_tokens": 24729,
        "n_prompt_tokens_processed": 22654,
        "next_token": [{"n_decoded": 523}]
    }]);
    let l3 = parse_llamacpp(Some(live_llamacpp), Some(&cached_decode_slots), "http://127.0.0.1:8000");
    assert_eq!(l3.active_requests[0].phase, "decode");
    assert_eq!(l3.active_requests[0].generated_tokens, 523);

    let s_snap = parse_sglang_metrics(SAMPLE_SGLANG, "http://127.0.0.1:30000");
    assert_eq!(s_snap.model, "deepseek-r1-distill-32b");
    assert_eq!(s_snap.running_requests, 3);
    assert!((s_snap.prefix_cache_pct.unwrap() - 68.5).abs() < 1e-6);
    assert!((s_snap.spec_accept_pct.unwrap() - 72.0).abs() < 1e-6);

    // SGLang realtime_tokens_total, prefill_cache hits, ITL avg, and run_batch active burst timing
    let sglang_rt = r#"
sglang:num_running_reqs{model_name="qwen4-35b-a3b-fp8"} 1.0
sglang:generation_tokens_total{model_name="qwen4-35b-a3b-fp8"} 44.0
sglang:realtime_tokens_total{mode="decode",model_name="qwen4-35b-a3b-fp8"} 31562.0
sglang:realtime_tokens_total{mode="prefill_compute",model_name="qwen4-35b-a3b-fp8"} 36835.0
sglang:realtime_tokens_total{mode="prefill_cache",model_name="qwen4-35b-a3b-fp8"} 24711808.0
sglang:scheduler_stage_seconds_total{category="run_batch",model_name="qwen4-35b-a3b-fp8"} 800.0
sglang:inter_token_latency_seconds_count{model_name="qwen4-35b-a3b-fp8"} 356000.0
sglang:inter_token_latency_seconds_sum{model_name="qwen4-35b-a3b-fp8"} 1780.0
sglang:gen_throughput{model_name="qwen4-35b-a3b-fp8"} 163.7
"#;
    let rt_snap = parse_sglang_metrics(sglang_rt, "http://127.0.0.1:18000");
    assert_eq!(rt_snap.generation_tokens_total, Some(31562.0));
    assert_eq!(rt_snap.prompt_tokens_total, Some(36835.0));
    assert_eq!(rt_snap.total_gen_tokens, Some(31562));
    assert_eq!(rt_snap.prefix_cache_hits, Some(24_711_808));
    assert_eq!(rt_snap.batch_seconds_total, Some(800.0));
    assert!((rt_snap.median_decode_tps.unwrap() - 200.0).abs() < 1e-6);
    assert_eq!(rt_snap.reported_decode_tps, Some(163.7));

    // A 0.30s decode burst (+120 tokens) inside a 1.50s SSH poll gap should report true 400 tok/s, not 80 tok/s
    let mut sgl_tr = TrackerState::new("http://127.0.0.1:18012", None);
    sgl_tr.update(rt_snap, 10.0);
    let sglang_rt2 = sglang_rt
        .replace("31562.0", "31682.0")
        .replace("800.0", "800.3");
    sgl_tr.update(parse_sglang_metrics(&sglang_rt2, "http://127.0.0.1:18012"), 11.5);
    assert!((sgl_tr.live_decode_tps - 400.0).abs() < 1e-3);

    // 1-tick transient error preserves previous healthy snapshot with stale flag;
    // next healthy tick recovers cleanly with dt spanning the skipped tick.
    let mut rec_tr = TrackerState::new("http://127.0.0.1:18012", None);
    let r0 = parse_sglang_metrics(sglang_rt, "http://127.0.0.1:18012");
    rec_tr.update(r0, 10.0);
    rec_tr.update(ServerSnapshot::with_error("sglang", "http://127.0.0.1:18012", "unreachable"), 11.0);
    assert!(rec_tr.stale);
    assert!(rec_tr.last_snapshot.as_ref().unwrap().error.is_none());
    let retrying_card = render_card(&rec_tr, get_theme("midnight", true).unwrap(), None, false, 0.5, None).join("\n");
    assert!(retrying_card.contains("RETRYING"));
    // Recovery after 2.0s total elapsed with continuous batch (d_batch = 1.9s >= 0.90 * 2.0s) -> exact 200 tok/s
    let r2_text = sglang_rt
        .replace("31562.0", "31962.0")
        .replace("800.0", "801.9");
    rec_tr.update(parse_sglang_metrics(&r2_text, "http://127.0.0.1:18012"), 12.0);
    assert!(!rec_tr.stale);
    assert!((rec_tr.live_decode_tps - 200.0).abs() < 1e-3);

    // 2nd consecutive error transitions to OFFLINE
    sgl_tr.update(ServerSnapshot::with_error("sglang", "http://127.0.0.1:18012", "unreachable"), 12.5);
    assert!(sgl_tr.stale);
    assert!(sgl_tr.last_snapshot.as_ref().unwrap().error.is_none());
    sgl_tr.update(ServerSnapshot::with_error("sglang", "http://127.0.0.1:18012", "unreachable"), 13.5);
    assert!(!sgl_tr.stale);
    assert!(sgl_tr.last_snapshot.as_ref().unwrap().error.is_some());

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

    // Tessera /metrics (must detect as tessera ahead of vllm:kv_* compatibility gauges)
    let tessera_t0 = r#"
tessera:requests_running 1
tessera:requests_waiting 0
tessera:generation_tokens_total 78717
tessera:prompt_tokens_total 5342648
tessera:prompt_tokens_cached_total 5152277
tessera:time_per_output_token_seconds_sum 0.780553
tessera:time_per_output_token_seconds_count 136
tessera:spec_accepted_tokens_total 52000
tessera:spec_draft_tokens_total 96948
tessera:spec_verify_steps_total 26808
tessera:spec_draft_us_total 61498618
tessera:spec_verify_us_total 406856615
vllm:kv_active_tokens 131072
vllm:kv_cache_size_tokens 262144
"#;
    assert_eq!(detect_metrics_backend(tessera_t0), Some("tessera"));
    let ts0 = parse_tessera_metrics(tessera_t0, "http://127.0.0.1:18082");
    assert_eq!(ts0.backend, "tessera");
    assert_eq!(ts0.running_requests, 1);
    assert_eq!(ts0.total_gen_tokens, Some(78717));
    assert!((ts0.kv_cache_pct.unwrap() - 50.0).abs() < 1e-6);
    assert_eq!(ts0.kv_cache_detail, "(131K / 262K tok)");
    assert!(ts0.prefix_cache_pct.unwrap() > 96.0);
    assert_eq!(ts0.prefix_cache_hits, Some(5_152_277));
    assert!((ts0.spec_accept_pct.unwrap() - 53.637).abs() < 0.05);
    assert!((ts0.spec_tok_per_step.unwrap() - 2.9397).abs() < 0.01);
    assert!((ts0.median_decode_tps.unwrap() - 174.235).abs() < 0.1);

    // Partial-tick Tessera burst (0.7873s active spec time inside 1.50s poll) reports true ~147.3 tok/s
    // and computes uncached prefill rate (+1,039 compute tokens / 1.50s = 692.7 tok/s)
    let tessera_t1 = r#"
tessera:requests_running 1
tessera:requests_waiting 0
tessera:generation_tokens_total 78834
tessera:prompt_tokens_total 5402152
tessera:prompt_tokens_cached_total 5210742
tessera:time_per_output_token_seconds_sum 0.780553
tessera:time_per_output_token_seconds_count 136
tessera:spec_accepted_tokens_total 52070
tessera:spec_draft_tokens_total 97103
tessera:spec_verify_steps_total 26854
tessera:spec_draft_us_total 61606770
tessera:spec_verify_us_total 407535757
vllm:kv_active_tokens 262144
vllm:kv_cache_size_tokens 262144
"#;
    let mut ttr = TrackerState::new("http://127.0.0.1:18082", None);
    ttr.update(ts0, 10.0);
    ttr.update(parse_tessera_metrics(tessera_t1, "http://127.0.0.1:18082"), 11.5);
    assert!((ttr.live_decode_tps - (116.0 / 0.787294)).abs() < 0.1);
    assert!((ttr.live_prefill_tps - (1039.0 / 1.5)).abs() < 0.5);

    // Continuous Tessera decode (>= 90% of dt) uses end-to-end wall_tps
    let tessera_t2 = tessera_t1
        .replace("78834", "79034")
        .replace("52070", "52200")
        .replace("26854", "26924")
        .replace("407535757", "408485757");
    ttr.update(parse_tessera_metrics(&tessera_t2, "http://127.0.0.1:18082"), 12.5);
    assert!((ttr.live_decode_tps - 200.0).abs() < 0.1);

    // Tessera DFly2 counters fallback (including zeroed spec_* counters and zero dfly_emitted_total)
    let tessera_dfly = r#"
tessera:requests_running 1
tessera:generation_tokens_total 500
tessera:spec_draft_tokens_total 0
tessera:spec_verify_steps_total 0
tessera:dfly_drafted_total 1000
tessera:dfly_accepted_total 600
tessera:dfly_emitted_total 850
tessera:dfly_rounds_total 250
"#;
    let tdf = parse_tessera_metrics(tessera_dfly, "http://127.0.0.1:18081");
    assert_eq!(tdf.spec_label, "DFly2 Accept");
    assert!((tdf.spec_accept_pct.unwrap() - 60.0).abs() < 1e-6);
    assert!((tdf.spec_tok_per_step.unwrap() - 3.4).abs() < 1e-6);

    let tessera_dfly_zero_emit = tessera_dfly.replace("850", "0");
    let tdf0 = parse_tessera_metrics(&tessera_dfly_zero_emit, "http://127.0.0.1:18081");
    assert!((tdf0.spec_tok_per_step.unwrap() - 3.4).abs() < 1e-6);

    // Non-speculative Tessera, idle d_gen == 0, and counter reset
    let mut t_nonspec = TrackerState::new("http://127.0.0.1:18081", None);
    let ns0 = "tessera:requests_running 1\ntessera:generation_tokens_total 100\ntessera:spec_draft_tokens_total 0\ntessera:spec_verify_steps_total 0\ntessera:spec_draft_us_total 0\ntessera:spec_verify_us_total 0\n";
    let ns1 = "tessera:requests_running 1\ntessera:generation_tokens_total 250\ntessera:spec_draft_tokens_total 0\ntessera:spec_verify_steps_total 0\ntessera:spec_draft_us_total 0\ntessera:spec_verify_us_total 0\n";
    t_nonspec.update(parse_tessera_metrics(ns0, "http://127.0.0.1:18081"), 10.0);
    t_nonspec.update(parse_tessera_metrics(ns1, "http://127.0.0.1:18081"), 11.0);
    assert!((t_nonspec.live_decode_tps - 150.0).abs() < 1e-6);
    // Idle tick (d_gen == 0) reports 0.0
    t_nonspec.update(parse_tessera_metrics(ns1, "http://127.0.0.1:18081"), 12.0);
    assert_eq!(t_nonspec.live_decode_tps, 0.0);
    // Counter reset on server restart reports 0.0
    t_nonspec.update(parse_tessera_metrics(ns0, "http://127.0.0.1:18081"), 13.0);
    assert_eq!(t_nonspec.live_decode_tps, 0.0);

    // Label/comment mention of "tessera:" inside another backend must NOT hijack detection
    assert_eq!(
        detect_metrics_backend("# HELP tessera: fake comment\nvllm:num_requests_running{model_name=\"tessera:7b\"} 1"),
        Some("vllm")
    );

    // Tessera /v1/models fallback with max_model_len: null -> context_length + slots
    let tessera_models_json = json!({
        "object": "list",
        "data": [{"id": "eval-model", "owned_by": "tessera", "max_model_len": null, "context_length": 262144, "slots": 1}]
    });
    let t_fallback = parse_openai_models(&tessera_models_json, "http://127.0.0.1:18082").unwrap();
    assert_eq!(t_fallback.backend, "tessera");
    assert_eq!(t_fallback.max_context_tokens, Some(262144));
    assert_eq!(t_fallback.subtitle_extra, "1 slot");

    // fetch_static_metadata over loopback HTTP handles max_model_len: null -> context_length and slots
    let body = r#"{"object":"list","data":[{"id":"eval-model","max_model_len":null,"context_length":262144,"slots":2}]}"#;
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let (meta_url, mh) = spawn_mock_http(vec![(Duration::ZERO, resp.into_bytes())], Duration::ZERO);
    let base_meta_url = meta_url.trim_end_matches("/metrics");
    let meta = fetch_static_metadata(base_meta_url, "tessera", Duration::from_secs(2), None);
    assert_eq!(meta.model.as_deref(), Some("eval-model"));
    assert_eq!(meta.max_ctx, Some(262144));
    assert_eq!(meta.subtitle.as_deref(), Some("2 slots"));
    let _ = mh.join();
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

    let mut tessera_ui_snap = parse_tessera_metrics(
        r#"
tessera:requests_running 1
tessera:requests_waiting 0
tessera:generation_tokens_total 89943
tessera:prompt_tokens_total 6019000
tessera:prompt_tokens_cached_total 5811031
tessera:spec_accepted_tokens_total 52070
tessera:spec_draft_tokens_total 97103
tessera:spec_verify_steps_total 26854
vllm:kv_active_tokens 131072
vllm:kv_cache_size_tokens 262144
"#,
        "http://127.0.0.1:18082",
    );
    tessera_ui_snap.model = "eval-model".to_string();
    tessera_ui_snap.subtitle_extra = "1 slot".to_string();
    tessera_ui_snap.max_context_tokens = Some(262144);

    let mut tessera_dfly_snap = parse_tessera_metrics(
        r#"
tessera:requests_running 1
tessera:generation_tokens_total 500
tessera:dfly_drafted_total 1000
tessera:dfly_accepted_total 600
tessera:dfly_emitted_total 850
tessera:dfly_rounds_total 250
"#,
        "http://127.0.0.1:18081",
    );
    tessera_dfly_snap.model = "eval-model".to_string();
    tessera_dfly_snap.subtitle_extra = "2 slots".to_string();
    tessera_dfly_snap.max_context_tokens = Some(1048576);

    let snaps = vec![
        parse_vllm_metrics(SAMPLE_VLLM, "http://127.0.0.1:18000"),
        parse_splash_status(&sample_splash_json(), "http://127.0.0.1:8123"),
        parse_llamacpp(Some(SAMPLE_LLAMACPP), Some(&sample_slots_json()), "http://127.0.0.1:8080"),
        parse_sglang_metrics(SAMPLE_SGLANG, "http://127.0.0.1:30000"),
        tessera_ui_snap,
        tessera_dfly_snap,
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

fn spawn_mock_http(chunks: Vec<(Duration, Vec<u8>)>, hold_open: Duration) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().unwrap().port();
    let handle = thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
            let mut req_buf = [0u8; 1024];
            let _ = stream.read(&mut req_buf);
            for (delay, data) in chunks {
                if !delay.is_zero() {
                    thread::sleep(delay);
                }
                if stream.write_all(&data).is_err() {
                    break;
                }
                let _ = stream.flush();
            }
            if !hold_open.is_zero() {
                thread::sleep(hold_open);
            }
        }
    });
    (format!("http://127.0.0.1:{port}/metrics"), handle)
}

#[test]
fn test_http_framing_and_truncation_safety() {
    // 1. Complete Content-Length returns immediately without waiting for slow remote FIN
    let (url, h) = spawn_mock_http(
        vec![(Duration::ZERO, b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello".to_vec())],
        Duration::from_millis(600),
    );
    let t0 = Instant::now();
    let res = http::get_text(&url, Duration::from_secs(2), None);
    assert_eq!(res.as_deref(), Some("hello"));
    assert!(t0.elapsed() < Duration::from_millis(300), "stalled waiting for FIN");
    let _ = h.join();

    // 2. Fragmented headers across multiple TCP writes
    let (url, h) = spawn_mock_http(
        vec![
            (Duration::ZERO, b"HTTP/1.1 200 ".to_vec()),
            (Duration::from_millis(10), b"OK\r\nContent-Le".to_vec()),
            (Duration::from_millis(10), b"ngth: 4\r\n\r\nbo".to_vec()),
            (Duration::from_millis(10), b"dy".to_vec()),
        ],
        Duration::ZERO,
    );
    assert_eq!(http::get_text(&url, Duration::from_secs(2), None).as_deref(), Some("body"));
    let _ = h.join();

    // 3. Transfer-Encoding: chunked overrides short Content-Length across delayed TCP writes
    // and handles chunk extensions + trailers without waiting for FIN
    let (url, h) = spawn_mock_http(
        vec![
            (
                Duration::ZERO,
                b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\nTransfer-Encoding: chunked\r\n\r\n5;ext=1\r\nhello\r\n"
                    .to_vec(),
            ),
            (
                Duration::from_millis(20),
                b"6\r\n world\r\n0;last=yes\r\nX-Trailer: ok\r\n\r\n".to_vec(),
            ),
        ],
        Duration::from_millis(500),
    );
    let t0 = Instant::now();
    let res = http::get_text(&url, Duration::from_secs(2), None);
    assert_eq!(res.as_deref(), Some("hello world"));
    assert!(t0.elapsed() < Duration::from_millis(300));
    let _ = h.join();

    // 4. Premature EOF before Content-Length bytes arrive must fail (no silent truncation)
    let (url, h) = spawn_mock_http(
        vec![(Duration::ZERO, b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\npartial".to_vec())],
        Duration::ZERO,
    );
    assert_eq!(http::get_text(&url, Duration::from_secs(2), None), None);
    let _ = h.join();

    // 5. Mid-body timeout before Content-Length bytes arrive must fail
    let (url, h) = spawn_mock_http(
        vec![(Duration::ZERO, b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\npartial".to_vec())],
        Duration::from_millis(400),
    );
    assert_eq!(http::get_text(&url, Duration::from_millis(120), None), None);
    let _ = h.join();

    // 6. Premature EOF mid-chunked body (missing zero chunk) must fail
    let (url, h) = spawn_mock_http(
        vec![(Duration::ZERO, b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n".to_vec())],
        Duration::ZERO,
    );
    assert_eq!(http::get_text(&url, Duration::from_secs(2), None), None);
    let _ = h.join();

    // 7. Malformed chunk delimiter must fail immediately
    let (url, h) = spawn_mock_http(
        vec![(Duration::ZERO, b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhelloXX0\r\n\r\n".to_vec())],
        Duration::from_millis(500),
    );
    let t0 = Instant::now();
    assert_eq!(http::get_text(&url, Duration::from_secs(2), None), None);
    assert!(t0.elapsed() < Duration::from_millis(300));
    let _ = h.join();

    // 8. 103 Early Hints followed by 200 OK skips informational headers cleanly
    let (url, h) = spawn_mock_http(
        vec![(
            Duration::ZERO,
            b"HTTP/1.1 103 Early Hints\r\nLink: </style.css>; rel=preload\r\n\r\nHTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok".to_vec(),
        )],
        Duration::ZERO,
    );
    assert_eq!(http::get_text(&url, Duration::from_secs(2), None).as_deref(), Some("ok"));
    let _ = h.join();

    // 9. 204 No Content returns immediately without waiting for FIN
    let (url, h) = spawn_mock_http(
        vec![(Duration::ZERO, b"HTTP/1.1 204 No Content\r\n\r\n".to_vec())],
        Duration::from_millis(500),
    );
    let t0 = Instant::now();
    assert_eq!(http::get_text(&url, Duration::from_secs(2), None).as_deref(), Some(""));
    assert!(t0.elapsed() < Duration::from_millis(300));
    let _ = h.join();
}

#[test]
fn test_sglang_edge_cases_and_burst_safety() {
    // 1. Multi-worker DP disables burst batch timing (avoids dividing aggregate tokens by summed worker-seconds)
    let dp_t0 = r#"
sglang:realtime_tokens_total{dp_rank="0",tp_rank="0",mode="decode",model_name="m"} 1000.0
sglang:realtime_tokens_total{dp_rank="1",tp_rank="0",mode="decode",model_name="m"} 1000.0
sglang:scheduler_stage_seconds_total{dp_rank="0",tp_rank="0",category="run_batch",model_name="m"} 10.0
sglang:scheduler_stage_seconds_total{dp_rank="1",tp_rank="0",category="run_batch",model_name="m"} 10.0
sglang:gen_throughput{dp_rank="0",tp_rank="0",model_name="m"} 400.0
"#;
    let dp_t1 = r#"
sglang:realtime_tokens_total{dp_rank="0",tp_rank="0",mode="decode",model_name="m"} 1120.0
sglang:realtime_tokens_total{dp_rank="1",tp_rank="0",mode="decode",model_name="m"} 1120.0
sglang:scheduler_stage_seconds_total{dp_rank="0",tp_rank="0",category="run_batch",model_name="m"} 10.3
sglang:scheduler_stage_seconds_total{dp_rank="1",tp_rank="0",category="run_batch",model_name="m"} 10.3
sglang:gen_throughput{dp_rank="0",tp_rank="0",model_name="m"} 400.0
"#;
    let s0 = parse_sglang_metrics(dp_t0, "http://127.0.0.1:18012");
    assert_eq!(s0.batch_seconds_total, None);
    let mut tr = TrackerState::new("http://127.0.0.1:18012", None);
    tr.update(s0, 10.0);
    tr.update(parse_sglang_metrics(dp_t1, "http://127.0.0.1:18012"), 11.5);
    // Uses aggregate wall rate 240 / 1.5 = 160.0 tok/s (neither 400 from summed worker-seconds nor stale gauge)
    assert!((tr.live_decode_tps - 160.0).abs() < 1e-3);

    // 2. Completion-only fallback (no realtime_tokens_total) must NOT divide by run_batch
    let comp_t0 = r#"
sglang:generation_tokens_total{tp_rank="0",model_name="m"} 5000.0
sglang:scheduler_stage_seconds_total{tp_rank="0",category="run_batch",model_name="m"} 50.0
"#;
    let comp_t1 = r#"
sglang:generation_tokens_total{tp_rank="0",model_name="m"} 6000.0
sglang:scheduler_stage_seconds_total{tp_rank="0",category="run_batch",model_name="m"} 50.1
"#;
    let c0 = parse_sglang_metrics(comp_t0, "http://127.0.0.1:18012");
    assert_eq!(c0.batch_seconds_total, None);
    let mut ctr = TrackerState::new("http://127.0.0.1:18012", None);
    ctr.update(c0, 10.0);
    ctr.update(parse_sglang_metrics(comp_t1, "http://127.0.0.1:18012"), 11.0);
    assert!((ctr.live_decode_tps - 1000.0).abs() < 1e-3);

    // 3. Single worker with both forward_overlap="none" and "overlap" sums cleanly, handles
    // mixed prefill+decode burst, stale gauge suppression, thresholds, missing batch, and reset
    let base = |dec: f64, pre: f64, rb_none: f64, rb_ov: f64, gauge: f64| {
        format!(
            r#"
sglang:num_running_reqs{{tp_rank="0",model_name="m"}} 1.0
sglang:realtime_tokens_total{{tp_rank="0",mode="decode",model_name="m"}} {dec}
sglang:realtime_tokens_total{{tp_rank="0",mode="prefill_compute",model_name="m"}} {pre}
sglang:scheduler_stage_seconds_total{{tp_rank="0",category="run_batch",forward_overlap="none",model_name="m"}} {rb_none}
sglang:scheduler_stage_seconds_total{{tp_rank="0",category="run_batch",forward_overlap="overlap",model_name="m"}} {rb_ov}
sglang:gen_throughput{{tp_rank="0",model_name="m"}} {gauge}
sglang:inter_token_latency_seconds_count{{model_name="m"}} 2000.0
sglang:inter_token_latency_seconds_sum{{model_name="m"}} 10.0
"#
        )
    };
    let mut strk = TrackerState::new("http://127.0.0.1:18012", None);
    strk.update(parse_sglang_metrics(&base(100.0, 500.0, 10.0, 5.0, 999.0), "http://127.0.0.1:18012"), 10.0);
    // Mixed prefill (+100 tok) + decode (+200 tok) in 0.50s (0.20 none + 0.30 overlap) inside 1.50s poll -> 400 tok/s
    strk.update(parse_sglang_metrics(&base(300.0, 600.0, 10.2, 5.3, 999.0), "http://127.0.0.1:18012"), 11.5);
    assert!((strk.live_decode_tps - 400.0).abs() < 1e-3);
    // Below 0.05s threshold (d_batch = 0.04s) falls back to wall rate (20 / 1.0 = 20 tok/s), ignoring stale 999 gauge
    strk.update(parse_sglang_metrics(&base(320.0, 600.0, 10.24, 5.3, 999.0), "http://127.0.0.1:18012"), 12.5);
    assert!((strk.live_decode_tps - 20.0).abs() < 1e-3);
    // At >= 90% of dt (d_batch = 0.90s, dt = 1.0s) falls back to wall rate (180 / 1.0 = 180 tok/s)
    strk.update(parse_sglang_metrics(&base(500.0, 600.0, 11.14, 5.3, 999.0), "http://127.0.0.1:18012"), 13.5);
    assert!((strk.live_decode_tps - 180.0).abs() < 1e-3);
    // Missing batch_seconds_total on tick 4 invalidates prev_batch_seconds so tick 5 uses wall rate
    let no_batch = r#"
sglang:num_running_reqs{tp_rank="0",model_name="m"} 1.0
sglang:realtime_tokens_total{tp_rank="0",mode="decode",model_name="m"} 600.0
sglang:realtime_tokens_total{tp_rank="0",mode="prefill_compute",model_name="m"} 600.0
"#;
    strk.update(parse_sglang_metrics(no_batch, "http://127.0.0.1:18012"), 14.5);
    assert!((strk.live_decode_tps - 100.0).abs() < 1e-3);
    strk.update(parse_sglang_metrics(&base(700.0, 600.0, 11.34, 5.3, 999.0), "http://127.0.0.1:18012"), 15.5);
    assert!((strk.live_decode_tps - 100.0).abs() < 1e-3);
    // Counter reset (server restart) reports 0.0 instead of spiking
    strk.update(parse_sglang_metrics(&base(10.0, 20.0, 0.2, 0.0, 999.0), "http://127.0.0.1:18012"), 16.5);
    assert_eq!(strk.live_decode_tps, 0.0);

    // 4. Idle SGLang history shows avg 0 on History line while keeping lifetime (Avg 200.0) on Decode Speed line
    let idle_sgl = r#"
sglang:num_running_reqs{tp_rank="0",model_name="m"} 0.0
sglang:realtime_tokens_total{tp_rank="0",mode="decode",model_name="m"} 1000.0
sglang:inter_token_latency_seconds_count{model_name="m"} 2000.0
sglang:inter_token_latency_seconds_sum{model_name="m"} 10.0
"#;
    let mut idle_tr = TrackerState::new("http://127.0.0.1:18012", None);
    idle_tr.update(parse_sglang_metrics(idle_sgl, "http://127.0.0.1:18012"), 10.0);
    let plain = get_theme("midnight", true).unwrap();
    let card = render_card(&idle_tr, plain, None, false, 0.5, None).join("\n");
    assert!(card.contains("(Avg 200.0)"));
    assert!(card.contains("avg 0"));

    // 5. Live ITL-delta burst handling:
    // (a) Short streaming burst with lagged run_batch (d_batch == 0.0) inside 1.3s SSH poll
    //     must report true ITL speed (352 tok/s), not wall-diluted 68.5 tok/s.
    // (b) Heavy prefill + short decode burst (60K prefill, 91 decode, d_batch = 5.7s)
    //     must report true ITL decode speed (350 tok/s), without prefill contamination.
    // (c) Multi-stream concurrent load (wall 600 tok/s > per-stream ITL 150 tok/s)
    //     keeps full aggregate wall throughput (600 tok/s).
    // (d) Counter provenance switch (realtime -> completion-only) invalidates baseline cleanly.
    let itl_frame = |dec: f64, pre: f64, rb: f64, itl_c: f64, itl_s: f64| {
        format!(
            r#"
sglang:num_running_reqs{{tp_rank="0",model_name="m"}} 1.0
sglang:realtime_tokens_total{{tp_rank="0",mode="decode",model_name="m"}} {dec}
sglang:realtime_tokens_total{{tp_rank="0",mode="prefill_compute",model_name="m"}} {pre}
sglang:scheduler_stage_seconds_total{{tp_rank="0",category="run_batch",model_name="m"}} {rb}
sglang:inter_token_latency_seconds_count{{model_name="m"}} {itl_c}
sglang:inter_token_latency_seconds_sum{{model_name="m"}} {itl_s}
"#
        )
    };
    let mut itr = TrackerState::new("http://127.0.0.1:18012", None);
    itr.update(parse_sglang_metrics(&itl_frame(1000.0, 5000.0, 100.0, 1000.0, 5.0), "http://127.0.0.1:18012"), 10.0);
    // (a) +89 decode, lagged d_batch=0.0, +88 ITL tokens in 0.25s -> 352.0 tok/s
    itr.update(parse_sglang_metrics(&itl_frame(1089.0, 5030.0, 100.0, 1088.0, 5.25), "http://127.0.0.1:18012"), 11.3);
    assert!((itr.live_decode_tps - 352.0).abs() < 1e-3);
    // (b) +60000 prefill, +91 decode, d_batch=5.7s, +91 ITL tokens in 0.26s -> 350.0 tok/s
    itr.update(parse_sglang_metrics(&itl_frame(1180.0, 65030.0, 105.7, 1179.0, 5.51), "http://127.0.0.1:18012"), 17.3);
    assert!((itr.live_decode_tps - 350.0).abs() < 1e-3);
    // (c) Multi-stream: +600 decode in 1.0s (wall=600) while per-stream ITL is 600 / 4.0s = 150 -> 600.0 tok/s
    itr.update(parse_sglang_metrics(&itl_frame(1780.0, 65030.0, 106.7, 1779.0, 9.51), "http://127.0.0.1:18012"), 18.3);
    assert!((itr.live_decode_tps - 600.0).abs() < 1e-3);
    // (d) Provenance switch from realtime_tokens_total to completion-only generation_tokens_total -> 0.0
    let comp_switch = r#"
sglang:num_running_reqs{tp_rank="0",model_name="m"} 0.0
sglang:generation_tokens_total{model_name="m"} 5000.0
sglang:inter_token_latency_seconds_count{model_name="m"} 1779.0
sglang:inter_token_latency_seconds_sum{model_name="m"} 9.51
"#;
    itr.update(parse_sglang_metrics(comp_switch, "http://127.0.0.1:18012"), 19.3);
    assert_eq!(itr.live_decode_tps, 0.0);
    // (e) Completion-only server actively streaming with d_gen=0 still reports live ITL speed
    let comp_active = r#"
sglang:num_running_reqs{tp_rank="0",model_name="m"} 1.0
sglang:generation_tokens_total{model_name="m"} 5000.0
sglang:inter_token_latency_seconds_count{model_name="m"} 1879.0
sglang:inter_token_latency_seconds_sum{model_name="m"} 10.01
"#;
    itr.update(parse_sglang_metrics(comp_active, "http://127.0.0.1:18012"), 20.3);
    assert!((itr.live_decode_tps - 200.0).abs() < 1e-3);
}
