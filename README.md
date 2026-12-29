# infertop

Lightweight terminal monitor for live LLM inference servers. Written in Rust: single ~430 KB binary, ~2.5 ms startup, ~1.4 MB RAM.

![infertop live terminal demo](assets/demo.gif)

## Install

Pre-built binaries for macOS (arm64 / x86_64) and static Linux (x86_64 / arm64), no Rust toolchain needed:

```bash
curl -fsSL https://raw.githubusercontent.com/qazi0/infertop/main/install.sh | sh
```

Or download directly from [GitHub Releases](https://github.com/qazi0/infertop/releases), or build from source:

```bash
cargo install --git https://github.com/qazi0/infertop
```

## Usage

```bash
infertop                                        # auto-discover local/tunneled servers
infertop --url 8123                             # monitor a single port or URL
infertop --url 8123 --url 18000                 # monitor multiple targets
infertop --url https://llm.example.com/v1 --api-key-file ~/.config/llm.key
infertop --theme emerald                        # midnight (default), emerald, amber, mono
infertop --compact --layout grid --interval 0.25
infertop --once --no-color                      # single plain-text snapshot
```

Default scan ports: `8000, 8123, 18000, 8080, 30000, 11434, 1234, 8002` (override with `--ports`).

## Keys

| Key | Action |
| --- | --- |
| `q`, `Esc`, `Ctrl+C` | Quit |
| `t` | Cycle theme |
| `c` | Toggle compact mode |
| `l` | Cycle layout (`auto`, `stack`, `grid`) |

## Backends

| Backend | Endpoint | Metrics |
| --- | --- | --- |
| vLLM | `/metrics` | decode/prefill tok/s, KV cache + pool size, MTP/spec accept, prefix cache, active/waiting |
| Tessera | `/metrics`, `/v1/models` | decode/prefill tok/s, KV pool usage, spec/DFly2 accept + tok/step, prefix cache, slots, active/waiting |
| Infernix | `/metrics` | decode/prefill tok/s, device KV pages, DFlash2/spec accept + tok/step, prefix cache, active/waiting |
| Splash | `/status` | decode/prefill tok/s (server `age_ms`), memory vs. governor cap, DFlash2 accept, prefix cache, TTFT p50, active requests |
| llama.cpp | `/metrics`, `/slots` | decode/prefill tok/s, KV cache ratio/tokens, active slots, deferred requests |
| SGLang | `/metrics`, `/v1/models` | decode/prefill tok/s, token usage, radix cache hit rate, spec accept rate/length, running/queued |
| TensorRT-LLM | `/metrics` | decode/prefill tok/s, KV cache block usage, active/waiting requests |
| Hugging Face TGI | `/metrics` | decode/prefill tok/s, mean tok/s, batch size, queue size |
| Ollama | `/api/ps` | loaded model, VRAM vs. total size, GPU offload %, quantization, context length |
| LM Studio / OpenAI API | `/v1/models` | online status, loaded model, context length |

## Config

Optional `~/.config/infertop/config.toml` (CLI flags override):

```toml
theme = "midnight"
interval = 0.5
max_tps = 250.0
compact = false
layout = "auto"
ports = [8000, 8123, 18000, 8080, 30000, 11434]
# urls = ["http://127.0.0.1:8123", "http://127.0.0.1:18000"]

[titles]
"http://127.0.0.1:8123" = "Splash Local"
"http://127.0.0.1:18000" = "LaunchPad vLLM"
```

## Tests

```bash
cargo test
```

## License

MIT. See [LICENSE](LICENSE).
