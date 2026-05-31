# two-brains-one-proxy

A modular, local AI coding environment: a custom **FastAPI gateway** that speaks
the OpenAI API and routes requests to multiple local **vLLM** Mixture-of-Experts
(MoE) backends by model alias. Point Aider, Continue.dev, or any OpenAI-compatible
tool at a single endpoint and switch models with a string.

```
  client (Aider / Continue.dev)
              │  OpenAI API  (http://localhost:4000/v1)
              ▼
     ┌──────────────────┐   model="qwen3.6"     ┌──────────────┐
     │  fastapi-gateway  │ ────────────────────▶ │  vllm-qwen   │ :8000
     │      :4000        │   model="deepseek-v2" ├──────────────┤
     │  (alias router +  │ ────────────────────▶ │ vllm-deepseek│ :8001
     │   SSE streaming)  │   model="coder-lite"  ├──────────────┤
     └──────────────────┘ ────────────────────▶ │vllm-coder-lite│:8002
                                                 └──────────────┘
```

## Why a gateway?

- **One stable endpoint.** Tools only ever talk to `:4000`; backends come and go.
- **Routing is data, not code.** Aliases map to upstream URLs via env vars.
- **Streaming-native.** SSE chunks are relayed verbatim, so the OpenAI
  `data: {...}\n\n` framing and terminal `[DONE]` reach the client untouched —
  exactly what Aider and Continue.dev need for incremental code generation.
- **Extensible.** An async `MiddlewarePipeline` runs ordered hooks before every
  request is forwarded — the injection seam for future RAG / LangGraph logic,
  with no endpoint changes.

## Repository layout

```
.
├── docker-compose.yml          # gateway + 3 vLLM backends (NVIDIA toolkit)
├── Gateway/
│   ├── Dockerfile              # slim, non-root gateway image
│   ├── requirements.txt        # runtime deps
│   ├── requirements-dev.txt    # test/lint deps
│   └── app/                    # the gateway package
│       ├── __init__.py
│       ├── config.py           # env-driven Settings
│       ├── routing.py          # alias -> backend URL (pure, tested)
│       ├── middleware.py       # async pipeline (RAG/LangGraph seam)
│       ├── proxy.py            # buffered + SSE streaming forwarders
│       └── main.py             # FastAPI app + endpoints
├── tests/                      # unit tests (routing, middleware)
├── setup.sh                    # installs Aider against the gateway
├── continue_config_snippet.md  # Continue.dev config
├── .env.example                # copy to .env
└── pyproject.toml              # pytest + ruff config
```

## GPU sizing (read this first)

`gpu-memory-utilization` reserves a *fraction of total VRAM*; it does **not**
shrink a model. The large MoE checkpoints below need far more than 6GB:

| Backend          | Model                                   | Alias        | Fits 6GB? | Profile   |
|------------------|-----------------------------------------|--------------|-----------|-----------|
| `vllm-coder-lite`| `Qwen/Qwen2.5-Coder-3B-Instruct-AWQ`    | `coder-lite` | ✅ (~2GB)  | default   |
| `vllm-deepseek`  | `deepseek-ai/DeepSeek-Coder-V2-Lite-Base`| `deepseek-v2`| ❌ (~16B)  | `big-gpu` |
| `vllm-qwen`      | `qwen/Qwen3.6-35B-A3B-AWQ`              | `qwen3.6`    | ❌ (~35B)  | `big-gpu` |

So **`coder-lite` starts by default** (the only thing that fits 6GB today). The
big backends are gated behind the `big-gpu` profile for the 32GB GPU later.

> Verify exact Hugging Face repo IDs before first launch; `qwen/Qwen3.6-...`
> in particular should be confirmed against an actual repo.

## Prerequisites

- Docker + Docker Compose
- NVIDIA GPU with drivers + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

## Quick start

```bash
cp .env.example .env          # add HF_TOKEN if pulling gated repos
docker compose up --build     # gateway + coder-lite (6GB-friendly)

# later, on a 32GB GPU:
docker compose --profile big-gpu up --build   # adds qwen3.6 + deepseek-v2
```

Verify the gateway:

```bash
curl http://localhost:4000/healthz
curl http://localhost:4000/v1/models
```

## Connecting tools

- **Aider:** run `./setup.sh` — it creates a venv, installs `aider-chat`, and
  prints the exact launch command (defaults to the `coder-lite` alias).
- **Continue.dev:** see [`continue_config_snippet.md`](continue_config_snippet.md).

## Endpoints

| Method | Path                   | Purpose                              |
|--------|------------------------|--------------------------------------|
| POST   | `/v1/chat/completions` | OpenAI chat, routed by `model` alias |
| GET    | `/v1/models`           | Lists routable aliases               |
| GET    | `/healthz`             | Liveness probe                       |

## Development

```bash
cd Gateway && pip install -r requirements.txt -r requirements-dev.txt
cd .. && pytest          # unit tests (no GPU required)
ruff check .             # lint
```

## License

[MIT](LICENSE)
