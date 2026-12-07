# Wepm

Use tencent WePocketModel.

## Setup

```sh
uv init
uv python pin 3.14
uv add huggingface_hub
uv add 'httpx[socks]'
uv run hf download tencent/WePocketModel1.0-4B-MLX --local-dir WePocketModel1.0-4B-MLX
uv add -r WePocketModel1.0-4B-MLX/requirements.txt
```

## CLI

`main.py` wraps `wepm_mlx.runtime.WePMRuntime` from the downloaded export (`WePocketModel1.0-4B-MLX/runtime`) with four tasks. The runtime path is added to `sys.path` automatically when the export sits next to `main.py`; exporting it explicitly also works:

```sh
export PYTHONPATH="$PWD/WePocketModel1.0-4B-MLX/runtime"
```

### generation

```sh
uv run main.py generate --prompt "Describe this image in one sentence." --image demo.jpg \
    --max-new-tokens 64 --output out/generation.json

# {"content": [{"type": "image", "path": "a.jpg"}, {"type": "text", "text": "..."}]}
uv run main.py generate --content-json content.json --max-new-tokens 64
```

### embedding

```sh
uv run main.py embed --prompt "Find similar landscape photos." --image demo.jpg \
    --embedding-dim 1024 --embedding-dim 2048 --output out/embedding.json
```

`--embedding-dim` is repeatable and accepts the MRL dims 64/128/256/512/1024/2048 (default: all of them). The terminal prints a preview; `--output` writes the full vectors.

### decision (JEV)

```sh
uv run main.py decision --decision-json request.json --output out/decision.json
```

`request.json` uses the documented `choice` / `score` / `noul` protocol:

```json
{
  "state": "The user asks to book a table.",
  "questions": {
    "q": {
      "type": "choice",
      "instructions": "What should happen next?",
      "criteria": {
        "call": "call the restaurant",
        "menu": "show the menu",
        "ignore": "ignore"
      }
    }
  }
}
```

### server (Ollama-compatible HTTP API)

```sh
uv run main.py server --host 127.0.0.1 --port 11434 --model-name wepm:latest
```

| Endpoint | Purpose |
| --- | --- |
| `POST /api/generate` | generation from `prompt` plus optional base64 `images`, streaming (`"stream": true`, NDJSON) or blocking |
| `POST /api/embed` | embeddings for `input` (a string, an array of strings, or `{"image": <base64>}` objects) |
| `GET /api/tags` | the single served model, so Ollama clients can discover it |
| `GET /api/version` | server version |

```sh
curl http://127.0.0.1:11434/api/generate -d '{"prompt": "Hello", "stream": false}'
```

`/api/embed` returns one L2-normalized vector per input item (images accept raw base64 or a `data:image/...;base64` URI). The MRL dimension defaults to the full 2048; pass `"dimensions": 1024` (or `"options": {"dim": 1024}`) to pick 64/128/256/512/1024/2048.

```sh
curl http://127.0.0.1:11434/api/embed -d '{"input": "a red car"}'
curl http://127.0.0.1:11434/api/embed \
  -d '{"input": ["a red car", "a blue car"], "dimensions": 1024}'
curl http://127.0.0.1:11434/api/embed \
  -d '{"input": [{"image": "<base64 image>"}]}'
```

Behaviour notes:

* Requests are serialized on one inference thread (MLX streams are thread-local); `/api/generate` from the official `ollama` Python client works for both modes.
* `options.num_predict` is clamped to `1..512` (non-positive means the full 512); `num_ctx`, `temperature`, `seed` and `stop` are accepted but ignored — decoding is greedy.
* `system` is prepended to the prompt, and `format` / `raw` / `keep_alive` are ignored.
* Only `/api/generate` and `/api/embed` exist; `/api/chat` and other Ollama endpoints return 404.

Every task shares the model flags `--model`, `--revision`, `--dtype`, `--quantize-bits` and `--quantize-group-size`:

```sh
uv run main.py server --quantize-bits 4       # ~4.3 GiB resident instead of ~9 GiB
```
