#!/usr/bin/env python3
"""WePM CLI on MLX: generation, embedding, decision and an Ollama-compatible server.

Run from the repository root after downloading the MLX export::

    export PYTHONPATH="$PWD/WePocketModel1.0-4B-MLX/runtime"
    uv run main.py generate --prompt "Describe this image." --image demo.jpg
    uv run main.py embed --prompt "Find landscape photos." --embedding-dim 1024
    uv run main.py decision --decision-json request.json
    uv run main.py server --port 11434

``main.py`` also appends ``WePocketModel1.0-4B-MLX/runtime`` to ``sys.path`` when that
directory exists, so exporting ``PYTHONPATH`` is optional.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import queue
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
BUNDLED_DIR = ROOT / "WePocketModel1.0-4B-MLX"
BUNDLED_RUNTIME = BUNDLED_DIR / "runtime"
if (BUNDLED_RUNTIME / "wepm_mlx").is_dir() and str(BUNDLED_RUNTIME) not in sys.path:
    sys.path.append(str(BUNDLED_RUNTIME))

from wepm_mlx.common import write_json
from wepm_mlx.runtime import WePMRuntime
from wepm_mlx.weights import resolve_model_dir

DEFAULT_MODEL = (
    str(BUNDLED_DIR)
    if (BUNDLED_DIR / "wepm_mlx.json").is_file()
    else "tencent/WePocketModel1.0-4B"
)
DEFAULT_PROMPT = "请用一句话介绍你自己。"
DEFAULT_EMBED_DIM = 2048
VERSION = "0.1.0"
MAX_NEW_TOKENS = 512
MAX_BODY_BYTES = 96 * 1024 * 1024


# --------------------------------------------------------------------- inputs
def load_content_file(path: Path) -> list[dict]:
    """Read an ordered ``{"content": [...]}`` file (mirrors ``runtime/infer_mlx.py``)."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    content = payload.get("content") if isinstance(payload, dict) else None
    if not isinstance(content, list) or not content:
        raise ValueError(f"{path} must contain a nonempty content array")
    resolved = []
    for index, item in enumerate(content):
        if not isinstance(item, dict) or item.get("type") not in {"text", "image"}:
            raise ValueError(f"content[{index}] must be a text or image object")
        if item["type"] == "text":
            text = item.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"content[{index}].text must be nonempty")
            resolved.append({"type": "text", "text": text})
            continue
        value = item.get("path")
        if not isinstance(value, str) or not value:
            raise ValueError(f"content[{index}].path must be nonempty")
        image = Path(value).expanduser()
        if not image.is_absolute():
            image = path.parent / image
        image = image.resolve()
        if not image.is_file():
            raise FileNotFoundError(image)
        resolved.append({"type": "image", "path": image})
    return resolved


def build_content(args, *, default_prompt: str | None = None) -> list[dict]:
    """Turn CLI flags into one ordered runtime content list."""
    if args.content_json is not None:
        return load_content_file(args.content_json.resolve())
    content = [
        {"type": "image", "path": image.expanduser().resolve()} for image in args.image
    ]
    prompt = args.prompt if args.prompt is not None else default_prompt
    if prompt:
        content.append({"type": "text", "text": prompt})
    if not content:
        raise ValueError("provide --prompt, --image or --content-json")
    return content


def write_result(path: Path, payload) -> None:
    path = Path(path)
    if path.exists() or path.is_symlink():
        path.unlink()
    write_json(path, payload)


# -------------------------------------------------------------------- runtime
def load_runtime(args):
    import mlx.core as mx

    dtype = mx.bfloat16 if args.dtype == "bfloat16" else mx.float32
    started = time.monotonic()
    model_dir = resolve_model_dir(args.model, revision=args.revision)
    runtime = WePMRuntime(
        model_dir,
        dtype=dtype,
        quantize_bits=args.quantize_bits,
        quantize_group_size=args.quantize_group_size,
    )
    return runtime, Path(model_dir), time.monotonic() - started


def runtime_info(args, model_dir: Path, load_seconds: float) -> dict:
    import mlx.core as mx

    return {
        "backend": "mlx",
        "device": "apple-silicon-gpu",
        "dtype": args.dtype,
        "quantize_bits": args.quantize_bits,
        "model_dir": str(model_dir),
        "load_seconds": round(load_seconds, 3),
        "peak_memory_gib": round(mx.get_peak_memory() / 2**30, 3),
    }


def stream_generate(runtime, content, max_new_tokens: int, state: dict):
    """Yield decoded text deltas, filling ``state`` with the final generation info.

    The incremental path reuses the runtime's decode loop so the server can emit
    tokens as they are produced; if that private surface ever changes we fall back
    to one blocking generation chunked afterwards.
    """
    if all(
        hasattr(runtime, name)
        for name in ("_prepare_inputs", "_forward", "_forward_step")
    ):
        yield from _stream_incremental(runtime, content, max_new_tokens, state)
        return
    result = runtime.generate(content, max_new_tokens)
    state.update(result)
    text = result["text"]
    for index in range(0, len(text), 24):
        yield text[index : index + 24]


def _stream_incremental(runtime, content, max_new_tokens: int, state: dict):
    import mlx.core as mx
    import numpy as np

    ids, embeddings, positions, metadata = runtime._prepare_inputs(
        content, task="generate"
    )
    cache = runtime.language_model.make_cache()
    hidden = runtime._forward(ids, embeddings, positions, cache=cache)
    rope_start = int(positions.max()) + 1
    stop_ids = runtime.eos_token_ids
    generated: list[int] = []
    emitted = ""
    finish = "length"
    for index in range(max_new_tokens):
        logits = runtime.embed_tokens.as_linear(hidden[:, -1:, :]).astype(mx.float32)
        if not bool(mx.all(mx.isfinite(logits))):
            raise ValueError("nonfinite generation logits")
        token_id = int(mx.argmax(logits[:, -1, :], axis=-1).item())
        generated.append(token_id)
        if token_id in stop_ids:
            finish = "eos"
            break
        text = runtime.tokenizer.decode(generated, skip_special_tokens=True)
        if text.startswith(emitted):
            delta = text[len(emitted) :]
            # Hold back partial UTF-8 so multi-token characters stream intact.
            if delta and not delta.endswith("\ufffd"):
                emitted = text
                yield delta
        if index + 1 == max_new_tokens:
            break
        step = rope_start + index
        step_positions = np.full((3, 1, 1), step, dtype=np.int32)
        hidden = runtime._forward_step(
            np.asarray([[token_id]], dtype=np.int64), step_positions, cache
        )
    full = runtime.tokenizer.decode(generated, skip_special_tokens=True)
    if full.startswith(emitted) and len(full) > len(emitted):
        yield full[len(emitted) :]
        emitted = full
    state.update(
        {
            "text": full,
            "token_ids": generated,
            "finish_reason": finish,
            "input": metadata,
            "prompt_ids": ids.tolist(),
        }
    )


# ----------------------------------------------------------------- CLI tasks
def run_generate(args, parser):
    if not 1 <= args.max_new_tokens <= MAX_NEW_TOKENS:
        parser.error(f"max-new-tokens must be in [1, {MAX_NEW_TOKENS}]")
    content = build_content(args, default_prompt=DEFAULT_PROMPT)
    runtime, model_dir, load_seconds = load_runtime(args)
    try:
        result = runtime.generate(content, args.max_new_tokens)
        info = runtime_info(args, model_dir, load_seconds)
    finally:
        runtime.close()

    print(result["text"])
    print(
        f"tokens={len(result['token_ids'])} finish={result['finish_reason']} "
        f"seconds={result['seconds']:.2f} load_seconds={load_seconds:.2f}",
        file=sys.stderr,
    )
    if args.output is not None:
        write_result(args.output, {"generation": result, "runtime": info})
        print(f"wrote {args.output}", file=sys.stderr)
    return 0


def run_embed(args, parser):
    if any(dim < 1 for dim in args.embedding_dims or []):
        parser.error("embedding-dim must be positive")
    content = build_content(args)
    runtime, model_dir, load_seconds = load_runtime(args)
    try:
        result = runtime.embed(content, dims=args.embedding_dims)
        info = runtime_info(args, model_dir, load_seconds)
    finally:
        runtime.close()

    summary = {
        "dims": [int(dim) for dim in result["embeddings"]],
        "input_tokens": result["input"]["input_tokens"],
        "seconds": round(result["seconds"], 3),
        "preview": {
            dim: [round(value, 6) for value in vector[:8]]
            for dim, vector in result["embeddings"].items()
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"load_seconds={load_seconds:.2f}", file=sys.stderr)
    if args.output is not None:
        write_result(args.output, {"embedding": result, "runtime": info})
        print(f"wrote {args.output}", file=sys.stderr)
    return 0


def run_decision(args, parser):
    request = json.loads(args.decision_json.read_text(encoding="utf-8"))
    images = [image.expanduser().resolve() for image in args.image]
    runtime, model_dir, load_seconds = load_runtime(args)
    try:
        result = runtime.decide(request, images)
        info = runtime_info(args, model_dir, load_seconds)
    finally:
        runtime.close()

    print(json.dumps(result["answers"], ensure_ascii=False, indent=2))
    print(
        f"candidates={result['candidate_count']} seconds={result['seconds']:.3f} "
        f"load_seconds={load_seconds:.2f}",
        file=sys.stderr,
    )
    if args.output is not None:
        write_result(args.output, {"decision": result, "runtime": info})
        print(f"wrote {args.output}", file=sys.stderr)
    return 0


class InferenceEngine:
    """Run every MLX call on one dedicated thread.

    MLX keeps its default streams in thread-local storage, so a model loaded on
    one thread cannot be evaluated from an HTTP handler thread. The engine owns
    the runtime, serializes jobs (MLX graphs are not re-entrant) and hands the
    result back to the caller.
    """

    def __init__(self, args):
        self.args = args
        self.runtime = None
        self.model_dir: Path | None = None
        self.load_seconds = 0.0
        self._error: BaseException | None = None
        self._jobs: queue.Queue = queue.Queue()
        self._ready = threading.Event()
        threading.Thread(target=self._serve, name="wepm-inference", daemon=True).start()

    def _serve(self) -> None:
        try:
            self.runtime, self.model_dir, self.load_seconds = load_runtime(self.args)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller
            self._error = exc
            self._ready.set()
            return
        self._ready.set()
        while True:
            func, box, done = self._jobs.get()
            if func is None:
                if self.runtime is not None:
                    self.runtime.close()
                    self.runtime = None
                done.set()
                return
            try:
                box["value"] = func(self.runtime)
            except BaseException as exc:  # noqa: BLE001 - re-raised on the caller
                box["error"] = exc
            finally:
                done.set()

    def wait_ready(self) -> None:
        self._ready.wait()
        if self._error is not None:
            raise self._error

    def run(self, func):
        """Evaluate ``func(runtime)`` on the inference thread and return its result."""
        box: dict = {}
        done = threading.Event()
        self._jobs.put((func, box, done))
        done.wait()
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def close(self) -> None:
        """Free the runtime on the inference thread, then stop it."""
        if self._error is not None or self.runtime is None:
            return
        done = threading.Event()
        self._jobs.put((None, {}, done))
        done.wait(5)


# ------------------------------------------------------------------- server
class ApiError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def timestamp() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def model_modified_at(model_dir: Path) -> str:
    """Ollama-style timestamp of the newest weight shard."""
    paths = list(model_dir.glob("*.safetensors"))
    if not paths:
        return timestamp()
    newest = max(path.stat().st_mtime for path in paths)
    return (
        datetime.fromtimestamp(newest, timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def decode_image(value) -> bytes:
    """Accept raw base64 (Ollama) or a ``data:image/...;base64`` URL."""
    if not isinstance(value, str) or not value:
        raise ApiError("images entries must be base64 strings")
    data = value.split(",", 1)[1] if value.startswith("data:") and "," in value else value
    try:
        blob = base64.b64decode(data, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ApiError("invalid base64 image") from exc
    if not blob:
        raise ApiError("empty image")
    return blob


def resolve_num_predict(options) -> int:
    """Map Ollama's ``options.num_predict`` onto the runtime's 1..512 window."""
    if options is None:
        return MAX_NEW_TOKENS
    if not isinstance(options, dict):
        raise ApiError("options must be an object")
    value = options.get("num_predict")
    if value is None:
        # Ollama's default is -1: decode until the model stops.
        return MAX_NEW_TOKENS
    if isinstance(value, bool) or not isinstance(value, int):
        raise ApiError("options.num_predict must be an integer")
    if value <= 0:
        return MAX_NEW_TOKENS
    return min(value, MAX_NEW_TOKENS)


def parse_embed_input(value) -> list[tuple[str, str]]:
    """Normalize Ollama's ``input`` field into ordered (kind, value) items."""
    if isinstance(value, str):
        return [("text", value)]
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list) or not value:
        raise ApiError("input must be a nonempty string, image, or array")
    items = []
    for item in value:
        if isinstance(item, str):
            items.append(("text", item))
        elif isinstance(item, dict) and isinstance(item.get("image"), str):
            items.append(("image", item["image"]))
        else:
            raise ApiError('input items must be strings or {"image": <base64>} objects')
    return items


def resolve_embed_dim(payload: dict) -> int:
    """Pick the MRL dimension to return (default: the full 2048)."""
    value = payload.get("dimensions")
    if value is None and isinstance(payload.get("options"), dict):
        value = payload["options"].get("dim")
    if value is None:
        return DEFAULT_EMBED_DIM
    if isinstance(value, bool) or not isinstance(value, int):
        raise ApiError("dimensions must be an integer")
    return value


def embed_items(runtime, items: list[tuple[str, str]], dim: int) -> list[list[float]]:
    """Embed parsed input items one by one, preserving their order."""
    allowed = set(runtime.task.embedding_mrl_dims)
    if dim not in allowed:
        raise ApiError(f"dimensions must be one of {sorted(allowed)}")
    vectors = []
    for kind, value in items:
        if kind == "text":
            content = [{"type": "text", "text": value}]
        else:
            content = [{"type": "image", "bytes": decode_image(value)}]
        result = runtime.embed(content, dims=[dim])
        vectors.append(result["embeddings"][str(dim)])
    return vectors


class WePMHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"WePM/{VERSION}"
    sys_version = ""

    # ------------------------------------------------------------- plumbing
    def log_message(self, format, *args):
        if not self.server.quiet:
            sys.stderr.write("%s - %s\n" % (self.address_string(), format % args))

    def read_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise ApiError("invalid Content-Length header")
        if length <= 0:
            raise ApiError("request body must be JSON")
        if length > MAX_BODY_BYTES:
            raise ApiError("request body too large", 413)
        raw = b""
        while len(raw) < length:
            chunk = self.rfile.read(length - len(raw))
            if not chunk:
                break
            raw += chunk
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ApiError(f"invalid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ApiError("request body must be a JSON object")
        return payload

    def send_text(self, status: int, text: str) -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status: int, payload) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def start_stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self.wfile.flush()

    def write_chunk(self, data: bytes) -> None:
        self.wfile.write(b"%X\r\n" % len(data) + data + b"\r\n")
        self.wfile.flush()

    def write_json_chunk(self, payload) -> None:
        """One NDJSON line, as Ollama clients split the stream on newlines."""
        self.write_chunk(
            json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n"
        )

    def end_stream(self) -> None:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    # --------------------------------------------------------------- routing
    def do_GET(self):
        path = urlsplit(self.path).path.rstrip("/") or "/"
        try:
            if path == "/":
                self.send_text(200, "WePM Ollama-compatible server is running\n")
            elif path == "/api/version":
                self.send_json(200, {"version": VERSION})
            elif path == "/api/tags":
                self.send_json(200, self.tags())
            else:
                raise ApiError(f"not found: {path}", 404)
        except ApiError as exc:
            self.send_json(exc.status, {"error": str(exc)})

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        path = urlsplit(self.path).path.rstrip("/")
        try:
            payload = self.read_json()
            if path == "/api/generate":
                self.handle_generate(payload)
            elif path == "/api/embed":
                self.handle_embed(payload)
            else:
                raise ApiError(f"not found: {path}", 404)
        except ApiError as exc:
            self.send_json(exc.status, {"error": str(exc)})
        except ValueError as exc:
            self.send_json(400, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:  # noqa: BLE001 - surface runtime failures
            self.log_message("unhandled error: %s", exc)
            self.send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    def tags(self) -> dict:
        server = self.server
        return {
            "models": [
                {
                    "name": server.model_name,
                    "model": server.model_name,
                    "modified_at": server.modified_at,
                    "size": server.model_size,
                    "digest": "",
                    "details": {
                        "parent_model": "",
                        "format": "safetensors",
                        "family": "qwen3_5",
                        "families": ["qwen3_5"],
                        "parameter_size": "4B",
                        "quantization_level": server.quantization,
                    },
                }
            ]
        }

    # -------------------------------------------------------------- generate
    def handle_generate(self, payload: dict) -> None:
        server = self.server
        model = payload.get("model") or server.model_name
        if not isinstance(model, str) or not model.strip():
            raise ApiError("model must be a nonempty string")

        prompt = payload.get("prompt") or ""
        if not isinstance(prompt, str):
            raise ApiError("prompt must be a string")

        system = payload.get("system")
        if system is not None:
            if not isinstance(system, str):
                raise ApiError("system must be a string")
            if system.strip():
                prompt = f"{system}\n\n{prompt}" if prompt.strip() else system

        images = payload.get("images") or []
        if not isinstance(images, list) or len(images) > 8:
            raise ApiError("images must be a list of at most eight base64 strings")
        blobs = [decode_image(value) for value in images]
        if not prompt.strip() and not blobs:
            raise ApiError("prompt must be nonempty")

        max_new_tokens = resolve_num_predict(payload.get("options"))
        stream = payload.get("stream", True)
        if not isinstance(stream, bool):
            raise ApiError("stream must be a boolean")

        content = [{"type": "image", "bytes": blob} for blob in blobs]
        if prompt.strip():
            content.append({"type": "text", "text": prompt})

        created_at = timestamp()
        state: dict = {}
        pieces: list[str] = []
        first_token_at: float | None = None
        started = time.monotonic()

        def emit(delta: str) -> None:
            nonlocal first_token_at
            if first_token_at is None:
                first_token_at = time.monotonic()
            if stream:
                self.write_json_chunk(
                    {
                        "model": model,
                        "created_at": created_at,
                        "response": delta,
                        "done": False,
                    }
                )
            else:
                pieces.append(delta)

        if stream:
            self.start_stream()
            self.write_json_chunk(
                {
                    "model": model,
                    "created_at": created_at,
                    "response": "",
                    "done": False,
                }
            )

        def job(runtime):
            for delta in stream_generate(runtime, content, max_new_tokens, state):
                emit(delta)
            return state

        try:
            server.engine.run(job)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
            return
        except Exception as exc:  # noqa: BLE001 - report mid-stream failures
            if not stream:
                raise
            message = {"error": f"{type(exc).__name__}: {exc}"}
            try:
                self.write_json_chunk(message)
                self.end_stream()
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            return

        finished = time.monotonic()
        token_ids = state.get("token_ids") or []
        total_ns = int((finished - started) * 1e9)
        eval_ns = int((finished - (first_token_at or started)) * 1e9)
        input_meta = state.get("input") or {}
        response = {
            "model": model,
            "created_at": created_at,
            "response": "".join(pieces),
            "done": True,
            "done_reason": (
                "stop" if state.get("finish_reason") in {"eos", "stop"} else "length"
            ),
            "total_duration": total_ns,
            "load_duration": 0,
            "prompt_eval_count": int(input_meta.get("input_tokens", 0)),
            "prompt_eval_duration": max(total_ns - eval_ns, 0),
            "eval_count": len(token_ids),
            "eval_duration": eval_ns,
        }
        prompt_ids = state.get("prompt_ids")
        if prompt_ids is not None:
            response["context"] = list(prompt_ids) + list(token_ids)

        if stream:
            try:
                self.write_json_chunk(response)
                self.end_stream()
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
        else:
            self.send_json(200, response)

    # ----------------------------------------------------------------- embed
    def handle_embed(self, payload: dict) -> None:
        server = self.server
        model = payload.get("model") or server.model_name
        if not isinstance(model, str) or not model.strip():
            raise ApiError("model must be a nonempty string")

        items = parse_embed_input(payload.get("input"))
        dim = resolve_embed_dim(payload)
        started = time.monotonic()
        vectors = server.engine.run(lambda runtime: embed_items(runtime, items, dim))
        elapsed = time.monotonic() - started

        self.send_json(
            200,
            {
                "model": model,
                "embeddings": vectors,
                "total_duration": int(elapsed * 1e9),
                "load_duration": 0,
                "prompt_eval_count": 0,
            },
        )


class WePMServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address,
        engine: InferenceEngine,
        *,
        model_name: str,
        model_size: int,
        quantization: str,
        modified_at: str,
        quiet: bool = False,
    ):
        super().__init__(address, WePMHandler)
        self.engine = engine
        self.model_name = model_name
        self.model_size = model_size
        self.quantization = quantization
        self.modified_at = modified_at
        self.quiet = quiet


def run_server(args, parser):
    if not 0 < args.port < 65536:
        parser.error("port must be in [1, 65535]")
    engine = InferenceEngine(args)
    try:
        engine.wait_ready()
    except BaseException:
        engine.close()
        raise
    model_size = sum(
        path.stat().st_size for path in engine.model_dir.glob("*.safetensors")
    )
    quantization = "bf16" if args.dtype == "bfloat16" else "f32"
    if args.quantize_bits is not None:
        quantization = f"Q{args.quantize_bits}"

    server = WePMServer(
        (args.host, args.port),
        engine,
        model_name=args.model_name,
        model_size=model_size,
        quantization=quantization,
        modified_at=model_modified_at(engine.model_dir),
        quiet=args.quiet,
    )
    host, port = server.server_address[:2]
    print(
        f"WePM server ready on http://{host}:{port} "
        f"(model={args.model_name}, dtype={args.dtype}, {quantization}, "
        f"load_seconds={engine.load_seconds:.2f})",
        file=sys.stderr,
    )
    print(
        "Ollama-compatible: POST /api/generate, POST /api/embed — "
        "also GET /api/tags, GET /api/version",
        file=sys.stderr,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down", file=sys.stderr)
    finally:
        server.server_close()
        engine.close()
    return 0


# ---------------------------------------------------------------------- CLI
def add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Hugging Face model repo ID or a local WePM export",
    )
    parser.add_argument("--revision", help="Hub branch, tag or commit to download")
    parser.add_argument(
        "--dtype",
        choices=["bfloat16", "float32"],
        default="bfloat16",
        help="weight dtype; float32 is only useful for numerical checks",
    )
    parser.add_argument(
        "--quantize-bits",
        type=int,
        choices=[4, 8],
        help="quantize linear weights to 4 or 8 bits (smaller resident memory)",
    )
    parser.add_argument("--quantize-group-size", type=int, default=64)


def add_content_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--prompt", help="text input; images are placed before it")
    parser.add_argument("--image", type=Path, action="append", default=[])
    parser.add_argument(
        "--content-json",
        type=Path,
        help="ordered content array for text/image interleaving",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    tasks = parser.add_subparsers(
        dest="task",
        required=True,
        metavar="{generate,embed,decision,server}",
    )

    generate = tasks.add_parser("generate", help="generate text from text and images")
    add_model_args(generate)
    add_content_args(generate)
    generate.add_argument("--max-new-tokens", type=int, default=64)
    generate.add_argument("--output", type=Path, help="write the full JSON result here")
    generate.set_defaults(handler=run_generate)

    embed = tasks.add_parser("embed", help="encode text and images as MRL embeddings")
    add_model_args(embed)
    add_content_args(embed)
    embed.add_argument(
        "--embedding-dim",
        type=int,
        action="append",
        dest="embedding_dims",
        metavar="DIM",
        help="MRL dimension 64/128/256/512/1024/2048; repeatable (default: all)",
    )
    embed.add_argument("--output", type=Path, help="write the full JSON result here")
    embed.set_defaults(handler=run_embed)

    decision = tasks.add_parser("decision", help="evaluate a JEV choice/score/noul request")
    add_model_args(decision)
    decision.add_argument(
        "--decision-json",
        type=Path,
        required=True,
        help="SystemOne request with state and questions.q",
    )
    decision.add_argument("--image", type=Path, action="append", default=[])
    decision.add_argument("--output", type=Path, help="write the full JSON result here")
    decision.set_defaults(handler=run_decision)

    server = tasks.add_parser(
        "server", help="serve the Ollama-compatible /api/generate and /api/embed HTTP API"
    )
    add_model_args(server)
    server.add_argument("--host", default="127.0.0.1", help="bind address")
    server.add_argument("--port", type=int, default=11434, help="bind port")
    server.add_argument(
        "--model-name",
        default="wepm:latest",
        help="model name reported by /api/tags and echoed by /api/generate",
    )
    server.add_argument("--quiet", action="store_true", help="disable request logging")
    server.set_defaults(handler=run_server)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if getattr(args, "content_json", None) is not None and (
        args.prompt is not None or args.image
    ):
        parser.error("--content-json cannot be combined with --prompt or --image")
    if getattr(args, "content_json", None) is not None and args.task == "decision":
        parser.error("decision input is defined by --decision-json")

    try:
        return args.handler(args, parser)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
