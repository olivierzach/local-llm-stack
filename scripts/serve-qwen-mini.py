#!/usr/bin/env python3
"""Loopback-only OpenAI Qwen3 worker using the experiment's authenticated BF16 loader.

Run with the pinned disagg-lab/runs/mini-env Python; stop the old worker first.
Native mlx_lm.stream_generate owns generation, fresh KV and detokenization. The
0.26.3 HTTP handler is deliberately not reused: it emits null tool IDs, omits
streaming tool indexes, enables wildcard CORS and keeps cross-request KV state.
"""
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse
import copy
import ipaddress
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import uuid

MODEL = "local-qwen3-4b-mini"
CONTEXT = 32768
OUTPUT = 2048
PREFILL = 256
FLOOR = 5 * 1024**3
MAX_BODY = 4 * 1024**2
START = time.monotonic()
STATE_LOCK = threading.Lock()
STATE = {"pid": os.getpid(), "model": MODEL, "status": "loading", "model_loads": 0,
         "requests_completed": 0, "context_length": CONTEXT, "max_output_tokens": OUTPUT,
         "prefill_step_size": PREFILL}


def update(**values):
    with STATE_LOCK:
        STATE.update(values)


def sample_host():
    lines = subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level", "vm.swapusage"],
        text=True, timeout=5).splitlines()
    free = min(shutil.disk_usage(Path.home()).free, shutil.disk_usage("/tmp").free)
    pressure = int(lines[0])
    update(memory_pressure=pressure, system_swap=lines[1], disk_free_bytes=free, disk_floor_bytes=FLOOR)
    if pressure >= 4 or free < FLOOR:
        raise RuntimeError(f"critical memory pressure or disk below {FLOOR // 1024**3} GiB")


def watchdog():
    while True:
        try:
            sample_host()
        except Exception as exc:
            print(f"Qwen worker safety stop: {exc}", file=sys.stderr, flush=True)
            os._exit(70)
        time.sleep(2)


def prepare_messages(body):
    """One normalization path for both generation and exact token accounting."""
    if body.get("model", MODEL) != MODEL:
        raise ValueError("unknown model")
    for key in ("chat_template", "chat_template_kwargs", "functions", "function_call",
                "response_format", "reasoning", "thinking", "think", "reasoning_effort"):
        if body.get(key) not in (None, {}, "none"):
            raise ValueError(f"{key} is unsupported by this pinned instruct model")
    if body.get("add_generation_prompt", True) is not True or body.get("continue_final_message", False):
        raise ValueError("requests must append an assistant generation prompt")
    if body.get("add_special_tokens", False):
        raise ValueError("extra special tokens are unsupported")
    messages = copy.deepcopy(body.get("messages"))
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    pending = set()
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("messages must contain objects")
        role = message.get("role")
        if role == "developer":
            message["role"] = role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError("unsupported message role")
        content = message.get("content")
        if isinstance(content, list):
            if any(not isinstance(p, dict) or p.get("type") != "text" or
                   not isinstance(p.get("text"), str) for p in content):
                raise ValueError("this model accepts text content only")
            content = "".join(p["text"] for p in content)
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise ValueError("message content must be text")
        message["content"] = content
        calls = message.get("tool_calls") or []
        if not isinstance(calls, list) or (calls and role != "assistant"):
            raise ValueError("tool_calls must be an assistant array")
        for call in calls:
            if not isinstance(call, dict) or call.get("type") != "function":
                raise ValueError("only function tools are supported")
            ident, function = call.get("id"), call.get("function")
            if not isinstance(ident, str) or not ident or ident in pending:
                raise ValueError("tool calls require unique nonempty IDs")
            if not isinstance(function, dict) or not isinstance(function.get("name"), str):
                raise ValueError("invalid tool function")
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, dict):
                raise ValueError("tool arguments must be a JSON object")
            function["arguments"] = arguments
            pending.add(ident)
        if role == "tool":
            ident = message.get("tool_call_id")
            if ident not in pending:
                raise ValueError("tool result must reference a preceding tool call ID")
            pending.remove(ident)
    tools = body.get("tools") or []
    if not isinstance(tools, list):
        raise ValueError("tools must be an array")
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise ValueError("only function tools are supported")
        function = tool.get("function")
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            raise ValueError("invalid function definition")
    choice = body.get("tool_choice", "auto")
    if choice not in ("auto", "none"):
        raise ValueError("only auto/none tool_choice is supported")
    return messages, tools if choice == "auto" else []


class ToolStream:
    """Parse Qwen delimiters across arbitrary detokenizer chunk boundaries.

    Tool JSON is held until complete and validated, then emitted as one indexed
    OpenAI argument delta (valid SSE, no fabricated partial JSON or repeated IDs).
    """
    START = "<tool_call>"
    END = "</tool_call>"

    def __init__(self, tools):
        self.names = {tool["function"]["name"] for tool in tools}
        self.buffer = ""
        self.inside = False
        self.calls = []

    def feed(self, text, final=False):
        self.buffer += text
        events = []
        while self.buffer:
            marker = self.END if self.inside else self.START
            position = self.buffer.find(marker)
            if position < 0:
                if self.inside:
                    if final:
                        raise ValueError("model produced an incomplete tool call")
                    break
                keep = 0 if final else next((n for n in range(len(marker)-1, 0, -1)
                                             if self.buffer.endswith(marker[:n])), 0)
                emit = self.buffer[:-keep] if keep else self.buffer
                self.buffer = self.buffer[-keep:] if keep else ""
                if emit:
                    events.append({"content": emit})
                break
            text, self.buffer = self.buffer[:position], self.buffer[position+len(marker):]
            if self.inside:
                value = json.loads(text)
                if not isinstance(value, dict) or value.get("name") not in self.names:
                    raise ValueError("model produced an unknown tool")
                arguments = value.get("arguments")
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if not isinstance(arguments, dict):
                    raise ValueError("model produced invalid tool arguments")
                call = {"id": "call_" + uuid.uuid4().hex, "type": "function",
                        "function": {"name": value["name"], "arguments": json.dumps(arguments, ensure_ascii=False)}}
                events.append({"tool_calls": [{"index": len(self.calls), **call}]})
                self.calls.append(call)
            elif text:
                events.append({"content": text})
            self.inside = not self.inside
        if final and self.inside:
            raise ValueError("model produced an incomplete tool call")
        return events


class Engine:
    def load(self, source, loader_dir):
        # Reuse the pinned authenticated loader/tokenizer unchanged; the experiment
        # remains runnable and no weights are copied to this repository or disk.
        sys.path.insert(0, str(loader_dir))
        from mini import check_runtime
        from remote_tokenizer import load_tokenizer
        from remote_weights import load_remote_model
        import mlx.core as mx
        check_runtime()
        if not mx.metal.is_available():
            raise RuntimeError("Metal is required")
        mx.set_default_device(mx.gpu)
        mx.set_cache_limit(0)
        sample_host()
        self.tokenizer = load_tokenizer(source)
        start = time.monotonic()
        self.model = load_remote_model(source)
        mx.synchronize()
        update(status="ready", model_loads=1, weight_load_s=time.monotonic()-start,
               mlx_active_bytes=mx.get_active_memory())
        print("Qwen resident; loopback backend ready", flush=True)

    def tokenize(self, body):
        messages, tools = prepare_messages(body)
        ids = self.tokenizer.apply_chat_template(messages, tools=tools or None,
                                                  tokenize=True, add_generation_prompt=True)
        return ids, tools

    def answer(self, handler, body):
        import mlx.core as mx
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        started = time.monotonic()
        ids, tools = self.tokenize(body)
        limit = body.get("max_completion_tokens", body.get("max_tokens", OUTPUT))
        if type(limit) is not int or not 1 <= limit <= OUTPUT:
            raise ValueError(f"output limit must be 1..{OUTPUT}")
        if len(ids) + limit > CONTEXT:
            raise ValueError(f"prompt ({len(ids)}) + output ({limit}) exceeds {CONTEXT}")
        stream = body.get("stream", False)
        if type(stream) is not bool or body.get("n", 1) != 1:
            raise ValueError("stream must be boolean and n must be 1")
        options = body.get("stream_options") or {}
        if not isinstance(options, dict):
            raise ValueError("stream_options must be an object")
        for key in ("logprobs", "logit_bias", "presence_penalty", "frequency_penalty", "seed"):
            if body.get(key) not in (None, False, 0, {}):
                raise ValueError(f"unsupported generation parameter: {key}")
        temperature, top_p = body.get("temperature", 0.6), body.get("top_p", 0.95)
        if (not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature < 0
                or not isinstance(top_p, (int, float)) or not math.isfinite(top_p) or not 0 <= top_p <= 1):
            raise ValueError("invalid temperature/top_p")
        stop = body.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]
        if not isinstance(stop, list) or len(stop) > 4 or any(not isinstance(s, str) or not s for s in stop):
            raise ValueError("stop must contain at most four nonempty strings")
        parser = ToolStream(tools)
        ident, created = "chatcmpl-" + uuid.uuid4().hex, int(time.time())
        base = {"id": ident, "created": created, "model": MODEL,
                "object": "chat.completion.chunk" if stream else "chat.completion"}
        content = []
        first = None
        count = 0
        finish = "length"
        pending = ""
        stopped = False

        def emit(delta):
            if "content" in delta:
                content.append(delta["content"])
            if stream:
                handler.sse({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})

        sample_host()
        update(status="generating")
        generator = stream_generate(self.model, self.tokenizer, ids, max_tokens=limit,
                                    prefill_step_size=PREFILL,
                                    sampler=make_sampler(temperature, top_p=top_p))
        try:
            if stream:
                handler.begin_stream()
                emit({"role": "assistant"})
            for result in generator:
                if first is None:
                    first = time.monotonic()-started
                count = result.generation_tokens
                pending += result.text
                positions = [pending.find(s) for s in stop if s in pending]
                if positions:
                    text = pending[:min(positions)]
                    pending = ""
                    stopped = True
                else:
                    keep = max((n for s in stop for n in range(1, len(s)) if pending.endswith(s[:n])), default=0)
                    text = pending[:-keep] if keep else pending
                    pending = pending[-keep:] if keep else ""
                for delta in parser.feed(text):
                    emit(delta)
                if stopped:
                    finish = "stop"
                    break
                if result.finish_reason:
                    finish = result.finish_reason
            for delta in parser.feed(pending, final=True):
                emit(delta)
            if parser.calls:
                finish = "tool_calls"
            usage = {"prompt_tokens": len(ids), "completion_tokens": count, "total_tokens": len(ids)+count}
            if stream:
                handler.sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
                if options.get("include_usage"):
                    handler.sse({**base, "choices": [], "usage": usage})
                handler.wfile.write(b"data: [DONE]\n\n")
                handler.wfile.flush()
            else:
                message = {"role": "assistant", "content": "".join(content) or None}
                if parser.calls:
                    message["tool_calls"] = parser.calls
                handler.send_json(200, {**base, "choices": [{"index": 0, "message": message,
                                                           "finish_reason": finish}], "usage": usage})
            with STATE_LOCK:
                STATE["requests_completed"] += 1
                STATE["last_request"] = {**usage, "first_token_s": first,
                                         "elapsed_s": time.monotonic()-started, "finish_reason": finish}
        finally:
            generator.close()
            mx.synchronize()
            mx.clear_cache()
            update(status="ready", mlx_active_bytes=mx.get_active_memory(),
                   mlx_peak_bytes=mx.get_peak_memory())


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(120)
        self.streaming = False

    def log_message(self, *args):
        pass  # No prompt, tool, Authorization or request-path logging.

    def allowed(self):
        if (len(self.headers.get_all("Host", [])) != 1 or
                self.headers.get("Host", "").lower() not in self.server.allowed_hosts or
                self.headers.get("Origin") is not None or
                any(key.lower().startswith("sec-fetch-") for key in self.headers)):
            self.send_json(403, {"error": {"message": "browser or unapproved host denied"}})
            return False
        return True

    def send_json(self, status, value):
        data = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def begin_stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.streaming = True

    def sse(self, value):
        self.wfile.write(("data: " + json.dumps(value, ensure_ascii=False) + "\n\n").encode())
        self.wfile.flush()

    def do_OPTIONS(self):
        self.send_json(403, {"error": {"message": "browser access denied"}})

    def do_GET(self):
        if not self.allowed():
            return
        with STATE_LOCK:
            state = dict(STATE)
        if self.path == "/status":
            self.send_json(200, {**state, "uptime_s": time.monotonic()-START})
        elif self.path == "/health":
            ready = state["status"] in ("ready", "generating")
            self.send_json(200 if ready else 503, {"status": "ok" if ready else state["status"]})
        elif self.path == "/v1/models":
            self.send_json(200, {"object": "list", "data": [{"id": MODEL, "object": "model",
                           "created": 0, "owned_by": "local", "max_model_len": CONTEXT,
                           "context_length": CONTEXT, "max_output_tokens": OUTPUT}]})
        else:
            self.send_json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if not self.allowed():
            return
        if self.path not in ("/v1/chat/completions", "/tokenize", "/v1/tokenize"):
            self.send_json(404, {"error": {"message": "not found"}})
            return
        if (self.headers.get("Transfer-Encoding") or
                len(self.headers.get_all("Content-Length", [])) != 1 or
                self.headers.get("Content-Type", "").split(";", 1)[0].lower() != "application/json"):
            self.send_json(400, {"error": {"message": "expected length-delimited application/json"}})
            return
        if not self.server.admission.acquire(blocking=False):
            self.send_json(503, {"error": {"message": "single resident worker busy"}})
            return
        try:
            with STATE_LOCK:
                ready = STATE["status"] == "ready"
            if not ready:
                self.send_json(503, {"error": {"message": "model loading"}})
                return
            length = int(self.headers["Content-Length"])
            if not 0 < length <= MAX_BODY:
                raise ValueError("request body must be 1..4194304 bytes")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("request must be a JSON object")
            if self.path in ("/tokenize", "/v1/tokenize"):
                ids, _ = self.server.pool.submit(self.server.engine.tokenize, body).result()
                self.send_json(200, {"count": len(ids), "tokens": ids, "max_model_len": CONTEXT})
            else:
                self.server.pool.submit(self.server.engine.answer, self, body).result()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except Exception as exc:
            # Never include exception text from native generation (may contain prompts).
            message = str(exc) if isinstance(exc, ValueError) else "worker request failed"
            error = {"error": {"message": message, "type": "invalid_request_error" if isinstance(exc, ValueError) else "server_error"}}
            if self.streaming:
                self.sse(error)
            else:
                self.send_json(400 if isinstance(exc, ValueError) else 500, error)
        finally:
            self.server.admission.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-source", required=True)
    parser.add_argument("--loader-dir", type=Path,
                        default=Path(__file__).resolve().parents[2] / "disagg-lab/experiments/mini")
    parser.add_argument("--allowed-host", action="append", default=[],
                        help="additional private literal IPv4:port Host from the guard relay")
    args = parser.parse_args()
    hosts = {"127.0.0.1:8765", "localhost:8765"}
    for host in args.allowed_host:
        address, port = host.rsplit(":", 1)
        ip = ipaddress.ip_address(address)
        if ip.version != 4 or not ip.is_private or ip.is_unspecified or not 1 <= int(port) <= 65535:
            parser.error("allowed-host must be a private literal IPv4:port")
        hosts.add(host.lower())
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    sample_host()
    # Bind BEFORE loading: an existing mini worker makes startup fail without a
    # second weight load. No configurable listen address or public binding exists.
    with ThreadingHTTPServer(("127.0.0.1", 8765), Handler) as server, ThreadPoolExecutor(max_workers=1) as pool:
        server.allowed_hosts = hosts
        server.admission = threading.Lock()
        server.engine = Engine()
        server.pool = pool
        threading.Thread(target=watchdog, daemon=True).start()
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            pool.submit(server.engine.load, args.model_source, args.loader_dir.resolve(strict=True)).result()
            threading.Event().wait()
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()
