#!/usr/bin/env python3
"""Checks the interface-only provider layer.

This build presets no models and needs no per-model configuration. The test
writes only a provider connection (baseUrl and apiKey) for OpenAI and
Anthropic, points it at a local SSE server, and runs one request per public
interface: openai-completions, openai-responses and anthropic-messages.
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def do_POST(self):
        length = int(self.headers.get("content-length", "0") or 0)
        self.rfile.read(length)
        if self.path.endswith("/chat/completions"):
            body = (
                'data: {"id":"c1","object":"chat.completion.chunk","model":"stub","choices":[{"index":0,"delta":{"content":"openai-completions-ok"},"finish_reason":null}]}\n\n'
                'data: {"id":"c1","object":"chat.completion.chunk","model":"stub","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}\n\n'
                "data: [DONE]\n\n"
            ).encode()
        elif self.path.endswith("/responses"):
            body = (
                'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_1","model":"stub","status":"in_progress"}}\n\n'
                'event: response.output_item.added\ndata: {"type":"response.output_item.added","output_index":0,"item":{"id":"item_1","type":"message","role":"assistant","status":"in_progress","content":[]}}\n\n'
                'event: response.content_part.added\ndata: {"type":"response.content_part.added","item_id":"item_1","output_index":0,"content_index":0,"part":{"type":"output_text","text":""}}\n\n'
                'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","item_id":"item_1","output_index":0,"content_index":0,"delta":"openai-responses-ok"}\n\n'
                'event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp_1","model":"stub","status":"completed","usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}}\n\n'
            ).encode()
        else:
            body = (
                'event: message_start\ndata: {"type":"message_start","message":{"id":"m1","model":"stub","usage":{"input_tokens":1}}}\n\n'
                'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
                'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"anthropic-messages-ok"}}\n\n'
                'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
                'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}\n\n'
                'event: message_stop\ndata: {"type":"message_stop"}\n\n'
            ).encode()
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()


def main():
    binary = Path(os.environ.get("PIG_BIN", str(ROOT / "pig-win7-test.exe"))).resolve()
    if not binary.exists():
        print(f"binary not found: {binary}")
        return 2

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    work = Path(tempfile.mkdtemp(prefix="pig-provider-config-"))
    agent = work / "agent"
    home = work / "home"
    agent.mkdir()
    home.mkdir()
    # No models entries: only the provider connection.
    (agent / "models.json").write_text(json.dumps({
        "providers": {
            "openai": {"baseUrl": f"http://127.0.0.1:{port}/v1", "apiKey": "k"},
            "anthropic": {"baseUrl": f"http://127.0.0.1:{port}", "apiKey": "k"},
        }
    }), encoding="utf-8")

    env = {k: v for k, v in os.environ.items() if not k.startswith(("PIG_", "PI_"))}
    env.update({
        "PIG_QUIET_STARTUP": "1",
        "PIG_OFFLINE": "1",
        "PIG_CODING_AGENT_DIR": str(agent),
        "PI_CODING_AGENT_DIR": str(agent),
        "PIG_HOME": str(home),
        "PI_HOME": str(home),
        "HOME": str(home),
    })

    failures = 0
    cases = [
        ("openai-default", "openai/stub", b"openai-completions-ok"),
        ("openai-completions", "openai-completions/stub", b"openai-completions-ok"),
        ("openai-responses", "openai-responses/stub", b"openai-responses-ok"),
        ("anthropic-messages", "anthropic-messages/stub", b"anthropic-messages-ok"),
        ("anthropic-default", "anthropic/stub", b"anthropic-messages-ok"),
    ]
    for name, model, needle in cases:
        result = subprocess.run(
            [str(binary), "--no-stdin", "--no-extensions", "--model", model, "--print", "hi"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60,
        )
        output = result.stdout + result.stderr
        if result.returncode != 0 or needle not in output or b"panic:" in output:
            failures += 1
            print(f"FAIL {name}: exit={result.returncode} output={output[:300]!r}")
        else:
            print(f"PASS {name}")

    server.shutdown()
    print("provider-config failures", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
