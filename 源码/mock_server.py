from __future__ import annotations

import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

DEFAULT_PORT = 8791


MODES = {"ok", "500", "401", "html", "malformed", "hang", "slow", "empty",
         "flaky", "jitter"}


_FLAKY_LOCK = threading.Lock()
_FLAKY_COUNT: dict[str, int] = {}
FLAKY_FAIL_TIMES = 2


_JITTER_LOCK = threading.Lock()
_JITTER_COUNT = 0


# 按请求键记录故障次数，用于模拟重试后恢复。
def _flaky_should_fail(key: str) -> bool:


    with _FLAKY_LOCK:
        n = _FLAKY_COUNT.get(key, 0)
        if n >= FLAKY_FAIL_TIMES:
            _FLAKY_COUNT[key] = 0
            return False
        _FLAKY_COUNT[key] = n + 1
        return True


def _jitter_delay() -> float:


    global _JITTER_COUNT
    delays = [1.2, 0.1, 0.8, 0.2, 0.6]
    with _JITTER_LOCK:
        d = delays[_JITTER_COUNT % len(delays)]
        _JITTER_COUNT += 1
    return d


# 提供 OpenAI 兼容的本地模拟接口。
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        print(f"[mock] {self.address_string()} {fmt % args}")


    # 从请求头或 URL 读取模拟故障模式。
    def _mode(self) -> str:


        h = self.headers.get("X-Mock-Mode")
        if h and h.strip() in MODES:
            return h.strip()


        for seg in urlparse(self.path).path.split("/"):
            if seg in MODES:
                return seg

        q = parse_qs(urlparse(self.path).query)
        if q.get("mode"):
            return q["mode"][0]
        return "ok"

    def _json(self, obj, code=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _text(self, body: str, code=200, ctype="text/html; charset=utf-8"):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, code: int, message: str, etype: str = "invalid_request_error"):
        self._json({"error": {"message": message, "type": etype, "code": code}}, code)


    def do_GET(self):
        mode = self._mode()
        if mode == "html":

            self._text("<!DOCTYPE html><html><body><h1>HPC API Gateway</h1>"
                       "<p>请访问 /v1 使用 OpenAI 兼容接口。</p></body></html>")
            return

        self._json({"object": "list", "data": [{"id": "mock", "object": "model"}]})

    def do_POST(self):
        mode = self._mode()

        n = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            body = json.loads(raw or b"{}")
        except Exception:
            self._error(400, "bad json")
            return


        if mode == "401":
            self._error(401, "Incorrect API key provided", "invalid_api_key")
            return
        if mode == "500":
            self._error(500, "internal server error", "server_error")
            return
        if mode == "flaky":
            key = f"{self.client_address[0]}:flaky"
            if _flaky_should_fail(key):
                self._error(500, "temporary failure (flaky mode)", "server_error")
                return
        if mode == "html":


            self._text("<!DOCTYPE html><html><head><title>Gateway</title></head>"
                       "<body><h1>HPC API Gateway</h1>"
                       "<p>Not found: use /v1/chat/completions</p></body></html>")
            return
        if mode == "hang":
            time.sleep(float(os.environ.get("MOCK_HANG_S", "120")))
            self._error(504, "gateway timeout", "server_error")
            return
        if mode == "malformed":

            self._json({"hello": "world"})
            return


        msgs = body.get("messages", [])
        text = msgs[-1].get("content", "") if msgs else ""
        model = body.get("model", "mock")

        if mode == "jitter":

            time.sleep(_jitter_delay())


        target = text.rsplit("现在翻译：", 1)[-1].strip() or text.strip()

        if mode == "empty":
            echo = ""
        else:
            echo = f"【模拟译文】{target}"

        if not body.get("stream"):
            self._json({
                "id": "chatcmpl-mock", "object": "chat.completion",
                "created": int(time.time()), "model": model,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": echo}}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                          "total_tokens": 0},
            })
            return


        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()


        self.close_connection = True

        delay = 0.15 if mode == "slow" else 0.0
        try:
            for ch in echo:
                chunk = {"id": "chatcmpl-mock", "object": "chat.completion.chunk",
                         "created": int(time.time()), "model": model,
                         "choices": [{"index": 0, "delta": {"content": ch}}]}
                self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                                 .encode("utf-8"))
                self.wfile.flush()
                if delay:
                    time.sleep(delay)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


def main() -> None:
    ap = argparse.ArgumentParser(description="本地假网关（OpenAI 兼容）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT,
                    help=f"监听端口，默认 {DEFAULT_PORT}")
    args = ap.parse_args()


    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(f"本地假网关已启动：http://{args.host}:{args.port}/v1   （Ctrl+C 停止）")
    print(f"故障演练：在该 URL 后加 ?mode=500 / 401 / html / hang / slow / empty / flaky / malformed")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n停止。")


if __name__ == "__main__":
    main()
