"""课堂同传 · 浏览器字幕界面（阶段三并入源码的整合版）。

运行：
    python -X utf8 stage3_web.py --demo                      # 假数据，先看界面（不加载模型）
    python -X utf8 stage3_web.py --wav ../项目资料/demo/lecture.wav --mock
    python -X utf8 stage3_web.py                             # 麦克风 + 真实翻译
    浏览器打开 http://127.0.0.1:8765 ，点「开始」。

真实翻译需要环境变量 LLM_BASE_URL（含 /v1）、LLM_API_KEY、LLM_MODEL；
--mock 接同目录的 mock_server.py（先在另一个终端 python -X utf8 mock_server.py）。

事件顺序（网页按这个顺序渲染）：
    status(loading) → status(running) → final_en → zh_delta... → final_zh
每个事件都带 en 字段，前端按文本把译文贴回自己的行，并发乱序也不会错位。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import queue
import sys
import threading
import time
import wave
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import numpy as np

# ★ 这两个 import 必须放在模块最外层：路由函数的注解要靠模块全局求值，
#   写进 build_app() 里会让 FastAPI 把 ws 当成查询参数，WebSocket 一律 403。
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

import stage1_asr
from asr_models import add_model_arguments
from project_paths import DATA_DIR
from stage2_translate import make_client, translate_with_fallback

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MOCK_BASE_URL = "http://127.0.0.1:8791/v1"
DEFAULT_BASE_URL = "https://your-gateway.example.edu/v1"
# mock_server.py 用最后一个「现在翻译：」切开请求；真实网关不受影响。
MOCK_MARK = "现在翻译："
UNAVAILABLE = "[API 不可用，本句未翻译]"
NOISE_MARK = "（识别不清，未翻译）"
OVERLOAD_MARK = "[翻译积压，本句跳过]"
# 只回放定稿事件；partial / zh_delta 是过程态，回放会让新页面出现半截字幕。
REPLAY_EVENTS = ("status", "final_en", "final_zh")


# ==========================================================================
# 广播器：从任意线程把事件送回事件循环
# ==========================================================================

class Broadcaster:
    """管理所有 WebSocket 连接。

    会被多个线程同时调用（识别线程、翻译线程、asyncio 主线程），
    所以内部状态全部加锁。发送协程通过 run_coroutine_threadsafe 的
    等价物 loop.call_soon_threadsafe 回到事件循环线程执行。
    """

    def __init__(self, history_limit: int = 400, queue_limit: int = 64) -> None:
        self._clients: set = set()
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._history: deque = deque(maxlen=history_limit)
        self.queue_limit = queue_limit

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def add(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._clients.add(q)

    def remove(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._clients.discard(q)

    @property
    def client_count(self) -> int:
        with self._lock:
            return len(self._clients)

    def history(self) -> list:
        with self._lock:
            return list(self._history)

    def _remember(self, payload: dict) -> None:
        if payload.get("event") not in REPLAY_EVENTS:
            return
        with self._lock:
            self._history.append(payload)

    def broadcast(self, event: str, data: dict) -> None:
        payload = {"event": event, **data, "ts": time.time()}
        self._remember(payload)
        self._dispatch(payload)

    def _dispatch(self, payload: dict) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        with self._lock:
            queues = list(self._clients)
        if not queues:
            return

        def _put() -> None:
            for q in queues:
                try:
                    q.put_nowait(payload)
                except asyncio.QueueFull:
                    # 慢客户端：丢最旧的一条，字幕"过了就废"，卡住比丢旧更糟。
                    try:
                        q.get_nowait()
                        q.put_nowait(payload)
                    except Exception:
                        pass

        try:
            loop.call_soon_threadsafe(_put)
        except RuntimeError:
            pass


BROADCASTER = Broadcaster()


# ==========================================================================
# 逐句落盘：课上一句话没了，事后没法复盘
# ==========================================================================

class TranscriptLog:
    """每句定稿立刻追加到 JSONL，崩了以后已写的部分仍然可读。"""

    def __init__(self, dirpath) -> None:
        self.dir = Path(dirpath)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"{datetime.now():%Y%m%d_%H%M%S}.jsonl"
        self._lock = threading.Lock()
        self._count = 0

    def add(self, en: str, zh: str) -> None:
        rec = {"ts": time.time(), "en": en, "zh": zh}
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with self._lock:
            self._count += 1
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line)

    @property
    def count(self) -> int:
        with self._lock:
            return self._count


# ==========================================================================
# 翻译派发器：每句一个线程，识别绝不等翻译
# ==========================================================================

class TranslationDispatcher:
    """一句一线程做翻译；译文逐字通过 on_delta 回传。

    并发上限 max_inflight：网关极慢时宁可跳过翻译只保英文，
    也不能让线程无限增长。drain() 在停止时等最后几句落定。
    """

    def __init__(self, translate, on_result, log: TranscriptLog | None = None,
                 max_inflight: int = 6) -> None:
        self.translate = translate          # (en, on_delta) -> zh
        self.on_result = on_result          # on_result(en, zh)，在翻译线程里调用
        self.log = log
        self.max_inflight = max_inflight
        self._lock = threading.Lock()
        self._inflight = 0
        self.dropped = 0

    @property
    def inflight(self) -> int:
        with self._lock:
            return self._inflight

    def submit(self, en: str) -> None:
        with self._lock:
            overloaded = self._inflight >= self.max_inflight
            if overloaded:
                self.dropped += 1
            else:
                self._inflight += 1

        if overloaded:
            print(f"    ⚠️ 翻译积压超过 {self.max_inflight} 句，本句跳过翻译"
                  f"（英文照常显示）", file=sys.stderr, flush=True)
            self.on_result(en, OVERLOAD_MARK)
            if self.log:
                self.log.add(en, OVERLOAD_MARK)
            return

        threading.Thread(target=self._run, args=(en,), daemon=True,
                         name="translate").start()

    def _run(self, en: str) -> None:
        try:
            zh = self.translate(
                en, lambda d: BROADCASTER.broadcast("zh_delta", {"en": en, "delta": d}))
        except Exception as e:
            print(f"    ✗ 翻译线程异常：{type(e).__name__}: {e}",
                  file=sys.stderr, flush=True)
            zh = UNAVAILABLE
        finally:
            with self._lock:
                self._inflight -= 1
        self.on_result(en, zh)

    def drain(self, timeout: float = 45.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.inflight == 0:
                return
            time.sleep(0.05)
        print(f"    ⚠️ 等待翻译线程超时，仍有 {self.inflight} 句在飞",
              file=sys.stderr, flush=True)


# ==========================================================================
# 演示生产者：不加载模型也能把界面跑通
# ==========================================================================

DEMO_LINES = [
    ("Today we will talk about the attention mechanism.", "今天我们来讲注意力机制。"),
    ("It allows the model to weigh different parts of the input.",
     "它让模型可以给输入的不同部分分配不同的权重。"),
    ("A transformer stacks many such layers.", "Transformer 就是把很多这样的层叠起来。"),
    ("Watch out for overfitting when the dataset is small.", "数据集小的时候要小心过拟合。"),
    ("We will see how gradient descent optimizes the loss.", "接下来我们会看到梯度下降是怎么优化损失的。"),
]


class DemoRunner:
    """和真实流水线同一套 start/stop 交互，只是数据源换成假数据。"""

    def __init__(self, interval: float = 2.0) -> None:
        self.interval = interval
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def capture(self):
        return None

    def start(self) -> None:
        with self._lock:
            if self.running:
                print("[demo] 已经在跑了，忽略这次 start")
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, daemon=True,
                                            name="demo-producer")
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            thread, self._thread = self._thread, None
        # 等线程真的退出，否则旧线程的 partial/zh_delta 会混进下一轮。
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        BROADCASTER.broadcast("status", {"state": "stopped", "detail": "已停止"})

    def _run(self) -> None:
        try:
            demo_producer(self._stop, self.interval)
        except Exception as e:
            print(f"[demo] 崩了：{type(e).__name__}: {e}")
            BROADCASTER.broadcast("status", {"state": "error",
                                             "detail": f"{type(e).__name__}: {e}"})


def demo_producer(stop: threading.Event, interval: float = 2.0) -> None:
    BROADCASTER.broadcast("status", {"state": "ready", "detail": "就绪（演示数据）"})
    time.sleep(0.4)
    BROADCASTER.broadcast("status", {"state": "running", "detail": "识别中",
                                     "model": "demo"})

    for en, zh in DEMO_LINES:
        if stop.is_set():
            return

        for cut in (18, 34, len(en)):
            if stop.is_set():
                return
            BROADCASTER.broadcast("partial", {"en": en[:cut]})
            time.sleep(0.2)

        # 先定稿英文 —— 翻译还没开始，非对称失败就发生在这里。
        BROADCASTER.broadcast("final_en", {"en": en})
        time.sleep(0.2)

        for k in range(1, len(zh) + 1, 3):
            if stop.is_set():
                return
            BROADCASTER.broadcast("zh_delta", {"en": en, "delta": zh[k - 1:k + 2]})
            time.sleep(0.05)

        BROADCASTER.broadcast("final_zh", {"en": en, "zh": zh})
        time.sleep(max(0.2, interval - 1.6))

    BROADCASTER.broadcast("status", {"state": "finished", "detail": "演示结束"})


# ==========================================================================
# 真实流水线：麦克风 / WAV → 断句 → Whisper → 翻译 → 广播
# ==========================================================================

_MODEL_CACHE: dict = {}
_MODEL_LOCK = threading.Lock()


def _load_model_cached(model_name: str, device: str, compute):
    key = (model_name, device, compute or "")
    with _MODEL_LOCK:
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = stage1_asr.load_model(
                model_name=model_name, device=device, compute=compute)
        return _MODEL_CACHE[key]


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sr != stage1_asr.SR or ch != 1 or sw != 2:
        raise SystemExit(
            f"❌ {path} 是 {sr} Hz / {ch} 声道 / {sw * 8} bit，"
            f"需要 {stage1_asr.SR} Hz / 1 声道 / 16 bit。")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


class LiveRunner:
    """真实流水线。start()/stop() 都不阻塞调用线程（stop 只是发信号）。"""

    def __init__(self, *, wav: str | None, mock: bool, base_url: str | None,
                 model_name: str, asr_device: str, compute_type: str | None,
                 device: int | None, speed: float, lead_silence: float,
                 log_dir: Path | None) -> None:
        self.wav = Path(wav) if wav else None
        self.mock = mock
        self.base_url = base_url
        self.model_name = model_name
        self.asr_device = asr_device
        self.compute_type = compute_type
        self.device = device
        self.speed = max(float(speed), 0.01)
        self.lead_silence = lead_silence
        self.log_dir = log_dir

        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._stats = self._blank_stats()
        self._client = None
        self._log: TranscriptLog | None = None
        self._disp: TranslationDispatcher | None = None

    @staticmethod
    def _blank_stats() -> dict:
        return {"input": "mic", "chunks": 0, "seconds": 0.0, "peak": 0.0,
                "vad_peak": -100.0, "vad_threshold": 0.0, "segments": 0,
                "gain": 1.0}

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        with self._lock:
            if self.running:
                print("[live] 已经在跑了，忽略这次 start")
                return
            self._stop.clear()
            self._stats = self._blank_stats()
            self._stats["input"] = "file" if self.wav else "mic"
            self._thread = threading.Thread(target=self._run, daemon=True,
                                            name="pipeline")
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def capture(self) -> dict | None:
        if not self.running:
            return None
        with self._lock:
            s = dict(self._stats)
        s["seconds"] = round(s["seconds"], 1)
        s["peak"] = round(s["peak"], 4)
        s["peak_dbfs"] = round(stage1_asr.db(max(s["peak"], 1e-9)), 1)
        s["vad_peak"] = round(s["vad_peak"], 1)
        s["vad_threshold"] = round(s["vad_threshold"], 1)
        return s

    # ---------- 线程内部 ----------

    def _run(self) -> None:
        try:
            BROADCASTER.broadcast("status", {"state": "loading",
                                             "detail": "模型加载中"})
            model = _load_model_cached(self.model_name, self.asr_device,
                                       self.compute_type)
            self._client = self._make_client()
            self._log = TranscriptLog(self.log_dir) if self.log_dir else None
            if self._log:
                print(f"[live] 逐句落盘：{self._log.path}")
            self._disp = TranslationDispatcher(
                self._translate, self._on_translated, self._log, max_inflight=6)

            BROADCASTER.broadcast("status", {"state": "running",
                                             "detail": "识别中",
                                             "model": self.model_name})

            seg_q: queue.Queue = queue.Queue(maxsize=16)
            asr = threading.Thread(target=self._asr_loop, args=(seg_q, model),
                                   daemon=True, name="asr")
            asr.start()
            seg = stage1_asr.Segmenter()
            try:
                if self.wav:
                    self._feed_wav(seg, seg_q)
                else:
                    self._feed_mic(seg, seg_q)
            finally:
                tail = seg.close()
                if tail is not None:
                    seg_q.put(tail)
                seg_q.put(None)
                asr.join(timeout=120)
                self._disp.drain(timeout=45)
            BROADCASTER.broadcast("status", {"state": "stopped",
                                             "detail": "已停止"})
        except Exception as e:
            print(f"[live] 流水线异常：{type(e).__name__}: {e}", file=sys.stderr)
            BROADCASTER.broadcast("status", {"state": "error",
                                             "detail": f"{type(e).__name__}: {e}"})

    def _make_client(self):
        mock = self.mock
        base_url = self.base_url or (MOCK_BASE_URL if mock
                                     else os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL))
        if not mock and not os.environ.get("LLM_API_KEY"):
            print("⚠️  LLM_API_KEY 是空的，真实翻译会失败（先用 --mock 演练）。",
                  file=sys.stderr)
        return make_client(base_url, "mock" if mock else os.environ.get("LLM_API_KEY", ""),
                           timeout=8.0)

    def _translate(self, en: str, on_delta) -> str:
        text = (MOCK_MARK + en) if self.mock else en
        return translate_with_fallback(self._client, self.model_name, text,
                                       on_delta=on_delta, retries=2)

    def _on_translated(self, en: str, zh: str) -> None:
        BROADCASTER.broadcast("final_zh", {"en": en, "zh": zh})
        if self._log:
            self._log.add(en, zh)

    def _asr_loop(self, seg_q: queue.Queue, model) -> None:
        while True:
            seg = seg_q.get()
            if seg is None:
                return
            try:
                text = stage1_asr.speech_to_text(seg, model)
            except Exception as e:
                print(f"⚠️ 这一句识别失败：{type(e).__name__}: {e}",
                      file=sys.stderr, flush=True)
                continue
            if not text:
                continue
            BROADCASTER.broadcast("final_en", {"en": text})
            if self._disp:
                self._disp.submit(text)

    def _note_block(self, block: np.ndarray, seg) -> None:
        with self._lock:
            self._stats["chunks"] += 1
            self._stats["seconds"] += stage1_asr.BLOCK_MS / 1000
            peak = float(np.abs(block).max()) if block.size else 0.0
            self._stats["peak"] = max(self._stats["peak"], peak)
            level = stage1_asr.db(stage1_asr.rms(block))
            self._stats["vad_peak"] = max(self._stats["vad_peak"], level)
            if seg.thresh is not None:
                self._stats["vad_threshold"] = seg.thresh

    def _feed_mic(self, seg, seg_q: queue.Queue) -> None:
        audio_q: queue.Queue = queue.Queue(
            maxsize=int(6000 / stage1_asr.BLOCK_MS))
        print("\n" + "=" * 60)
        print("前 0.7 秒是标定阶段，请保持安静。之后对着麦克风说英语。")
        print("=" * 60)
        with stage1_asr.MicStream(audio_q, self.device) as mic:
            while not self._stop.is_set():
                try:
                    block = audio_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                self._note_block(block, seg)
                out = seg.feed(block)
                if out is not None:
                    with self._lock:
                        self._stats["segments"] += 1
                    seg_q.put(out)
            if mic.dropped:
                print(f"⚠️ 识别跟不上，丢了 {mic.dropped} 块音频", file=sys.stderr)

    def _feed_wav(self, seg, seg_q: queue.Queue) -> None:
        audio = read_wav(self.wav)
        if self.lead_silence > 0:
            audio = np.concatenate([np.zeros(int(self.lead_silence * stage1_asr.SR),
                                             dtype=np.float32), audio])
        block = int(stage1_asr.SR * stage1_asr.BLOCK_MS / 1000)
        nap = stage1_asr.BLOCK_MS / 1000 / self.speed
        print(f"回放 {self.wav.name}（{self.speed:g}× 倍速）…")
        for i in range(0, len(audio), block):
            if self._stop.is_set():
                return
            b = audio[i:i + block]
            self._note_block(b, seg)
            out = seg.feed(b)
            if out is not None:
                with self._lock:
                    self._stats["segments"] += 1
                seg_q.put(out)
            if nap > 0:
                time.sleep(nap)


# ==========================================================================
# 服务
# ==========================================================================

def build_app(index_path: Path, runner, mode: str):
    @asynccontextmanager
    async def lifespan(_app):
        BROADCASTER.bind_loop(asyncio.get_running_loop())
        try:
            yield
        finally:
            runner.stop()

    app = FastAPI(title="课堂同传", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        if not index_path.exists():
            return HTMLResponse(
                f"<h1>找不到界面文件</h1><p>期望路径：{index_path}</p>",
                status_code=500)
        return HTMLResponse(index_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health() -> JSONResponse:
        return JSONResponse({
            "state": mode,
            "runner": "running" if runner.running else "idle",
            "clients": BROADCASTER.client_count,
            "history": len(BROADCASTER.history()),
            # 演示模式 / 未启动时给 None，前端据此隐藏诊断条，
            # 而不是拼出 "undefined 块 / undefineds"。
            "capture": runner.capture(),
        })

    def _summary_markdown() -> str:
        pairs: list = []
        for p in BROADCASTER.history():
            ev, en = p.get("event"), p.get("en", "")
            if not en:
                continue
            if ev == "final_en":
                pairs.append([en, ""])
            elif ev == "final_zh":
                for row in pairs:
                    if row[0] == en and not row[1]:
                        row[1] = p.get("zh", "")
                        break
                else:
                    pairs.append([en, p.get("zh", "")])
        out = [f"# 课堂笔记（{time.strftime('%Y-%m-%d %H:%M')}）", ""]
        if not pairs:
            out += ["_还没有字幕内容。_", ""]
        for i, (en, zh) in enumerate(pairs, 1):
            out.append(f"{i}. **{en}**")
            out.append(f"   - {zh if zh else '（本句没有译文）'}")
        out += ["", f"> 共 {len(pairs)} 句 · 由课堂同传自动生成。"]
        return "\n".join(out)

    @app.get("/api/summary")
    async def summary() -> JSONResponse:
        try:
            return JSONResponse({"summary": _summary_markdown()})
        except Exception as e:
            return JSONResponse(
                {"error": f"生成笔记失败：{type(e).__name__}: {e}"}, status_code=500)

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        q: asyncio.Queue = asyncio.Queue(maxsize=BROADCASTER.queue_limit)
        BROADCASTER.add(q)
        try:
            await ws.send_text(json.dumps(
                {"event": "status", "state": "idle", "detail": "已连接"},
                ensure_ascii=False))
            for payload in BROADCASTER.history():
                await ws.send_text(json.dumps(payload, ensure_ascii=False))
            sender = asyncio.create_task(_pump(ws, q))
            receiver = asyncio.create_task(_receive(ws, runner))
            done, pending = await asyncio.wait(
                {sender, receiver}, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
        except WebSocketDisconnect:
            pass
        except Exception as e:
            print(f"[ws] 连接异常：{type(e).__name__}: {e}")
        finally:
            BROADCASTER.remove(q)

    return app


async def _pump(ws: WebSocket, q: asyncio.Queue) -> None:
    while True:
        payload = await q.get()
        await ws.send_text(json.dumps(payload, ensure_ascii=False))


async def _receive(ws: WebSocket, runner) -> None:
    """客户端 → 服务端是纯文本帧 "start" / "stop"，也容忍 JSON 形式。"""
    while True:
        msg = await ws.receive_text()
        action = msg.strip()
        if action.startswith("{"):
            try:
                action = str(json.loads(action).get("action", "")).strip()
            except json.JSONDecodeError:
                action = ""
        if action == "start":
            print("[ws] 收到 start")
            runner.start()
        elif action == "stop":
            print("[ws] 收到 stop")
            runner.stop()


def main() -> None:
    ap = argparse.ArgumentParser(description="课堂同传：浏览器字幕界面")
    ap.add_argument("--demo", action="store_true",
                    help="假数据演示，不加载模型")
    ap.add_argument("--wav", default=None,
                    help="用 WAV 文件代替麦克风（真实流水线）")
    ap.add_argument("--mock", action="store_true",
                    help="翻译走本地 mock_server.py")
    ap.add_argument("--base-url", default=None,
                    help="OpenAI 兼容网关地址（默认取 LLM_BASE_URL）")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="--wav 的回放倍速（>1 用于快速验证）")
    ap.add_argument("--lead-silence", type=float, default=1.2,
                    help="--wav 模式下开头垫的静音秒数（标定用）")
    ap.add_argument("--device", type=int, default=None, help="麦克风设备号")
    ap.add_argument("--no-log", action="store_true",
                    help="不把定稿句子写入 项目资料/transcripts/")
    ap.add_argument("--interval", type=float, default=2.0,
                    help="--demo 每句间隔秒数")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    add_model_arguments(ap)
    args = ap.parse_args()

    try:
        import uvicorn
    except ImportError:
        raise SystemExit("缺少 fastapi/uvicorn：pip install fastapi uvicorn websockets")

    index_path = Path(__file__).with_name("web") / "index.html"
    if args.demo:
        runner = DemoRunner(interval=args.interval)
        mode = "demo"
    else:
        log_dir = None if args.no_log else DATA_DIR / "transcripts"
        runner = LiveRunner(
            wav=args.wav, mock=args.mock, base_url=args.base_url,
            model_name=args.model, asr_device=args.asr_device,
            compute_type=args.compute_type, device=args.device,
            speed=args.speed, lead_silence=args.lead_silence, log_dir=log_dir)
        mode = "live"

    app = build_app(index_path, runner, mode)
    if args.demo:
        runner.start()

    print("=" * 72)
    print(f"界面地址：http://{args.host}:{args.port}")
    print(f"WebSocket：ws://{args.host}:{args.port}/ws")
    print("点页面上的「开始」启动流水线，「停止」随时停下。")
    print("=" * 72)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    except KeyboardInterrupt:
        pass
    finally:
        runner.stop()


if __name__ == "__main__":
    main()
