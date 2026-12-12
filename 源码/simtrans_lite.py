from __future__ import annotations

import argparse
import os
import queue
import time
from collections import deque
from pathlib import Path

from asr_models import DEFAULT_MODEL, add_model_arguments, compute_type_for, model_source

import numpy as np


# 音频采样率，单位 Hz。
SR = 16000
BLOCK_MS = 30


LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://your-gateway.example.edu/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-flash")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")


def db(x: float) -> float:

    return 20.0 * np.log10(max(x, 1e-12))


# 转写单个语音片段并过滤低置信度结果。
def speech_to_text(audio: np.ndarray, model) -> str:


    segments, _info = model.transcribe(
        np.ascontiguousarray(audio, dtype=np.float32),
        language="en",
        beam_size=1,
        condition_on_previous_text=False,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
        no_speech_threshold=0.6,
    )
    return " ".join(s.text.strip() for s in segments).strip()


def translate(client, text: str, timeout_s: float = 20.0) -> str:


    if not text.strip():
        return ""
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            temperature=0.2,
            timeout=timeout_s,
            messages=[
                {"role": "system",
                 "content": "你是课堂同传译者。把用户给的英文译成简洁准确的中文，"
                            "只输出译文，不要解释，不要加引号。"},
                {"role": "user", "content": text},
            ],
        )

        if not hasattr(resp, "choices"):
            return "[翻译失败：返回体不是 chat completion，检查 base_url 是否少了 /v1]"
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        return f"[翻译失败：{type(e).__name__}]"


def record(seconds: float) -> np.ndarray:


    import sounddevice as sd
    frames = int(seconds * SR)
    audio = sd.rec(frames, samplerate=SR, channels=1, dtype="float32")
    sd.wait()
    return audio.reshape(-1)


# 校验 WAV 格式并转换为归一化浮点采样值。
def read_wav(path: str) -> np.ndarray:


    import wave
    with wave.open(path, "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sr != SR or ch != 1 or sw != 2:
        raise SystemExit(
            f"❌ {path} 是 {sr} Hz / {ch} 声道 / {sw * 8} bit，"
            f"需要 {SR} Hz / 1 声道 / 16 bit。\n"
            f"   转换：ffmpeg -i \"{path}\" -ar {SR} -ac 1 -sample_fmt s16 out.wav"
        )
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


# 采集麦克风音频并放入有界队列。
class MicStream:


    def __init__(self, device=None, max_blocks: int = 100):
        import sounddevice as sd
        self.q: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_blocks)
        self.blocksize = int(SR * BLOCK_MS / 1000)
        self._stream = sd.InputStream(
            samplerate=SR, channels=1, dtype="float32",
            blocksize=self.blocksize, device=device, callback=self._callback,
        )
        self.dropped = 0
        self.overflow = 0

    def _callback(self, indata, frames, _t, status) -> None:
        if status:
            self.overflow += 1
        block = indata.copy()
        try:
            self.q.put_nowait(block)
        except queue.Full:


            try:
                self.q.get_nowait()
            except queue.Empty:
                pass
            try:
                self.q.put_nowait(block)
            except queue.Full:
                self.dropped += 1

    def start(self) -> None:
        self._stream.start()

    def read(self, timeout: float = 0.5):
        try:
            return self.q.get(timeout=timeout).reshape(-1)
        except queue.Empty:
            return None

    def stop(self) -> None:
        self._stream.stop()
        self._stream.close()


# 根据背景电平和停顿切分语音。
class Segmenter:


    def __init__(self, thresh_margin_db: float = 9.0,
                 min_sil_ms: int = 400, min_speech_ms: int = 250,
                 max_segment_s: float = 25.0, pad_ms: int = 150,
                 calib_ms: int = 700):
        self.win = int(SR * BLOCK_MS / 1000)
        self.margin = thresh_margin_db
        self.min_sil_ms = min_sil_ms
        self.min_speech_ms = min_speech_ms
        self.max_segment_s = max_segment_s
        self.pad = int(SR * pad_ms / 1000)
        self.calib_n = max(1, int(calib_ms / BLOCK_MS))
        self._calib: list[float] = []
        self.threshold: float | None = None
        self._buf: list[np.ndarray] = []
        self._pre: deque[np.ndarray] = deque(maxlen=max(0, self.pad // self.win))
        self._sil_ms = 0.0
        self._speech_ms = 0.0

    # 用开头的背景音标定语音阈值。
    def _update_threshold(self, level: float) -> None:
        if self.threshold is not None:
            return
        self._calib.append(level)
        if len(self._calib) >= self.calib_n:
            floor = float(np.percentile(self._calib, 30))
            self.threshold = floor + self.margin

    # 接收一个音频块，切句完成时返回该片段。
    def feed(self, chunk: np.ndarray):

        chunk = np.ascontiguousarray(chunk, dtype=np.float32).reshape(-1)
        level = db(float(np.sqrt(float(chunk @ chunk) / max(chunk.size, 1))))
        self._update_threshold(level)
        if self.threshold is None:
            return None

        speaking = level > self.threshold
        if not self._buf:


            if not speaking:
                self._pre.append(chunk)
                return None
            self._buf.extend(self._pre)
            self._pre.clear()
        self._buf.append(chunk)

        if speaking:
            self._sil_ms = 0.0
            self._speech_ms += BLOCK_MS
        else:
            self._sil_ms += BLOCK_MS

        too_long = self._speech_ms >= self.max_segment_s * 1000
        if self._speech_ms and (self._sil_ms >= self.min_sil_ms or too_long):
            return self._finish()
        return None

    def _finish(self):
        keep = self._speech_ms >= self.min_speech_ms
        audio = np.concatenate(self._buf).reshape(-1) if keep else None
        self._buf, self._sil_ms, self._speech_ms = [], 0.0, 0.0
        if not keep:
            return None
        return audio

    def flush(self):
        return self._finish() if self._buf else None


def make_client(mock: bool):


    from openai import OpenAI
    kw = dict(max_retries=0, timeout=8.0)
    if mock:

        return OpenAI(base_url="http://127.0.0.1:8791/v1",
                      api_key="not-needed", **kw)
    if not LLM_API_KEY:
        print("⚠️  LLM_API_KEY 是空的，翻译会失败。先用 --mock 练手。")
    return OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY or "empty", **kw)


def load_model(device: str = "cpu", compute: str | None = None, *,
               model_name: str = DEFAULT_MODEL):
    from faster_whisper import WhisperModel
    t0 = time.perf_counter()
    model = WhisperModel(model_source(model_name), device=device, compute_type=compute_type_for(device, compute))
    print(f"{model_name} 模型加载完成 {time.perf_counter() - t0:.1f}s")

    speech_to_text(np.zeros(SR, dtype=np.float32), model)
    return model


def handle(audio: np.ndarray, model, client, do_translate: bool) -> None:

    t0 = time.perf_counter()
    en = speech_to_text(audio, model)
    t_asr = time.perf_counter() - t0
    if not en:
        return
    dur = max(len(audio) / SR, 1e-6)
    print(f"\n[{dur:4.1f}s 音频 / {t_asr:4.2f}s 识别 / {t_asr / dur:.2f}x]")
    print(f"EN  {en}")
    if do_translate:
        t1 = time.perf_counter()
        zh = translate(client, en)
        print(f"ZH  {zh}   ({time.perf_counter() - t1:.2f}s)")


# 按实时采集的块长处理 WAV，并提交最后一个片段。
def run_wav(path: str, model, client, do_translate: bool, lead_s: float) -> None:


    audio = read_wav(path)
    if lead_s > 0:
        audio = np.concatenate([np.zeros(int(SR * lead_s), dtype=np.float32), audio])
    step = int(SR * BLOCK_MS / 1000)
    seg = Segmenter()
    for i in range(0, len(audio), step):
        got = seg.feed(audio[i:i + step])
        if got is not None:
            handle(got, model, client, do_translate)
    print("\n-- 文件结束，冲刷最后一段 --")
    got = seg.flush()
    if got is not None:
        handle(got, model, client, do_translate)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", type=float, default=0,
                    help="只录这么多秒然后退出（最简单的用法）")
    ap.add_argument("--wav", type=str, default="",
                    help="用 wav 文件代替麦克风")
    ap.add_argument("--lead-silence", type=float, default=1.2,
                    help="--wav 模式下开头垫几秒静音（给阈值标定用，默认 1.2）")
    ap.add_argument("--no-translate", action="store_true")
    ap.add_argument("--mock", action="store_true",
                    help="翻译打到本地假网关，全程离线")
    ap.add_argument("--device", type=int, default=None, help="输入设备号")
    ap.add_argument("--list-devices", action="store_true")
    add_model_arguments(ap)
    args = ap.parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return

    do_translate = not args.no_translate
    client = make_client(args.mock) if do_translate else None
    model = load_model(model_name=args.model, device=args.asr_device,
                       compute=args.compute_type)


    if args.once:
        audio = record(args.once)
        handle(audio, model, client, do_translate)
        return


    if args.wav:
        run_wav(args.wav, model, client, do_translate, args.lead_silence)
        return


    seg = Segmenter()
    mic = MicStream(device=args.device)
    mic.start()
    print(f"\n🎧 开始采集（采样率 {SR} Hz，块长 {BLOCK_MS} ms）。"
          f"正在标定环境噪声，约 0.7 秒后开始出字幕。Ctrl+C 退出。\n")
    try:
        while True:
            chunk = mic.read()
            if chunk is None:
                continue
            got = seg.feed(chunk)
            if got is not None:
                handle(got, model, client, do_translate)
            if mic.overflow or mic.dropped:
                print(f"⚠️  采集跟不上：声卡溢出 {mic.overflow} 次、队列丢块 {mic.dropped} 次")
                mic.overflow = mic.dropped = 0
    except KeyboardInterrupt:
        print("\n停止。")
    finally:
        mic.stop()
        got = seg.flush()
        if got is not None:
            handle(got, model, client, do_translate)


if __name__ == "__main__":
    main()
