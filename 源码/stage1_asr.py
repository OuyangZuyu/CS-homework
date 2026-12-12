import argparse
import queue
import sys
import threading
import time
import wave
from collections import deque
from pathlib import Path

from asr_models import DEFAULT_MODEL, add_model_arguments, compute_type_for, model_source
from project_paths import DEMO_WAV

import numpy as np
import sounddevice as sd

# 音频采样率，单位 Hz。
SR = 16000
BLOCK_MS = 30
BLOCK = SR * BLOCK_MS // 1000



# 标定用的最低电平，单位 dBFS。
CALIB_FLOOR_DB = -100.0


# 低于此置信度的转写片段会被过滤。
MIN_AVG_LOGPROB = -0.7


def db(x: float) -> float:

    return 20.0 * np.log10(max(x, 1e-12))


def rms(block: np.ndarray) -> float:
    return float(np.sqrt((block ** 2).mean()))


# 采集麦克风音频并放入有界队列。
class MicStream:


    def __init__(self, q: queue.Queue, device=None):
        self.q = q
        self.device = device
        self.stream = None
        self.dropped = 0

    def _callback(self, indata, frames, time_info, status):


        block = indata[:, 0].copy()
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

    def __enter__(self):
        self.stream = sd.InputStream(
            samplerate=SR,
            channels=1,
            dtype="float32",
            blocksize=BLOCK,
            device=self.device,
            callback=self._callback,
        )
        self.stream.start()
        return self

    def __exit__(self, *exc):
        self.stream.stop()
        self.stream.close()
        return False


# 根据背景电平和停顿切分语音。
class Segmenter:


    def __init__(self,
                 margin_db: float = 9.0,
                 calib_ms: int = 700,
                 min_sil_ms: int = 400,
                 min_speech_ms: int = 250,
                 max_segment_s: float = 25.0,
                 pad_ms: int = 150):
        self.margin_db = margin_db
        self.calib_blocks = max(1, calib_ms // BLOCK_MS)
        self.min_sil_blocks = max(1, min_sil_ms // BLOCK_MS)
        self.min_speech_blocks = max(1, min_speech_ms // BLOCK_MS)
        self.max_blocks = int(max_segment_s * 1000 / BLOCK_MS)

        self.thresh = None
        self._calib = []
        self._pre = deque(maxlen=max(1, pad_ms // BLOCK_MS))
        self._buf = []
        self._sil = 0
        self._speaking = False

    @property
    def ready(self) -> bool:
        return self.thresh is not None

    # 接收一个音频块，切句完成时返回该片段。
    def feed(self, block: np.ndarray):

        level = db(rms(block))


        if self.thresh is None:
            self._calib.append(level)
            if len(self._calib) >= self.calib_blocks:


                raw_floor = float(np.percentile(self._calib, 30))


                floor = max(raw_floor, CALIB_FLOOR_DB)
                self.thresh = floor + self.margin_db

                print(f"\n[标定完成] 房间底噪 {floor:.1f} dBFS "
                      f"→ 说话阈值 {self.thresh:.1f} dBFS")
                if raw_floor < CALIB_FLOOR_DB:


                    print(f"  （标定段是数字静音，已按下限 {CALIB_FLOOR_DB:.0f} "
                          f"dBFS 处理）")
                elif floor > -35:

                    print("  ⚠️ 底噪偏高 —— 标定时可能有人说话，"
                          "建议重开一次，前 0.7 秒保持安静。")
                print()
            return None


        if level > self.thresh:
            if not self._speaking:
                self._speaking = True


                self._buf = list(self._pre)
                self._pre.clear()
                print(f"▸ 开始说话  (电平 {level:.1f} dBFS)")
            self._buf.append(block)
            self._sil = 0
        else:
            if self._speaking:
                self._buf.append(block)
                self._sil += 1
                if self._sil >= self.min_sil_blocks:
                    dur = len(self._buf) * BLOCK_MS / 1000
                    print(f"▸ 静音 {self._sil * BLOCK_MS / 1000:.1f}s "
                          f"→ 送识别  (本句 {dur:.1f}s)")
                    return self._flush()
            else:

                self._pre.append(block)


        if self._speaking and len(self._buf) >= self.max_blocks:
            print(f"▸ 已达 {self.max_blocks * BLOCK_MS / 1000:.0f}s 上限 → 强制切断")
            return self._flush()

        return None

    def _flush(self):

        seg = np.concatenate(self._buf) if self._buf else None
        long_enough = len(self._buf) >= self.min_speech_blocks
        self._buf = []
        self._sil = 0
        self._speaking = False
        if seg is None or not long_enough:
            return None
        return np.ascontiguousarray(seg, dtype=np.float32)

    def close(self):

        if self._buf:
            return self._flush()
        return None


def load_model(model_name: str = DEFAULT_MODEL, *, device: str = "cpu",
               compute: str | None = None):
    from faster_whisper import WhisperModel
    print(f"加载模型 {model_name} ...")
    t0 = time.perf_counter()
    model = WhisperModel(model_source(model_name), device=device, compute_type=compute_type_for(device, compute))
    print(f"  完成 {time.perf_counter() - t0:.1f}s")


    speech_to_text(np.zeros(SR, dtype=np.float32), model)
    print("  预热完成")
    return model


# 转写单个语音片段并过滤低置信度结果。
def speech_to_text(audio: np.ndarray, model,
                   min_logprob: float = MIN_AVG_LOGPROB) -> str:


    segments, _ = model.transcribe(
        np.ascontiguousarray(audio, dtype=np.float32),
        language="en",
        beam_size=1,
        condition_on_previous_text=False,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
        no_speech_threshold=0.6,

    )

    kept = []
    for s in segments:


        if s.avg_logprob < min_logprob:
            continue
        kept.append(s.text.strip())

    return " ".join(kept).strip()


# 消费待转写片段，停止后处理完队列再退出。
def worker_loop(seg_q: queue.Queue, model, stop: threading.Event):


    while True:
        try:
            seg = seg_q.get(timeout=0.2)
        except queue.Empty:
            if stop.is_set():
                break
            continue

        try:
            dur = len(seg) / SR
            t0 = time.perf_counter()
            text = speech_to_text(seg, model)
            dt = time.perf_counter() - t0

            if text:
                print(f"\n  EN  {text}")
                print(f"      [{dur:.1f}s 音频 / {dt:.2f}s 识别 / {dt / dur:.2f}x]\n")


        except Exception as e:
            print(f"⚠️  这一句识别失败：{type(e).__name__}: {e}")
        finally:
            seg_q.task_done()


# 将 WAV 分块送入与麦克风共用的断句器。
def feed_file(path: Path, seg: Segmenter, seg_q: queue.Queue,
              lead_sil_s: float = 1.2, speed: float = 1.0):


    with wave.open(str(path), "rb") as w:
        raw = w.readframes(w.getnframes())
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if lead_sil_s > 0:
        audio = np.concatenate([np.zeros(int(lead_sil_s * SR), dtype=np.float32), audio])

    if speed <= 1:
        print(f"回放 {path.name}（前面补 {lead_sil_s}s 静音用于标定），模拟实时速度...\n")
    else:
        print(f"回放 {path.name}（前面补 {lead_sil_s}s 静音用于标定），{speed:g}× 倍速...\n")


    nap = BLOCK_MS / 1000 / max(speed, 1e-6)
    for i in range(0, len(audio), BLOCK):
        out = seg.feed(audio[i:i + BLOCK])
        if out is not None:
            seg_q.put(out)
        if nap > 0:
            time.sleep(nap)

    tail = seg.close()
    if tail is not None:
        seg_q.put(tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0, help="跑多少秒后停，0=一直跑")
    ap.add_argument("--demo", action="store_true", help="不用麦克风，回放 demo wav")
    ap.add_argument("--wav", type=str, default=None,
                    help="回放指定的 wav 文件（自动进入演示模式）")
    ap.add_argument("--device", type=int, default=None, help="输入设备索引")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="--demo/--wav 的回放倍速（>1 用于快速回归测试，默认 1）")
    ap.add_argument("--list-devices", action="store_true")
    add_model_arguments(ap)
    args = ap.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    model = load_model(model_name=args.model, device=args.asr_device,
                       compute=args.compute_type)


    seg_q: queue.Queue = queue.Queue(maxsize=16)
    stop = threading.Event()
    th = threading.Thread(target=worker_loop, args=(seg_q, model, stop), daemon=True)
    th.start()

    seg = Segmenter()

    if args.demo or args.wav:


        if args.wav:
            wav_path = Path(args.wav)
        else:
            wav_path = DEMO_WAV
        if not wav_path.exists():
            raise SystemExit(f"找不到音频文件：{wav_path}")
        feed_file(wav_path, seg, seg_q, speed=args.speed)
    else:

        audio_q: queue.Queue = queue.Queue(maxsize=int(6000 / BLOCK_MS))
        print("\n" + "=" * 60)
        print("前 0.7 秒是标定阶段，请保持安静，不要说话。")
        print("之后对着麦克风说英语。Ctrl+C 结束。")
        print("=" * 60)

        deadline = time.time() + args.seconds if args.seconds else None
        mic = MicStream(audio_q, args.device)

        try:
            with mic:
                while deadline is None or time.time() < deadline:
                    try:
                        block = audio_q.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    out = seg.feed(block)
                    if out is not None:
                        seg_q.put(out)
        except KeyboardInterrupt:
            print("\n\n收到 Ctrl+C，收尾...")
        finally:
            if mic.dropped:
                print(f"⚠️  识别跟不上，丢了 {mic.dropped} 块音频（约 "
                      f"{mic.dropped * BLOCK_MS / 1000:.1f}s）")
            tail = seg.close()
            if tail is not None:
                seg_q.put(tail)


    print("\n等待识别线程处理完剩余句子...")
    stop.set()
    th.join(timeout=120)
    if th.is_alive():
        print("⚠️  识别线程 120 秒仍未结束（模型可能卡住），直接退出。")
    print("结束。")

    if not seg.ready and not (args.demo or args.wav):
        print("\n⚠️ 标定都没完成就退出了 —— 检查麦克风是否正常。")


if __name__ == "__main__":
    main()
