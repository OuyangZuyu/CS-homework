"""录制或回放室内测试音频，逐条保留英中字幕和翻译增量。"""

import argparse
import json
import math
import os
import queue
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime
from itertools import chain, repeat
from pathlib import Path

from asr_models import add_model_arguments, compute_type_for
from project_paths import DATA_DIR


DEFAULT_LEVELS_DB = (0, -6, -12, -18)
BACKGROUND_RMS_DBFS = -50
BACKGROUND_SEED = 0


def wav_blocks(path, block_size, sample_rate):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (sample_rate, 1, 2):
            raise ValueError("输入 WAV 必须为 16 kHz、单声道、PCM 16-bit")
        while block := wav.readframes(block_size):
            yield block


def level_blocks(path, asr, level_db, room_tone):
    import numpy as np

    speech_gain = 10 ** (level_db / 20)
    noise_rms = 32768 * 10 ** (BACKGROUND_RMS_DBFS / 20)
    rng = np.random.default_rng(BACKGROUND_SEED)
    # 同一段纯底噪用于断句器标定，每档的底噪序列从同一点开始。
    calibration = repeat(bytes(asr.BLOCK * 2), math.ceil(asr.SR / asr.BLOCK))
    position = 0
    with closing(wav_blocks(path, asr.BLOCK, asr.SR)) as speech:
        for pcm in chain(calibration, speech):
            signal = np.frombuffer(pcm, dtype="<i2")
            if room_tone is None:
                noise = rng.normal(0, noise_rms, size=signal.size)
            else:
                indices = np.arange(position, position + signal.size)
                noise = room_tone.take(indices, mode="wrap")
            position += signal.size
            mixed = np.rint(signal * speech_gain + noise)
            yield np.clip(mixed, -32768, 32767).astype("<i2").tobytes()


def mic_blocks(asr, device, seconds):
    import sounddevice as sd

    remaining = None if seconds is None else round(seconds * asr.SR)
    with sd.RawInputStream(samplerate=asr.SR, blocksize=asr.BLOCK, channels=1,
                           dtype="int16", device=device) as stream:
        print("录音已开始。前 1 秒请保持安静，按 Ctrl+C 结束录音。", flush=True)
        while remaining is None or remaining > 0:
            frames = asr.BLOCK if remaining is None else min(asr.BLOCK, remaining)
            block, overflowed = stream.read(frames)
            if overflowed:
                print("麦克风缓冲区溢出，录音可能有缺口。", file=sys.stderr, flush=True)
            yield bytes(block)
            if remaining is not None:
                remaining -= frames


def transcribe(segments, asr, model, translate, transcript, events):
    def log(number, event, text):
        record = {"segment": number, "event": event, "text": text, "ts": time.time()}
        print(json.dumps(record, ensure_ascii=False), file=events)

    def caption(number, lang, text):
        line = f"[{number:04d}] {lang}  {text}"
        print(line, file=transcript)
        print(line, flush=True)

    for number, audio in iter(segments.get, None):
        try:
            en = asr.speech_to_text(audio, model)
        except Exception as exc:
            message = f"转写失败（{type(exc).__name__}）"
            log(number, "asr_error", message)
            print(f"[{number:04d}] {message}", file=sys.stderr, flush=True)
            continue
        if not en:
            log(number, "asr_empty", "")
            continue

        log(number, "final_en", en)
        caption(number, "EN", en)
        zh = translate(en, lambda delta: log(number, "zh_delta", delta))
        log(number, "final_zh", zh)
        caption(number, "ZH", zh)


def record_session(session, blocks, asr, model, translate):
    import numpy as np

    session.mkdir(parents=True)
    print(f"输出目录：{session.resolve()}", flush=True)

    segmenter = asr.Segmenter()
    segments = queue.Queue()
    number = 0
    interrupted = False
    with (
        (session / "transcript.txt").open("w", encoding="utf-8", buffering=1) as transcript,
        (session / "captions.jsonl").open("w", encoding="utf-8", buffering=1) as events,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        worker = pool.submit(transcribe, segments, asr, model, translate, transcript, events)
        try:
            with closing(blocks), wave.open(str(session / "audio.wav"), "wb") as wav:
                wav.setparams((1, 2, asr.SR, 0, "NONE", "not compressed"))
                for pcm in blocks:
                    if worker.done():
                        worker.result()
                    wav.writeframesraw(pcm)
                    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
                    segment = segmenter.feed(samples)
                    if segment is not None:
                        number += 1
                        segments.put((number, segment))
        except KeyboardInterrupt:
            interrupted = True
            print("\n已停止输入，正在保存剩余字幕。", flush=True)
        finally:
            try:
                tail = segmenter.close()
                if tail is not None:
                    segments.put((number + 1, tail))
            finally:
                segments.put(None)
        worker.result()

    print(f"保存完成：{session.resolve()}", flush=True)
    return not interrupted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, help="输入麦克风设备编号")
    parser.add_argument("--list-devices", action="store_true", help="列出音频设备")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--seconds", type=float, help="录满指定秒数后自动停止")
    inputs.add_argument("--wav", type=Path, help="回放 16 kHz 单声道 PCM16 WAV")
    parser.add_argument("--levels", type=float, nargs="*", metavar="dB",
                        help="与 --wav 同用。省略数值时测试 0、-6、-12、-18 dB")
    parser.add_argument("--noise-wav", type=Path,
                        help="多响度测试用的纯室内底噪，同为 16 kHz 单声道 PCM16 WAV")
    parser.add_argument("--output-dir", type=Path,
                        default=DATA_DIR / "room_tests", help="测试结果父目录")
    parser.add_argument("--mock", action="store_true", help="使用本地 mock_server.py")
    add_model_arguments(parser)
    args = parser.parse_args()

    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds < 1 / 16000):
        parser.error("--seconds 必须是至少一个采样周期的有限时长")
    if args.wav is not None and not args.wav.is_file():
        parser.error(f"找不到录音文件：{args.wav}")
    if args.levels is not None:
        if args.wav is None:
            parser.error("--levels 需要指定 --wav")
        levels = args.levels or DEFAULT_LEVELS_DB
        if any(not math.isfinite(level) or level > 0 for level in levels):
            parser.error("--levels 只接受有限的衰减值（0 或负数）")
        if len(set(levels)) != len(levels):
            parser.error("--levels 中的响度档位不能重复")
    if args.noise_wav is not None and args.levels is None:
        parser.error("--noise-wav 需要配合 --levels")

    from stage2_translate import DEFAULT_MODEL, MOCK_BASE_URL, make_client, translate_with_fallback

    if args.mock:
        base_url, api_key, llm_model = MOCK_BASE_URL, "mock", DEFAULT_MODEL
    else:
        base_url, api_key, llm_model = (os.getenv(name) for name in
                                      ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"))
        if not all((base_url, api_key, llm_model)):
            parser.error("请配置 LLM_BASE_URL、LLM_API_KEY、LLM_MODEL，或使用 --mock")

    import numpy as np
    import stage1_asr as asr

    room_tone = None
    if args.noise_wav is not None:
        try:
            pcm = b"".join(wav_blocks(args.noise_wav, asr.BLOCK, asr.SR))
        except (OSError, EOFError, ValueError, wave.Error) as exc:
            parser.error(f"无法读取 --noise-wav（{exc}）")
        if not pcm:
            parser.error("--noise-wav 为空")
        room_tone = np.frombuffer(pcm, dtype="<i2")

    model = asr.load_model(args.model, device=args.asr_device, compute=args.compute_type)
    session = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    with make_client(base_url, api_key) as client:
        def translate(en, on_delta):
            return translate_with_fallback(client, llm_model, en, on_delta=on_delta)

        if args.levels is None:
            blocks = (wav_blocks(args.wav, asr.BLOCK, asr.SR) if args.wav is not None
                      else mic_blocks(asr, args.device, args.seconds))
            record_session(session, blocks, asr, model, translate)
            return

        session.mkdir(parents=True)
        background = {"wav": str(args.noise_wav.resolve())} if room_tone is not None else {
            "type": "white_noise", "rms_dbfs": BACKGROUND_RMS_DBFS, "seed": BACKGROUND_SEED,
        }
        conditions = {
            "source_wav": str(args.wav.resolve()),
            "speech_gain_db": levels,
            "background": background,
            "asr_model": args.model,
            "asr_device": args.asr_device,
            "compute_type": compute_type_for(args.asr_device, args.compute_type),
            "translation": {"model": llm_model, "mock": args.mock},
        }
        (session / "conditions.json").write_text(
            json.dumps(conditions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for index, level in enumerate(levels, start=1):
            output = session / f"{index:02d}_{level:g}dB"
            if not record_session(output, level_blocks(args.wav, asr, level, room_tone),
                                  asr, model, translate):
                break


if __name__ == "__main__":
    main()
