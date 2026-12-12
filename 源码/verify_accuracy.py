"""Score phase-one English ASR against a manifest of verbatim transcripts."""

import argparse
import json
import queue
import re
import unicodedata
import wave
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import stage1_asr as asr
from asr_models import add_model_arguments
from project_paths import DATA_DIR


def words(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", text)


# 计算英文词序列的最少插入、删除和替换次数。
def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, 1):
        current = [i]
        for j, actual in enumerate(hypothesis, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (expected != actual),
            ))
        previous = current
    return previous[-1]


# 用阶段一的断句和转写处理评分音频。
def recognize(path, model, lead_silence):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (asr.SR, 1, 2):
            raise ValueError(f"{path}: expected 16 kHz mono PCM16 WAV")
        if not wav.getnframes():
            raise ValueError(f"{path}: empty recording")
    segments = queue.Queue()
    with redirect_stdout(StringIO()):
        asr.feed_file(path, asr.Segmenter(), segments,
                      lead_sil_s=lead_silence, speed=float('inf'))
    texts = []
    while not segments.empty():
        text = asr.speech_to_text(segments.get_nowait(), model)
        if text:
            texts.append(text)
    return " ".join(texts)


def report(label, errors, count):
    wer = errors / count
    print(f"{label}: WER {wer:.2%} | word accuracy {1 - wer:.2%} ({errors}/{count} edits)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=DATA_DIR / "field_test" / "references.json")
    parser.add_argument("--audio-dir", type=Path,
                        help="Directory containing microphone recordings with the same filenames")
    add_model_arguments(parser)
    args = parser.parse_args()
    cases = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    if not cases:
        parser.error("manifest contains no samples")
    audio_dir = args.audio_dir or args.manifest.parent
    inputs = []
    for case in cases:
        path = audio_dir / case["audio"]
        reference = words(case["text"])
        if not reference or not path.is_file():
            parser.error(f"missing recording or empty reference: {path}")
        inputs.append((path, case["text"], reference))

    lead_silence = 0.0 if args.audio_dir else 1.2
    model = asr.load_model(model_name=args.model, device=args.asr_device,
                       compute=args.compute_type)
    total_errors = total_words = 0
    for path, expected, reference in inputs:
        actual = recognize(path, model, lead_silence)
        errors = edit_distance(reference, words(actual))
        print(f"\n{path.name}\n  REF: {expected}\n  ASR: {actual or '(empty)'}")
        report("  Score", errors, len(reference))
        total_errors += errors
        total_words += len(reference)
    print()
    report("Overall", total_errors, total_words)


if __name__ == "__main__":
    main()
