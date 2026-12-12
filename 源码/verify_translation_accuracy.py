"""Evaluate Stage 2 English-to-Chinese translations against human references."""

import argparse
import json
import os
import unicodedata
from pathlib import Path

from project_paths import DATA_DIR
from stage2_translate import NOISE_MARK, UNAVAILABLE, make_client, translate_with_fallback


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(char for char in text
                   if char == "%" or (not char.isspace()
                                      and not unicodedata.category(char).startswith("P")))


# 用较长文本的长度归一化字符编辑距离。
def similarity(reference, actual):
    previous = list(range(len(actual) + 1))
    for i, expected in enumerate(reference, 1):
        current = [i]
        for j, char in enumerate(actual, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (expected != char)))
        previous = current
    return 1 - previous[-1] / max(len(reference), len(actual))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path,
                        default=DATA_DIR / "translation_references.json")
    parser.add_argument("--predictions", type=Path, help="Offline JSON object mapping case IDs to translations")
    args = parser.parse_args()
    cases = read_json(args.references)
    if not cases:
        parser.error("reference set is empty")

    if args.predictions:
        predictions = read_json(args.predictions)
        missing = [case["id"] for case in cases if case["id"] not in predictions]
        if missing:
            parser.error("missing translations: " + ", ".join(missing))
    else:
        config = [os.getenv(name) for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")]
        if not all(config):
            parser.error("set LLM_BASE_URL, LLM_API_KEY and LLM_MODEL, or use --predictions")
        base_url, api_key, model = config
        client = make_client(base_url, api_key)

    scores = []
    failed = 0
    for case in cases:
        actual = (predictions[case["id"]] if args.predictions
                  else translate_with_fallback(client, model, case["en"]))
        normalized = normalize(actual)
        refs = [normalize(ref) for ref in case["zh"]]
        if not refs or not all(refs):
            parser.error(f"empty reference for {case['id']}")
        unavailable = (not normalized or "翻译中断" in actual
                       or actual.strip() in (NOISE_MARK, UNAVAILABLE))
        failed += unavailable
        score = 0.0 if unavailable else max(similarity(ref, normalized) for ref in refs)
        scores.append(score)
        print(f"\n{case['id']}\n  EN: {case['en']}")
        for ref in case["zh"]:
            print(f"  REF: {ref}")
        print(f"  ZH: {actual or '(empty)'}\n  Reference match: {score:.2%}")
    print(f"\nOverall reference match: {sum(scores) / len(scores):.2%}")
    print(f"Failed or interrupted: {failed}/{len(scores)}")


if __name__ == "__main__":
    main()
