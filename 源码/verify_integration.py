import argparse
import json
from contextlib import redirect_stdout
from io import StringIO

import httpx
from openai import OpenAI

import simtrans_lite
from asr_models import add_model_arguments
from project_paths import DEMO_WAV


def main():
    parser = argparse.ArgumentParser()
    add_model_arguments(parser)
    args = parser.parse_args()
    requests = []

    def reply(request):
        payload = json.loads(request.content)
        requests.append(payload["messages"][-1]["content"])
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "【模拟译文】测试。"}}],
        })

    model = simtrans_lite.load_model(model_name=args.model, device=args.asr_device,
                       compute=args.compute_type)
    output = StringIO()
    with httpx.Client(transport=httpx.MockTransport(reply)) as http_client:
        with OpenAI(base_url="http://test.invalid/v1", api_key="not-needed",
                    http_client=http_client, max_retries=0) as client:
            with redirect_stdout(output):
                simtrans_lite.run_wav(str(DEMO_WAV), model, client, True, 1.2)

    result = output.getvalue()
    print(result, end="")
    captions = [line for line in result.splitlines() if line.startswith(("EN  ", "ZH  "))]
    if len(captions) != 6 or len(requests) != 3:
        raise SystemExit("FAIL: expected three English/translated output pairs")
    for english, chinese, request in zip(captions[::2], captions[1::2], requests):
        if not (english.startswith("EN  ") and english[4:] in request
                and chinese.startswith("ZH  【模拟译文】")):
            raise SystemExit("FAIL: caption pair did not match the translation request")
    print("PASS: 3 English/translated output pairs")


if __name__ == "__main__":
    main()
