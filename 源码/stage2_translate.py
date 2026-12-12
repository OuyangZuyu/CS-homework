"""课堂英译中。运行 --help 查看参数，用 --mock 接入模拟网关。"""


from __future__ import annotations

import argparse
import os
import sys
import time

DEFAULT_BASE_URL = "https://your-gateway.example.edu/v1"
DEFAULT_MODEL = "deepseek-flash"
MOCK_BASE_URL = "http://127.0.0.1:8791/v1"

UNAVAILABLE = "[API 不可用，本句未翻译]"
NOISE_MARK = "（识别不清，未翻译）"


def make_client(base_url: str, api_key: str,
                timeout: float = 8.0, max_retries: int = 0, mode: str = ""):


    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("缺少 openai：pip install openai")

    headers = {"X-Mock-Mode": mode} if mode else None
    if mode:

        base_url = base_url.rstrip("/") + f"/{mode}"
    return OpenAI(base_url=base_url, api_key=api_key or "EMPTY",
                  timeout=timeout, max_retries=max_retries,
                  default_headers=headers)


# 校验流式响应结构。
def _check_response(resp) -> None:


    if not hasattr(resp, "choices"):
        raise RuntimeError(
            f"API 返回的不是 chat completion 对象（实际是 {type(resp).__name__}）。"
            f"最常见原因：base_url 少了 /v1，请求打到了网关网页。"
            f"响应片段：{str(resp)[:120]!r}"
        )
    if not resp.choices:
        raise RuntimeError(
            f"API 返回的响应里没有 choices（值为 {resp.choices!r}）。"
            f"常见原因：base_url 指向的不是 chat completions 端点，"
            f"或网关返回了结构不对的 JSON。原始响应：{str(resp)[:200]!r}"
        )


def _looks_like_html(s: str) -> bool:

    t = s.lstrip()[:200].lower()
    return t.startswith("<!doctype") or t.startswith("<html") or "<body" in t


# 发起一次流式翻译请求并转发增量文本。
def _call_once(client, model: str, text: str, on_delta=None) -> str:

    messages = [
        {"role": "system",
         "content": "你是课堂同声传译。把英文讲座内容翻译成简体中文，"
                    "口语化、通顺。只输出译文，不要解释、不要加引号。"},
        {"role": "user", "content": text},
    ]

    if on_delta is None:
        resp = client.chat.completions.create(
            model=model, messages=messages, temperature=0.2, stream=False)
        _check_response(resp)
        return (resp.choices[0].message.content or "").strip()

    resp = client.chat.completions.create(
        model=model, messages=messages, temperature=0.2, stream=True)
    parts: list[str] = []
    for chunk in resp:
        if not hasattr(chunk, "choices"):

            raise RuntimeError(
                f"流式响应里出现非法数据块（{type(chunk).__name__}）"
                f"—— 通常是因为 base_url 少了 /v1，请求打到了网关网页。"
                f"片段：{str(chunk)[:120]!r}")
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            parts.append(delta)
            on_delta(delta)
    return "".join(parts).strip()


# 允许重试的 HTTP 状态码。
_RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


def _is_retryable(e: BaseException) -> bool:


    code = getattr(e, "status_code", None)
    if code is None:
        return True
    return code in _RETRYABLE_STATUS


# 对可恢复故障重试，已输出部分译文时保留现有内容。
def call_with_retry(client, model: str, text: str, on_delta=None,
                    retries: int = 2, backoff_s: float = 0.6) -> str:


    attempts = max(1, retries + 1)
    last_err: Exception | None = None

    for attempt in range(attempts):
        emitted: list[str] = []

        def _emit(d: str) -> None:
            emitted.append(d)
            on_delta(d)

        try:
            return _call_once(client, model, text,
                              _emit if on_delta else None)
        except Exception as e:
            last_err = e

            if emitted:
                print(f"    ⚠️ 已吐出 {len(emitted)} 段部分译文，不再重试"
                      f"（避免重复）", file=sys.stderr, flush=True)
                raise PartialTranslationError("".join(emitted), e) from e


            if not _is_retryable(e):
                print(f"    ✗ {type(e).__name__}（HTTP "
                      f"{getattr(e, 'status_code', '?')}）重试也不会变，直接失败",
                      file=sys.stderr, flush=True)
                raise
            if attempt >= attempts - 1:
                raise
            wait = backoff_s * (2 ** attempt)
            print(f"    ↻ 第 {attempt + 1}/{attempts} 次失败，{wait:.1f}s 后重试："
                  f"{type(e).__name__}", file=sys.stderr, flush=True)
            time.sleep(wait)

    raise last_err if last_err else RuntimeError("LLM 调用失败")


# 流式翻译中断，携带已输出文本和原始异常。
class PartialTranslationError(RuntimeError):


    def __init__(self, partial: str, cause: Exception) -> None:
        super().__init__(f"中途失败，已收到 {len(partial)} 个字符的部分译文")
        self.partial = partial
        self.cause = cause


# 返回译文、部分译文或可显示的失败状态。
def translate_with_fallback(client, model: str, text: str, on_delta=None,
                            retries: int = 2) -> str:


    try:
        zh = call_with_retry(client, model, text, on_delta, retries=retries)
    except PartialTranslationError as e:


        print(f"    ✗ 中途失败（已显示半句）：{type(e.cause).__name__}: {e.cause}",
              file=sys.stderr, flush=True)


        suffix = "……（翻译中断）"
        if on_delta:
            on_delta(suffix)
        return e.partial + suffix
    except Exception as e:
        print(f"    ✗ 最终失败：{type(e).__name__}: {e}", file=sys.stderr, flush=True)
        zh = UNAVAILABLE
        if on_delta:
            on_delta(UNAVAILABLE)
        return zh


    if not zh:
        return NOISE_MARK
    return zh


DRILLS = [
    ("500",       "服务器 500（最常见）"),
    ("401",       "鉴权失败（key 错/过期）"),
    ("html",      "★ 返回 200 + HTML（base_url 少了 /v1）"),
    ("malformed", "200 + 合法 JSON，但不是 chat completion 结构"),
    ("empty",     "返回空译文（模型判定为识别噪声）"),
    ("flaky",     "前 2 次 500，第 3 次成功（测重试）"),
    ("hang",      "一直不响应（测超时）—— 会等到 timeout"),
]

SAMPLE = "Gradient descent minimizes the loss function."


def run_drills(base_url: str, model: str, timeout: float) -> None:
    print("=" * 72)
    print("故障演练：每个 mode 对应一类真实线上故障")
    print("=" * 72)
    print(f"注意观察两件事：")
    print(f"  ① 英文永远都在（非对称失败）")
    print(f"  ② 耗时 —— API 挂掉时每句最多拖多久？")
    print("=" * 72)

    for mode, desc in DRILLS:
        print(f"\n【mode={mode}】{desc}")
        print(f"  EN  {SAMPLE}")


        retries = 2 if mode in ("flaky", "500") else 0
        client = make_client(base_url, "mock", timeout=timeout,
                             max_retries=0, mode=mode)
        t0 = time.time()
        zh = translate_with_fallback(client, model, SAMPLE, retries=retries)
        dt = time.time() - t0

        print(f"  ZH  {zh}")
        print(f"      耗时 {dt:.2f}s（retries={retries}）")

    print("\n" + "=" * 72)
    print("要重点记住的两个结论：")
    print("  1. mode=html 时，如果没有 _check_response，")
    print("     你会看到『中文栏一直空白且没有任何报错』—— 最难查的一类问题。")
    print("  2. 所有 mode 下英文都完整显示了。这就是非对称失败。")
    print("=" * 72)


def run_retry_demo(base_url: str, model: str, timeout: float) -> None:

    print("=" * 72)
    print("重试规则演示：已经吐出字 → 不再重试")
    print("=" * 72)


    client = make_client(base_url, "mock", timeout=timeout,
                         max_retries=0, mode="slow")
    got: list[str] = []

    def on_delta(d: str) -> None:
        got.append(d)
        print(d, end="", flush=True)
        if len(got) == 1:

            raise ConnectionError("模拟：吐字后连接断开")

    print(f"  EN  {SAMPLE}")
    print(f"  ZH  ", end="", flush=True)
    t0 = time.time()
    zh = translate_with_fallback(client, model, SAMPLE, on_delta=on_delta, retries=2)
    print(f"\n      耗时 {time.time() - t0:.2f}s")
    print(f"\n  收到 {len(got)} 个字符后连接断开。")
    print(f"  因为已经吐过字，**没有重试** —— 避免了把已显示的文字再来一遍。")
    print(f"  最终返回值：{zh}")
    print(f"\n  ★ 注意返回值保留了已经显示出来的半句，而不是换成占位文案。")
    print(f"    如果这里返回「[API 不可用，本句未翻译]」，")
    print(f"    用户眼前的字会突然变样 —— 比留着半句更让人困惑。")


def main() -> None:
    ap = argparse.ArgumentParser(description="阶段二 step6：容错与故障演练")
    ap.add_argument("--mock", action="store_true", default=True)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--timeout", type=float, default=6.0)
    ap.add_argument("--drill", action="store_true", help="跑全部故障演练")
    ap.add_argument("--retry-demo", action="store_true", help="演示吐字后不重试")
    args = ap.parse_args()

    base_url = args.base_url or os.environ.get("LLM_BASE_URL", MOCK_BASE_URL)
    model = args.model or os.environ.get("LLM_MODEL", DEFAULT_MODEL)

    if args.drill:
        run_drills(base_url, model, args.timeout)
    elif args.retry_demo:
        run_retry_demo(base_url, model, args.timeout)
    else:
        print(__doc__)
        print("\n（加 --drill 或 --retry-demo 才会真的发请求）")


if __name__ == "__main__":
    main()
