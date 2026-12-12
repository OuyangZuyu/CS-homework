"""验收 stage3_web.py（浏览器字幕界面）。

    python -X utf8 verify_web.py            # 演示模式：协议/顺序/回放/双客户端/笔记（约 30 秒）
    python -X utf8 verify_web.py --live     # 再加全链路：WAV + mock 网关 + small.en（约 40 秒）

--demo 只起假数据生产者，不加载模型；--live 会真的加载 Whisper 模型、启动
mock_server，用 项目资料/demo/lecture.wav 走完识别→翻译→广播，验证「接上真实流水线」。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import websockets

from project_paths import DEMO_WAV

ROOT = Path(__file__).parent
PY = sys.executable


# ==========================================================================
# 小工具
# ==========================================================================

def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(port: int, path: str, timeout: float = 2.0) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_health(port: int, timeout: float = 60.0) -> dict:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            return http_json(port, "/api/health")
        except Exception as e:
            last = e
            time.sleep(0.2)
    raise SystemExit(f"❌ 服务没起来（端口 {port}）：{last}")


def spawn(cmd: list, name: str) -> subprocess.Popen:
    print(f"  启动 {name} …", flush=True)
    return subprocess.Popen([str(c) for c in cmd], cwd=str(ROOT),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def kill(proc: subprocess.Popen) -> None:
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def check(ok: bool, msg: str, failures: list) -> None:
    print(("  ✅ " if ok else "  ❌ ") + msg, flush=True)
    if not ok:
        failures.append(msg)


def ws_url(port: int) -> str:
    return f"ws://127.0.0.1:{port}/ws"


async def recv_events(ws, seconds: float, until=None) -> list:
    events = []
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=max(0.05, deadline - time.time()))
        except asyncio.TimeoutError:
            break
        ev = json.loads(raw)
        events.append(ev)
        if until and until(events):
            break
    return events


def order_checks(events: list, failures: list, label: str) -> None:
    """final_en 必须先于同一句的 zh_delta；final_zh 必须能配到 final_en。"""
    en_events = [(i, e["en"]) for i, e in enumerate(events) if e["event"] == "final_en"]
    delta_events = [(i, e["en"]) for i, e in enumerate(events) if e["event"] == "zh_delta"]
    zh_events = [(i, e["en"], e.get("zh", "")) for i, e in enumerate(events)
                 if e["event"] == "final_zh"]

    ok = True
    for i, en in delta_events:
        if not any(ei < i and een == en for ei, een in en_events):
            ok = False
            break
    check(ok, f"{label}：每个 zh_delta 之前都有同一句 final_en", failures)

    ok = bool(zh_events) and all(
        any(ei < i and een == en for ei, een in en_events) for i, en, _ in zh_events)
    check(ok, f"{label}：每个 final_zh 都能配到同一句 final_en", failures)

    check(all(zh.strip() for _, _, zh in zh_events),
          f"{label}：final_zh 的译文都不为空", failures)


# ==========================================================================
# 演示模式
# ==========================================================================

async def demo_checks(failures: list) -> None:
    print("\n[1/2] 演示模式：协议 / 顺序 / 回放 / 双客户端 / 笔记")
    port = free_port()
    proc = spawn([PY, "-X", "utf8", "stage3_web.py", "--demo", "--interval", "0.6",
                  "--port", str(port)], "stage3_web.py --demo")
    try:
        health = wait_health(port)
        check(health.get("state") == "demo", "health.state == demo", failures)
        check(health.get("capture") is None,
              "演示模式 capture 为 None（前端据此隐藏诊断条）", failures)

        # 1) 握手 → stop → start → 收一轮事件
        async with websockets.connect(ws_url(port)) as ws:
            first = json.loads(await asyncio.wait_for(ws.recv(), 5))
            check(first.get("event") == "status" and "ts" not in first,
                  "握手是一条不带 ts 的 status", failures)
            await ws.send("stop")
            await asyncio.sleep(1.0)
            await ws.send("start")
            events = await recv_events(
                ws, 14, until=lambda evs: sum(e["event"] == "final_zh" for e in evs) >= 2)
            await ws.send("stop")
            await asyncio.sleep(0.8)

        counts = {}
        for e in events:
            counts[e["event"]] = counts.get(e["event"], 0) + 1
        print(f"    收到事件：{counts}")

        check(counts.get("final_en", 0) >= 2,
              f"至少 2 句 final_en（实际 {counts.get('final_en', 0)}）", failures)
        check(counts.get("zh_delta", 0) >= 2,
              f"至少 2 条 zh_delta（实际 {counts.get('zh_delta', 0)}）", failures)
        check(counts.get("final_zh", 0) >= 2,
              f"至少 2 句 final_zh（实际 {counts.get('final_zh', 0)}）", failures)
        order_checks(events, failures, "演示")

        # 2) 回放：新连接只重放定稿事件，不重放 partial / zh_delta
        async with websockets.connect(ws_url(port)) as ws2:
            first2 = json.loads(await asyncio.wait_for(ws2.recv(), 5))
            check(first2.get("event") == "status" and "ts" not in first2,
                  "新连接握手是 status 且不带 ts", failures)
            replay = await recv_events(ws2, 2.0)
        kinds = {e["event"] for e in replay}
        print(f"    回放事件：{sorted(kinds)}，共 {len(replay)} 条")
        check("final_en" in kinds and "final_zh" in kinds,
              "回放包含 final_en 与 final_zh", failures)
        check("partial" not in kinds and "zh_delta" not in kinds,
              "回放不含 partial / zh_delta", failures)
        check(len(replay) > 0 and all("ts" in e for e in replay),
              "回放的每条事件都带 ts", failures)

        # 3) 双客户端：一次 start，两边都收到
        async def watch(ws, seconds: float) -> list:
            return await recv_events(
                ws, seconds, until=lambda evs: sum(e["event"] == "finished" for e in evs) >= 1)

        async with websockets.connect(ws_url(port)) as wa, \
                   websockets.connect(ws_url(port)) as wb:
            await wa.recv()
            await wb.recv()
            await wa.send("stop")
            await asyncio.sleep(1.0)
            await wa.send("start")
            started = time.time()
            ev_a, ev_b = await asyncio.gather(watch(wa, 8.0), watch(wb, 8.0))
            await wa.send("stop")

        shared = 0
        for name, evs in (("A", ev_a), ("B", ev_b)):
            # 只看本轮 start 之后的事件；握手回放不算广播。
            live = [e for e in evs if e.get("ts", 0) >= started]
            n_en = sum(1 for e in live if e["event"] == "final_en")
            n_zh = sum(1 for e in live if e["event"] == "final_zh")
            shared = n_en if name == "A" else shared
            check(n_en >= 1 and n_zh >= 1,
                  f"客户端 {name} 实时收到 final_en/final_zh（{n_en}/{n_zh}）", failures)

        # 4) 笔记与健康检查
        summary = http_json(port, "/api/summary").get("summary", "")
        check("# 课堂笔记" in summary and "attention" in summary.lower(),
              "GET /api/summary 生成 markdown 课堂笔记", failures)
        await asyncio.sleep(0.5)
        health = http_json(port, "/api/health")
        check(health.get("history", 0) > 0, "health.history 有定稿记录", failures)
        check(isinstance(health.get("clients"), int) and health["clients"] == 0,
              "连接关闭后 clients 归零", failures)
    finally:
        kill(proc)


# ==========================================================================
# 全链路（真实识别 + 真实翻译到 mock 网关）
# ==========================================================================

async def wait_capture(port: int, timeout: float = 40.0) -> dict:
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        health = await asyncio.to_thread(http_json, port, "/api/health")
        cap = health.get("capture") or {}
        last = cap
        if cap.get("chunks", 0) > 0:
            return cap
        await asyncio.sleep(0.3)
    return last


async def live_checks(failures: list) -> None:
    print("\n[2/2] 全链路：WAV → 断句 → Whisper → 翻译 → WebSocket")
    mock_port = free_port()
    web_port = free_port()
    mock = spawn([PY, "-X", "utf8", "mock_server.py", "--port", str(mock_port)],
                 "mock_server.py")
    web = spawn([PY, "-X", "utf8", "stage3_web.py", "--wav", DEMO_WAV,
                 "--mock", "--base-url", f"http://127.0.0.1:{mock_port}/v1",
                 "--speed", "3", "--no-log", "--port", str(web_port)],
                f"stage3_web.py --wav {DEMO_WAV.name}")
    try:
        health = wait_health(web_port, 90)
        check(health.get("state") == "live", "health.state == live", failures)

        async with websockets.connect(ws_url(web_port)) as ws:
            first = json.loads(await asyncio.wait_for(ws.recv(), 5))
            check(first.get("event") == "status", "live 握手正常", failures)
            await ws.send("start")

            capture = await wait_capture(web_port)
            print(f"    诊断数据：{ {k: capture.get(k) for k in ('input', 'chunks', 'seconds', 'segments', 'peak_dbfs')} }")
            check(capture.get("input") == "file" and capture.get("chunks", 0) > 0,
                  "运行中 capture 有音频统计（input=file, chunks>0）", failures)

            events = await recv_events(
                ws, 150, until=lambda evs: sum(e["event"] == "final_zh" for e in evs) >= 2)

        counts = {}
        for e in events:
            counts[e["event"]] = counts.get(e["event"], 0) + 1
        print(f"    收到事件：{counts}")

        check(counts.get("final_en", 0) >= 1,
              f"真实识别出至少 1 句英文（实际 {counts.get('final_en', 0)}）", failures)
        check(counts.get("zh_delta", 0) >= 1,
              f"译文是流式推送的（zh_delta {counts.get('zh_delta', 0)} 条）", failures)
        check(counts.get("final_zh", 0) >= 1,
              f"至少 1 句定稿译文（实际 {counts.get('final_zh', 0)}）", failures)
        order_checks(events, failures, "全链路")

        zh_texts = [e.get("zh", "") for e in events if e["event"] == "final_zh"]
        check(all(t.startswith("【模拟译文】") for t in zh_texts),
              "译文来自 mock 网关（【模拟译文】前缀），说明真走了 HTTP 流式",
              failures)
        check(not any("API 不可用" in t or "识别不清" in t for t in zh_texts),
              "没有落到兜底文案", failures)

        health = await asyncio.to_thread(http_json, web_port, "/api/health")
        check(health.get("history", 0) >= 1, "health.history 记下了定稿句子", failures)
        statuses = [e.get("state") for e in events if e["event"] == "status"]
        check("error" not in statuses and "load_failed" not in statuses,
              f"状态里没有 error/load_failed（看到 {statuses}）", failures)
    finally:
        kill(web)
        kill(mock)


# ==========================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="验收 stage3_web.py")
    ap.add_argument("--live", action="store_true", help="追加真实模型 + mock 网关的全链路")
    args = ap.parse_args()

    failures: list = []
    asyncio.run(demo_checks(failures))
    if args.live:
        asyncio.run(live_checks(failures))

    print("\n" + "=" * 60)
    if failures:
        print(f"❌ 未通过 {len(failures)} 项：")
        for f in failures:
            print(f"   - {f}")
        raise SystemExit(1)
    print("✅ 全部通过")


if __name__ == "__main__":
    main()
