"""装完自检：一条命令验证这份代码在本机是否真的跑通了。

检查的是**链路**而不是单元测试：服务活着 → 后端装配是否符合预期 →
能登录 → 能对话 → 历史读得回 → trace 落得下。任何一步失败都会指出是哪一步。

用法::

    python scripts/smoke_test.py                      # 默认 http://127.0.0.1:8000
    python scripts/smoke_test.py --base-url http://127.0.0.1:8080
    python scripts/smoke_test.py --student-id 20260312 --password hunter2x

退出码：0 全通，1 有失败项。适合放进 CI 或部署后的健康检查。
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import httpx

OK = "PASS"
BAD = "FAIL"
WARN = "WARN"


def _line(status: str, name: str, detail: str = "") -> None:
    print(f"  [{status}] {name}" + (f" —— {detail}" if detail else ""))


def check_health(client: httpx.Client) -> tuple[bool, dict[str, Any]]:
    response = client.get("/health")
    if response.status_code != 200:
        _line(BAD, "服务存活", f"HTTP {response.status_code}")
        return False, {}
    data = response.json()
    model = f"{data.get('model_provider', '?')}/{data.get('model_name', '?')}"
    _line(OK, "服务存活", f"model={model} status={data.get('status', '?')}")
    return True, data


def check_meta(client: httpx.Client) -> bool:
    """后端装配是否如预期；降级不判失败，但要明确提示。"""
    response = client.get("/api/meta")
    if response.status_code != 200:
        _line(BAD, "运行时状态", f"HTTP {response.status_code}")
        return False
    runtime = (response.json() or {}).get("runtime") or {}

    degraded: list[str] = []
    for item in runtime.get("model") or []:
        purpose = item.get("purpose", "?")
        backend = item.get("backend", "?")
        reason = item.get("fallback_reason")
        if reason:
            degraded.append(f"模型[{purpose}] 降级：{reason}")
        _line(OK, f"模型[{purpose}]", f"{backend} / {item.get('model', '?')}")
        if item.get("circuit_breaker_open"):
            degraded.append(f"模型[{purpose}] 已熔断（真实模型失败过）")

    for name, info in (runtime.get("storage") or {}).items():
        backend = (info or {}).get("backend", "?")
        _line(OK, f"存储[{name}]", backend)
        if backend == "memory" and name in {"short_term", "profile"}:
            degraded.append(f"存储[{name}] 在进程内：重启即丢，仅适合本地试跑")

    vector = runtime.get("vector") or {}
    _line(OK, "向量", f"store={vector.get('store')} embedder={vector.get('embedder')} cards={vector.get('cards')}")

    if degraded:
        print("  —— 以下是降级提示，不影响跑通，但会影响\"记得住\":")
        for text in degraded:
            _line(WARN, text)
    return True


def check_login(client: httpx.Client, student_id: str, password: str) -> str | None:
    response = client.post(
        "/api/auth/login",
        json={"student_id": student_id, "password": password, "name": "自检"},
    )
    if response.status_code != 200:
        _line(BAD, "登录", f"HTTP {response.status_code} {response.text[:120]}")
        return None
    data = response.json()
    _line(OK, "登录", f"student_id={data.get('student_id')} 新建={'是' if data.get('created') else '否'}")
    return data.get("token")


def check_chat(client: httpx.Client, token: str, student_id: str, session_id: str) -> tuple[bool, str]:
    started = time.perf_counter()
    response = client.post(
        "/api/chat/sync",
        json={"session_id": session_id, "student_id": student_id, "text": "最近有点累，作业总写不完"},
        headers={"Authorization": f"Bearer {token}"},
        timeout=180,
    )
    elapsed = time.perf_counter() - started
    if response.status_code != 200:
        _line(BAD, "对话", f"HTTP {response.status_code} {response.text[:160]}")
        return False, ""

    data = response.json()
    reply = (data.get("reply") or "").strip()
    if not reply:
        _line(BAD, "对话", "回复为空")
        return False, ""

    risk = data.get("risk_level")
    _line(OK, "对话", f"{elapsed:.1f}s route={data.get('route')} risk={risk} trace={str(data.get('trace_id'))[:18]}…")
    print(f"        回复：{reply[:70]}{'…' if len(reply) > 70 else ''}")
    # risk_level 是档位名（none/low/medium/high），不是数字，别直接 int()
    if str(risk).lower() in {"medium", "high", "2", "3"}:
        _line(WARN, "本轮被判为需关注及以上", "自检话术理应走常规流程，若稳定出现请检查风险阈值")
    return True, str(data.get("trace_id") or "")


def check_history(client: httpx.Client, token: str, session_id: str) -> bool:
    response = client.get(
        f"/api/session/{session_id}/history",
        headers={"Authorization": f"Bearer {token}"},
    )
    if response.status_code != 200:
        _line(BAD, "会话历史", f"HTTP {response.status_code}")
        return False
    count = (response.json() or {}).get("count", 0)
    if count < 2:
        _line(BAD, "会话历史", f"只回读到 {count} 条，应至少 2 条（一问一答）")
        return False
    _line(OK, "会话历史", f"{count} 条")
    return True


def check_trace(client: httpx.Client, trace_id: str) -> bool:
    if not trace_id:
        _line(WARN, "工具调用轨迹", "本轮没有 trace id，跳过")
        return True
    response = client.get(f"/api/trace/{trace_id}")
    if response.status_code != 200:
        _line(BAD, "工具调用轨迹", f"HTTP {response.status_code}")
        return False
    payload = response.json() or {}
    steps = payload.get("logs") or payload.get("steps") or []
    names = [str(s.get("tool_name") or s.get("name")) for s in steps][:6]
    _line(OK, "工具调用轨迹", f"{len(steps)} 步：{', '.join(names)}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="端到端自检")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--student-id", default="smoke-test", help="自检用学号，会自动建号")
    parser.add_argument("--password", default="smoke-pass-1")
    args = parser.parse_args()

    session_id = f"smoke-{int(time.time())}"
    print(f"\n自检目标：{args.base_url}（学号 {args.student_id} / 会话 {session_id}）\n")

    results: list[bool] = []
    with httpx.Client(base_url=args.base_url, timeout=30) as client:
        alive, _ = check_health(client)
        results.append(alive)
        if not alive:
            print("\n服务没起来：先执行 `python run.py`，再跑本脚本。")
            return 1

        results.append(check_meta(client))

        token = check_login(client, args.student_id, args.password)
        results.append(token is not None)
        if token:
            ok, trace_id = check_chat(client, token, args.student_id, session_id)
            results.append(ok)
            if ok:
                results.append(check_history(client, token, session_id))
                results.append(check_trace(client, trace_id))

    passed = sum(1 for r in results if r)
    total = len(results)
    print(f"\n结果：{passed}/{total} 通过")
    if passed != total:
        print("有失败项，先看上面的 FAIL 行；排障口径见 README「排障」一节。")
        return 1
    print("全链路通。浏览器打开同一地址即可开始对话。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
