"""Starts the relay and three fake providers on this computer and makes them fail: python evals/run_evals.py

It measures what the relay adds, not how good a model is, so the providers answer always the same.
"""

from __future__ import annotations

import asyncio
import json
import random
import socket
import statistics
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

import httpx
import uvicorn

from llm_relay.app import create_app
from llm_relay.config import NANOS, Config

DELAY = 0.05
PROMPT, COMPLETION = 20, 40


class Provider:
    """Answers in the format of OpenAI and fails when told to. Counts what it would have charged."""

    def __init__(self, seed: int):
        self.random, self.fail, self.mode = random.Random(seed), 0.0, "error"
        self.calls = self.billed = 0

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return
        while (await receive()).get("more_body"):
            pass
        self.calls += 1
        if self.random.random() < self.fail:
            if self.mode == "hang":
                self.billed += 1
                await asyncio.sleep(3)
            await self._send(send, 503, b"{}")
            return
        if self.delay:
            await asyncio.sleep(self.delay)
        self.billed += 1
        message = {"role": "assistant", "content": "ok"}
        used = {"prompt_tokens": PROMPT, "completion_tokens": COMPLETION}
        answer = {"id": "x", "choices": [{"index": 0, "message": message, "finish_reason": "stop"}], "usage": used}
        await self._send(send, 200, json.dumps(answer).encode())

    delay = DELAY

    @staticmethod
    async def _send(send, status: int, body: bytes) -> None:
        headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})


def serve(app) -> str:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.01)
    return f"http://127.0.0.1:{port}"


class Lab:
    def __init__(self, folder: str, **relay):
        self.providers = [Provider(i) for i in range(3)]
        price = {"input_price": 1.0, "output_price": 5.0, "max_output": COMPLETION, "timeout": 1.0}
        targets = {f"p{i}": {"url": f"{serve(p)}/v1", "model": "m", **price} for i, p in enumerate(self.providers)}
        self.config = Config.read(
            {
                "relay": {"database": str(Path(folder) / f"{id(self)}.db"), **relay},
                "targets": targets,
                "routes": {"one": {"targets": ["p0"]}, "three": {"targets": list(targets)}}
                | {"same": {"targets": ["p0"], "cache_seconds": 60}},
                "clients": {"web": {"daily_usd": 0.02} if relay.get("open_seconds") == 1 else {}},
            }
        )
        self.url = serve(create_app(self.config))

    async def run(self, n: int, at_once: int, url: str = "", **body) -> tuple[Counter, list[float]]:
        body = {"model": "three", "messages": [{"role": "user", "content": "hi"}]} | body
        gate, statuses, times = asyncio.Semaphore(at_once), Counter(), []
        pools = [httpx.AsyncClient(timeout=20) for _ in range(max(1, at_once // 20))]

        async def one(i: int) -> None:
            async with gate:
                start = time.perf_counter()
                r = await pools[i % len(pools)].post(f"{url or self.url}/v1/chat/completions", json=body)
                times.append((time.perf_counter() - start) * 1000)
                statuses[r.status_code] += 1

        await asyncio.gather(*(one(i) for i in range(n)))
        for http in pools:
            await http.aclose()
        return statuses, times


def main() -> int:
    ok = True
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        print("| Each provider fails | Answered, one provider | Answered, three providers | Expected with three |")
        print("| ---: | ---: | ---: | ---: |")
        for rate in (0.05, 0.2, 0.5):
            lab = Lab(folder, failures_to_open=10**9)
            for p in lab.providers:
                p.fail = rate
            one = (await_(lab.run(1000, 50, model="one")))[0][200] / 1000
            three = (await_(lab.run(1000, 50)))[0][200] / 1000
            print(f"| {rate:.0%} | {one:.1%} | {three:.1%} | {1 - rate**3:.1%} |")
            ok &= abs(three - (1 - rate**3)) < 0.04

        print("\n| First provider hangs | Half of the calls take | Calls to the broken provider |")
        print("| --- | ---: | ---: |")
        for name, failures in (("Without the breaker", 10**9), ("With the breaker", 3)):
            lab = Lab(folder, failures_to_open=failures, open_seconds=60)
            lab.providers[0].fail, lab.providers[0].mode = 1.0, "hang"
            statuses, times = await_(lab.run(100, 5))
            print(f"| {name} | {statistics.median(times):.0f} ms | {lab.providers[0].calls} of 100 |")
            ok &= statuses[200] == 100
        ok &= lab.providers[0].calls <= 10

        lab = Lab(folder, open_seconds=1)
        statuses, _ = await_(lab.run(1000, 200, model="one"))
        price = lab.config.targets["p0"].cost(PROMPT, COMPLETION) / NANOS
        billed = lab.providers[0].billed * price
        print(f"\nBudget of $0.0200, 1,000 calls, 200 at once: ${billed:.4f} billed, {statuses[429]} calls refused.")
        ok &= 0 < billed <= 0.02 and statuses[200] + statuses[429] == 1000

        lab = Lab(folder)
        statuses, _ = await_(lab.run(200, 200, model="same", temperature=0))
        print(f"200 equal calls at once: {lab.providers[0].calls} reached the provider, {statuses[200]} answered.")
        ok &= lab.providers[0].calls == 1 and statuses[200] == 200

        lab = Lab(folder)
        lab.providers[0].delay = 0
        direct = lab.config.targets["p0"].url.removesuffix("/v1")
        await_(lab.run(50, 1, model="one"))
        _, base = await_(lab.run(500, 1, url=direct))
        _, through = await_(lab.run(500, 1, model="one"))
        _, cached = await_(lab.run(500, 1, model="same", temperature=0))
        b, t, c = (statistics.median(x) for x in (base, through, cached))
        print(f"\nThe relay adds {t - b:.1f} ms to each call ({b:.1f} ms direct, {t:.1f} ms through it).")
        print(f"From the cache it takes {c:.1f} ms.")
        start = time.perf_counter()
        statuses, _ = await_(lab.run(2000, 100, model="one"))
        print(f"With 100 calls at once it handles {2000 / (time.perf_counter() - start):.0f} per second.")
        ok &= statuses[200] == 2000
    return 0 if ok else 1


def await_(work):
    return asyncio.run(work)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
