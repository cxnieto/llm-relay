"""Fills the panel with calls to fake providers, to see it without paying: python evals/demo.py"""

from __future__ import annotations

import asyncio
import random
import tempfile
import time
from pathlib import Path

from run_evals import Provider, serve

from llm_relay.app import create_app
from llm_relay.config import Config
from llm_relay.relay import Problem, Relay
from llm_relay.store import Store


def main() -> None:
    fakes = {name: Provider(i) for i, name in enumerate(("local", "cloud-small", "cloud-big"))}
    prices = {"local": (0, 0), "cloud-small": (0.15, 0.6), "cloud-big": (2.5, 10)}
    targets = {
        name: {"url": f"{serve(p)}/v1", "model": name, "input_price": prices[name][0], "output_price": prices[name][1]}
        for name, p in fakes.items()
    }
    fakes["local"].fail, fakes["cloud-small"].fail = 0.18, 0.04
    routes = {
        "chat": {"targets": list(targets)},
        "classify": {"targets": ["cloud-small", "cloud-big"], "cache_seconds": 86400},
        "write": {"targets": ["cloud-big", "cloud-small"]},
    }
    clients = {"website": {"daily_usd": 0.08}, "assistant": {"daily_usd": 0.5}, "tests": {"daily_usd": 0.012}}
    config = Config.read({"targets": targets, "routes": routes, "clients": clients})
    clock = [time.time()]
    store = Store(str(Path(tempfile.mkdtemp()) / "demo.db"), now=lambda: clock[0])
    relay, rng, real = Relay(config, store), random.Random(4), time.time()

    async def fill() -> None:
        for step in range(420):
            hour = 23 * (1 - step / 420)
            clock[0] = real - hour * 3600
            fakes["local"].fail = 0.9 if 7 < hour < 9 else 0.1
            route = rng.choices(list(routes), (5, 3, 1))[0]
            body = {"model": route, "messages": [{"role": "user", "content": f"question {rng.randrange(25)}"}]}
            for b in relay.breakers.values():
                b.until = 0
            try:
                await relay.complete(
                    config.clients[rng.choices(list(clients), (4, 5, 1))[0]], body | {"temperature": 0}
                )
            except Problem:
                pass
        clock[0] = real
        for http in relay.pools:
            await http.aclose()

    asyncio.run(fill())
    print(f"{serve(create_app(config, Relay(config, store)))} (Ctrl+C to stop)", flush=True)
    while True:
        time.sleep(60)


if __name__ == "__main__":
    main()
