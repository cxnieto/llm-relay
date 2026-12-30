"""The configuration is a TOML file. Keys never go in it, only the names of the variables that hold them."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

NANOS = 1_000_000_000


@dataclass(frozen=True)
class Target:
    """One model of one provider. Prices are in dollars per million tokens."""

    name: str
    url: str
    model: str
    key_env: str = ""
    input_price: float = 0.0
    output_price: float = 0.0
    max_output: int = 1024
    timeout: float = 60.0
    limit_field: str = "max_tokens"  # the reasoning models of OpenAI only take max_completion_tokens

    def cost(self, prompt: int, completion: int) -> int:
        """In billionths of a dollar: whole numbers, so adding up a million calls loses nothing."""
        return prompt * round(self.input_price * 1000) + completion * round(self.output_price * 1000)

    @property
    def headers(self) -> dict[str, str]:
        key = os.environ.get(self.key_env, "") if self.key_env else ""
        return {"Authorization": f"Bearer {key}"} if key else {}


@dataclass(frozen=True)
class Route:
    name: str
    targets: tuple[Target, ...]
    cache_seconds: float = 0


@dataclass(frozen=True)
class Client:
    name: str
    key_env: str = ""
    daily_nanos: int | None = None


@dataclass(frozen=True)
class Config:
    routes: dict[str, Route]
    clients: dict[str, Client]
    admin_key_env: str = ""
    failures_to_open: int = 3
    open_seconds: float = 30.0
    database: str = "relay.db"
    targets: dict[str, Target] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> Config:
        return cls.read(tomllib.loads(Path(path).read_text("utf-8")))

    @classmethod
    def read(cls, raw: dict) -> Config:
        targets = {name: Target(name=name, **t) for name, t in raw.get("targets", {}).items()}
        for t in targets.values():
            if not t.url.startswith(("http://", "https://")):
                raise ValueError(f"target {t.name}: the url has to start with http:// or https://")
            if t.limit_field not in ("max_tokens", "max_completion_tokens"):
                raise ValueError(f"target {t.name}: limit_field has to be max_tokens or max_completion_tokens")
        routes = {}
        for name, r in raw.get("routes", {}).items():
            missing = [t for t in r["targets"] if t not in targets]
            if missing or not r["targets"]:
                raise ValueError(f"route {name}: unknown targets {missing}" if missing else f"route {name}: no targets")
            routes[name] = Route(name, tuple(targets[t] for t in r["targets"]), r.get("cache_seconds", 0))
        if not routes:
            raise ValueError("there are no routes")
        clients = {}
        for name, c in raw.get("clients", {}).items():
            limit = c.get("daily_usd")
            clients[name] = Client(name, c.get("key_env", ""), None if limit is None else round(limit * NANOS))
        settings = raw.get("relay", {})
        return cls(routes, clients or {"local": Client("local")}, targets=targets, **settings)
