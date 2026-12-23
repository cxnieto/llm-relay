"""What happens to a request: check it, look in the cache, reserve the money, try the providers in order, settle."""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import httpx

from .breaker import Breaker
from .config import Client, Config, Route, Target
from .store import Store

CALLER_IS_WRONG = frozenset({400, 413, 422})


class Problem(Exception):
    def __init__(self, status: int, message: str, kind: str, retry_after: float | None = None):
        super().__init__(message)
        self.status, self.message, self.kind, self.retry_after = status, message, kind, retry_after


class Failed(Exception):
    """This provider did not answer. `nanos` is what it may have charged anyway."""

    def __init__(self, reason: str, nanos: int = 0):
        super().__init__(reason)
        self.reason, self.nanos = reason, nanos


@dataclass
class Call:
    client: Client
    route: Route
    body: dict
    started: float = field(default_factory=time.perf_counter)
    attempts: list[dict] = field(default_factory=list)
    target: str = ""
    source: str = "provider"
    prompt: int = 0
    completion: int = 0
    nanos: int = 0
    saved: int = 0
    day: str = ""
    reserved: int = 0

    @property
    def headers(self) -> dict[str, str]:
        return {
            "x-relay-target": self.target,
            "x-relay-source": self.source,
            "x-relay-attempts": str(len(self.attempts)),
            "x-relay-cost-usd": f"{self.nanos / 1e9:.9f}",
        }


def check(body: object) -> dict:
    def positive(name: str) -> bool:
        v = body.get(name)
        return v is None or (isinstance(v, int) and not isinstance(v, bool) and v > 0)

    if not isinstance(body, dict):
        raise Problem(400, "the body has to be a JSON object", "invalid_request")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
        raise Problem(400, "messages has to be a list with at least one message", "invalid_request")
    for name in ("max_tokens", "max_completion_tokens", "n"):
        if not positive(name):
            raise Problem(400, f"{name} has to be a whole number above zero", "invalid_request")
    return body


def limits(target: Target, body: dict) -> tuple[int, int]:
    """The most tokens a call can use. A token is at least one byte, so the bytes are a safe limit for the prompt."""
    asked = body.get("max_completion_tokens") or body.get("max_tokens") or target.max_output
    prompt = len(json.dumps({k: body[k] for k in ("messages", "tools", "response_format") if k in body}).encode())
    return prompt, min(asked, target.max_output) * (body.get("n") or 1)


def worst(target: Target, body: dict) -> int:
    return target.cost(*limits(target, body))


def cache_key(route: Route, body: dict) -> str | None:
    """Only answers to temperature 0 are kept: with any other, asking again is asking for something different."""
    if not route.cache_seconds or body.get("temperature") != 0:
        return None
    same = {k: v for k, v in body.items() if k not in ("stream", "stream_options", "user")}
    return hashlib.sha256(json.dumps([route.name, same], sort_keys=True).encode()).hexdigest()


def usage(found: object, target: Target, body: dict, text_bytes: int) -> tuple[int, int]:
    """What the provider says it used or, if it does not say, the most it can have been."""
    if isinstance(found, dict):
        prompt, completion = found.get("prompt_tokens"), found.get("completion_tokens")
        if isinstance(prompt, int) and isinstance(completion, int) and prompt >= 0 and completion >= 0:
            return prompt, completion
    prompt, completion = limits(target, body)
    return prompt, min(completion, text_bytes)


class Relay:
    """Uses many small pools: httpx looks at every connection of a pool for each call, so a big one is slow."""

    def __init__(self, config: Config, store: Store | None = None, http: httpx.AsyncClient | None = None):
        self.config = config
        self.store = store or Store(config.database)
        self.pools = [http] if http else [httpx.AsyncClient(limits=httpx.Limits(max_connections=20)) for _ in range(20)]
        self._turns = itertools.cycle(self.pools)
        self.breakers = {name: Breaker(config.failures_to_open, config.open_seconds) for name in config.targets}
        self._running: dict[str, asyncio.Future] = {}

    async def complete(self, client: Client, body: dict) -> tuple[dict, Call]:
        call = self._start(client, body)
        key = cache_key(call.route, body)
        if key is None:
            return await self._paid(call), call
        if answer := self._from_cache(call, key):
            return answer, call
        if key in self._running:
            return await self._share(call, self._running[key]), call
        self._running[key] = done = asyncio.get_running_loop().create_future()
        try:
            answer = await self._paid(call)
            self.store.keep(key, answer, call.nanos, call.route.cache_seconds)
            done.set_result((answer, call.nanos))
            return answer, call
        except BaseException as e:
            stopped = Problem(503, "the call that was doing this work was cancelled, try again", "cancelled", 0)
            done.set_exception(e if isinstance(e, Problem) else stopped)
            done.exception()
            raise
        finally:
            del self._running[key]

    async def _share(self, call: Call, done: asyncio.Future) -> dict:
        """The same question is already on its way: wait for that answer in place of paying for another."""
        call.source = "shared"
        try:
            answer, call.saved = await asyncio.shield(done)
        except Problem as e:
            self._log(call, e.status)
            raise
        self._log(call, 200)
        return answer

    def _start(self, client: Client, body: dict) -> Call:
        body = check(body)
        route = self.config.routes.get(body.get("model")) if isinstance(body.get("model"), str) else None
        if route is None:
            known = ", ".join(self.config.routes)
            raise Problem(404, f"there is no route with that name, the routes are: {known}", "unknown_model")
        return Call(client, route, body)

    def _from_cache(self, call: Call, key: str | None) -> dict | None:
        found = self.store.cached(key) if key else None
        if found is None:
            return None
        answer, call.saved = found
        call.source = "cache"
        self._log(call, 200)
        return answer

    def _reserve(self, call: Call) -> None:
        call.reserved = max(worst(t, call.body) for t in call.route.targets)
        limit = call.client.daily_nanos
        day = self.store.reserve(call.client.name, call.reserved, limit)
        if day is None:
            call.reserved = 0
            left = (limit - self.store.spent(call.client.name)) / 1e9
            self._log(call, 429)
            raise Problem(429, f"this call could go over the daily budget, ${left:.6f} left", "budget_exceeded")
        call.day = day

    def _covers(self, call: Call, target: Target) -> bool:
        """A provider that did not answer may have charged, so the next one can need more than was reserved."""
        extra = call.nanos + worst(target, call.body) - call.reserved
        if extra <= 0:
            return True
        if self.store.reserve(call.client.name, extra, call.client.daily_nanos, call.day) is None:
            return False
        call.reserved += extra
        return True

    def _settle(self, call: Call, status: int) -> None:
        self.store.settle(call.client.name, call.day, call.reserved, call.nanos)
        self._log(call, status)

    def _log(self, call: Call, status: int) -> None:
        self.store.log(
            client=call.client.name,
            route=call.route.name,
            target=call.target,
            status=status,
            source=call.source,
            ms=(time.perf_counter() - call.started) * 1000,
            prompt=call.prompt,
            completion=call.completion,
            nanos=call.nanos,
            saved=call.saved,
            attempts=call.attempts,
        )

    async def _paid(self, call: Call) -> dict:
        self._reserve(call)
        status = 499
        try:
            answer = await self._first_good(call, self._ask)
            status = 200
            return answer
        except Problem as e:
            status = e.status
            raise
        finally:
            self._settle(call, status)

    async def _first_good(self, call: Call, ask):
        for target in call.route.targets:
            breaker = self.breakers[target.name]
            if not breaker.allows():
                continue
            if not self._covers(call, target):
                breaker.unknown()
                call.attempts.append({"target": target.name, "result": "over the budget", "ms": 0})
                continue
            start = time.perf_counter()
            result = "cancelled"
            try:
                answer = await ask(call, target)
                breaker.good()
                call.target, result = target.name, "ok"
                return answer
            except Failed as e:
                breaker.bad()
                call.nanos += e.nanos
                result = e.reason
            except Problem:
                breaker.good()
                result = "rejected"
                raise
            finally:
                if result == "cancelled":
                    breaker.unknown()
                    call.nanos += worst(target, call.body)
                ms = round((time.perf_counter() - start) * 1000, 1)
                call.attempts.append({"target": target.name, "result": result, "ms": ms})
        if call.attempts:
            tried = "; ".join(f"{a['target']}: {a['result']}" for a in call.attempts)
            raise Problem(502, f"no provider answered ({tried})", "providers_failed")
        waits = [b.until - b.now() for b in (self.breakers[t.name] for t in call.route.targets)]
        raise Problem(
            503, "all the providers of this route are failing, try later", "providers_down", max(1, min(waits))
        )

    def _request(self, http: httpx.AsyncClient, call: Call, target: Target, stream: bool) -> httpx.Request:
        body = {k: v for k, v in call.body.items() if k not in ("max_completion_tokens", "stream", "stream_options")}
        per_answer = limits(target, call.body)[1] // (call.body.get("n") or 1)
        body |= {"model": target.model, "max_tokens": per_answer, "stream": stream}
        if stream:
            body["stream_options"] = {"include_usage": True}
        url = f"{target.url.rstrip('/')}/chat/completions"
        return http.build_request("POST", url, json=body, headers=target.headers, timeout=target.timeout)

    async def _send(self, call: Call, target: Target, stream: bool) -> httpx.Response:
        http = next(self._turns)
        try:
            response = await http.send(self._request(http, call, target, stream), stream=stream)
        except httpx.ConnectError as e:
            raise Failed("no connection") from e
        except httpx.TimeoutException as e:
            nothing_sent = isinstance(e, httpx.ConnectTimeout | httpx.PoolTimeout)
            raise Failed("timeout", 0 if nothing_sent else worst(target, call.body)) from e
        except httpx.HTTPError as e:
            raise Failed("connection lost", worst(target, call.body)) from e
        if response.status_code == 200:
            return response
        if stream:
            await response.aread()
            await response.aclose()
        if response.status_code in CALLER_IS_WRONG:
            raise Problem(response.status_code, f"{target.name}: {response.text[:500]}", "invalid_request")
        raise Failed(f"status {response.status_code}")

    async def _ask(self, call: Call, target: Target) -> dict:
        response = await self._send(call, target, stream=False)
        try:
            answer = response.json()
            answer["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise Failed("not a chat answer", worst(target, call.body)) from e
        call.prompt, call.completion = usage(answer.get("usage"), target, call.body, len(response.content))
        call.nanos += target.cost(call.prompt, call.completion)
        return answer | {"model": call.route.name}

    async def stream(self, client: Client, body: dict) -> tuple[AsyncIterator[bytes], Call]:
        """Changes provider only before the first piece. After that, the client already has part of an answer."""
        call = self._start(client, body)
        if answer := self._from_cache(call, cache_key(call.route, body)):
            return self._replay(answer), call
        self._reserve(call)
        try:
            response, pieces, first = await self._first_good(call, self._open)
        except BaseException as e:
            self._settle(call, e.status if isinstance(e, Problem) else 499)
            raise
        return self._pass(call, response, pieces, first), call

    async def _open(self, call: Call, target: Target) -> tuple[httpx.Response, AsyncIterator[str], str]:
        response = await self._send(call, target, stream=True)
        pieces = response.aiter_lines()
        try:
            async for line in pieces:
                if line.startswith("data:") and line[5:].strip() != "[DONE]":
                    return response, pieces, line
        except httpx.HTTPError as e:
            await response.aclose()
            raise Failed("connection lost", worst(target, call.body)) from e
        except BaseException:
            await response.aclose()
            raise
        await response.aclose()
        raise Failed("empty answer")

    async def _pass(self, call: Call, response, pieces, first: str) -> AsyncIterator[bytes]:
        target = self.config.targets[call.target]
        found, size, status = None, 0, 499
        try:
            line = first
            while True:
                if line.startswith("data:"):
                    size += len(line)
                    try:
                        found = json.loads(line[5:]).get("usage") or found
                    except (ValueError, AttributeError):
                        pass
                    yield f"{line}\n\n".encode()
                try:
                    line = await anext(pieces)
                except StopAsyncIteration:
                    status = 200
                    return
        except httpx.HTTPError:
            status = 502
            self.breakers[target.name].bad()
            call.attempts[-1]["result"] = "cut in the middle"
            error = {"error": {"message": f"{target.name} stopped in the middle", "type": "provider_cut"}}
            yield f"data: {json.dumps(error)}\n\n".encode()
        finally:
            call.prompt, call.completion = usage(found, target, call.body, size)
            call.nanos += target.cost(call.prompt, call.completion)
            self._settle(call, status)
            await response.aclose()

    @staticmethod
    async def _replay(answer: dict) -> AsyncIterator[bytes]:
        choices = [
            {"index": c.get("index", 0), "delta": c["message"], "finish_reason": c.get("finish_reason")}
            for c in answer["choices"]
        ]
        chunk = answer | {"object": "chat.completion.chunk", "choices": choices}
        yield f"data: {json.dumps(chunk)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    async def close(self) -> None:
        for http in self.pools:
            await http.aclose()
        self.store.close()
