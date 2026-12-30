import asyncio
import json
import threading

import httpx
import pytest
from fastapi.testclient import TestClient

from llm_relay.app import create_app
from llm_relay.breaker import Breaker
from llm_relay.config import Config
from llm_relay.relay import Problem, Relay, worst
from llm_relay.store import Store

RAW = {
    "relay": {"failures_to_open": 2, "open_seconds": 30},
    "targets": {
        "a": {"url": "http://a/v1", "model": "ma", "input_price": 1, "output_price": 2, "max_output": 50},
        "b": {"url": "http://b/v1", "model": "mb", "input_price": 3, "output_price": 4, "max_output": 50},
    },
    "routes": {"chat": {"targets": ["a", "b"]}, "same": {"targets": ["a"], "cache_seconds": 60}},
    "clients": {"web": {"daily_usd": 0.01}},
}


def answer(text="hello", prompt=10, completion=5):
    choice = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
    return {"id": "x", "choices": [choice], "usage": {"prompt_tokens": prompt, "completion_tokens": completion}}


class Pieces(httpx.AsyncByteStream):
    def __init__(self, pieces, cut=False):
        self.pieces, self.cut, self.closed = pieces, cut, False

    async def __aiter__(self):
        for p in self.pieces:
            yield p
        if self.cut:
            raise httpx.ReadError("cut")

    async def aclose(self):
        self.closed = True


def sse(*chunks):
    return [f"data: {json.dumps(c)}\n\n".encode() for c in chunks] + [b"data: [DONE]\n\n"]


class World:
    """Fake providers: `do[host]` says what each one does."""

    def __init__(self, raw=RAW):
        self.do = {
            "a": lambda r: httpx.Response(200, json=answer()),
            "b": lambda r: httpx.Response(200, json=answer("b")),
        }
        self.seen = []
        self.time = 1_800_000_000.0
        self.config = Config.read(raw)
        self.store = Store(now=lambda: self.time)
        self.relay = Relay(self.config, self.store, httpx.AsyncClient(transport=httpx.MockTransport(self.handle)))
        for b in self.relay.breakers.values():
            b.now = lambda: self.time
        self.client = self.config.clients["web"]

    async def handle(self, request):
        self.seen.append((request.url.host, json.loads(request.content)))
        result = self.do[request.url.host](request)
        return await result if asyncio.iscoroutine(result) else result

    def ask(self, **body):
        body = {"model": "chat", "messages": [{"role": "user", "content": "hi"}]} | body
        return asyncio.run(self.relay.complete(self.client, body))

    def stream(self, **body):
        body = {"model": "chat", "messages": [{"role": "user", "content": "hi"}], "stream": True} | body

        async def run():
            pieces, call = await self.relay.stream(self.client, body)
            return b"".join([p async for p in pieces]).decode(), call

        return asyncio.run(run())


@pytest.fixture
def world():
    return World()


def fail(status):
    return lambda r: httpx.Response(status, text="no")


def raises(error):
    def run(request):
        raise error("x", request=request)

    return run


def test_first_provider_answers(world):
    got, call = world.ask(max_tokens=20)
    assert got["choices"][0]["message"]["content"] == "hello" and got["model"] == "chat"
    assert world.seen == [
        ("a", {"messages": [{"role": "user", "content": "hi"}], "model": "ma", "max_tokens": 20, "stream": False})
    ]
    assert call.nanos == 10 * 1000 + 5 * 2000 == world.store.spent("web")


@pytest.mark.parametrize("status", [401, 404, 408, 429, 500, 503])
def test_goes_to_the_next_provider(world, status):
    world.do["a"] = fail(status)
    got, call = world.ask()
    assert got["choices"][0]["message"]["content"] == "b"
    assert [a["result"] for a in call.attempts] == [f"status {status}", "ok"]
    assert call.nanos == 10 * 3000 + 5 * 4000


def test_an_invalid_request_does_not_try_others(world):
    world.do["a"] = fail(400)
    with pytest.raises(Problem) as e:
        world.ask()
    assert e.value.status == 400 and len(world.seen) == 1
    assert world.relay.breakers["a"].state == "closed" and world.store.spent("web") == 0


def test_a_timeout_counts_as_spent_because_it_may_be_billed(world):
    world.do["a"] = raises(httpx.ReadTimeout)
    _, call = world.ask()
    first = worst(world.config.targets["a"], call.body)
    assert call.nanos == first + 10 * 3000 + 5 * 4000 == world.store.spent("web")


def test_the_next_provider_is_not_tried_if_the_budget_does_not_cover_it():
    world = World(RAW | {"clients": {"web": {"daily_usd": 0.0004}}})
    world.do["a"] = raises(httpx.ReadTimeout)
    with pytest.raises(Problem, match="a: timeout; b: over the budget"):
        world.ask()
    assert len(world.seen) == 1 and world.store.spent("web") <= world.client.daily_nanos


def test_no_connection_costs_nothing(world):
    world.do["a"] = raises(httpx.ConnectError)
    assert world.ask()[1].nanos == 10 * 3000 + 5 * 4000


def test_an_answer_that_is_not_a_chat_goes_to_the_next(world):
    world.do["a"] = lambda r: httpx.Response(200, text="<html>")
    assert world.ask()[1].target == "b"


def test_all_fail(world):
    world.do["a"], world.do["b"] = fail(500), raises(httpx.ConnectError)
    with pytest.raises(Problem, match="a: status 500; b: no connection") as e:
        world.ask()
    assert e.value.status == 502 and world.store.spent("web") == 0


def test_a_provider_that_keeps_failing_is_not_called_and_comes_back(world):
    world.do["a"] = fail(500)
    for _ in range(4):
        world.ask()
    assert [host for host, _ in world.seen] == ["a", "b", "a", "b", "b", "b"]
    world.time += 31
    world.do["a"] = lambda r: httpx.Response(200, json=answer())
    assert world.ask()[1].target == "a" and world.relay.breakers["a"].state == "closed"


def test_everything_down_says_when_to_come_back(world):
    world.do["a"] = world.do["b"] = fail(500)
    for _ in range(2):
        with pytest.raises(Problem):
            world.ask()
    with pytest.raises(Problem) as e:
        world.ask()
    assert e.value.status == 503 and e.value.retry_after == 30


def test_breaker_lets_one_request_through():
    now = [0.0]
    b = Breaker(1, 10, lambda: now[0])
    b.bad()
    assert not b.allows()
    now[0] = 11
    assert b.allows() and not b.allows()
    b.unknown()
    assert b.allows()
    b.bad()
    assert b.state == "open"


def test_budget_holds_with_many_calls_at_once(world):
    async def slow(request):
        await asyncio.sleep(0.01)
        return httpx.Response(200, json=answer(prompt=30, completion=50))

    world.do["a"] = slow
    body = {"model": "chat", "messages": [{"role": "user", "content": "hi"}]}

    async def run():
        return await asyncio.gather(
            *(world.relay.complete(world.client, body) for _ in range(300)), return_exceptions=True
        )

    results = asyncio.run(run())
    refused = [r for r in results if isinstance(r, Problem)]
    assert refused and {r.status for r in refused} == {429}
    assert world.store.spent("web") == (300 - len(refused)) * (30 * 1000 + 50 * 2000) <= world.client.daily_nanos


def test_the_budget_starts_again_the_next_day(world):
    world.store.reserve("web", world.client.daily_nanos, world.client.daily_nanos)
    with pytest.raises(Problem, match="daily budget"):
        world.ask()
    world.time += 86400
    assert world.ask()[1].nanos


def test_budget_is_shared_between_processes(tmp_path):
    stores = [Store(str(tmp_path / "r.db")) for _ in range(4)]
    won = []

    def spend(store):
        for _ in range(100):
            if store.reserve("c", 10, 1000):
                won.append(1)

    threads = [threading.Thread(target=spend, args=(s,)) for s in stores]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(won) == 100 and stores[0].spent("c") == 1000


def test_cache_only_at_temperature_zero(world):
    for _ in range(2):
        world.ask(model="same", temperature=0)
        world.ask(model="same", temperature=1)
        world.ask(model="same")
    assert len(world.seen) == 5
    assert world.ask(model="same", temperature=0, user="other")[1].source == "cache"
    assert world.ask(model="same", temperature=0, max_tokens=3)[1].source == "provider"
    world.time += 61
    assert world.ask(model="same", temperature=0)[1].source == "provider"


def test_the_same_question_at_once_is_paid_one_time(world):
    async def slow(request):
        await asyncio.sleep(0.02)
        return httpx.Response(200, json=answer())

    world.do["a"] = slow
    body = {"model": "same", "temperature": 0, "messages": [{"role": "user", "content": "hi"}]}

    async def run():
        return await asyncio.gather(*(world.relay.complete(world.client, body) for _ in range(50)))

    results = asyncio.run(run())
    assert len(world.seen) == 1 and sum(c.nanos for _, c in results) == world.store.spent("web")
    assert [c.source for _, c in results].count("shared") == 49


def test_shared_calls_get_the_error_too_and_it_is_not_kept(world):
    async def slow(request):
        await asyncio.sleep(0.01)
        return httpx.Response(500)

    world.do["a"] = slow
    body = {"model": "same", "temperature": 0, "messages": [{"role": "user", "content": "hi"}]}

    async def run():
        return await asyncio.gather(
            *(world.relay.complete(world.client, body) for _ in range(5)), return_exceptions=True
        )

    assert {r.status for r in asyncio.run(run())} == {502} and len(world.seen) == 1
    world.do["a"] = lambda r: httpx.Response(200, json=answer())
    assert world.ask(model="same", temperature=0)[1].source == "provider"


def test_a_cancelled_call_is_counted_and_frees_the_others(world):
    async def forever(request):
        await asyncio.sleep(60)

    world.do["a"] = forever
    body = {"model": "same", "temperature": 0, "messages": [{"role": "user", "content": "hi"}]}

    async def run():
        first = asyncio.create_task(world.relay.complete(world.client, body))
        await asyncio.sleep(0.01)
        second = asyncio.create_task(world.relay.complete(world.client, body))
        await asyncio.sleep(0.01)
        first.cancel()
        return await asyncio.gather(first, second, return_exceptions=True)

    first, second = asyncio.run(run())
    assert isinstance(first, asyncio.CancelledError) and second.status == 503
    assert world.store.spent("web") == worst(world.config.targets["a"], body)
    assert world.relay._running == {}


def test_stream(world):
    chunks = sse(
        {"choices": [{"delta": {"content": "he"}}]},
        {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 3}},
    )
    world.do["a"] = lambda r: httpx.Response(200, stream=Pieces(chunks))
    text, call = world.stream()
    assert text == b"".join(chunks).decode() and call.nanos == 7 * 1000 + 3 * 2000 == world.store.spent("web")
    assert world.seen[0][1]["stream_options"] == {"include_usage": True}


def test_stream_changes_provider_before_the_first_piece(world):
    world.do["a"] = lambda r: httpx.Response(200, stream=Pieces([], cut=True))
    world.do["b"] = lambda r: httpx.Response(200, stream=Pieces(sse({"choices": []})))
    assert world.stream()[1].target == "b"


def test_stream_cut_in_the_middle_says_so(world):
    world.do["a"] = lambda r: httpx.Response(200, stream=Pieces(sse({"choices": []})[:1], cut=True))
    text, call = world.stream()
    assert "provider_cut" in text and len(world.seen) == 1
    assert 0 < world.store.spent("web") <= worst(world.config.targets["a"], call.body)


def test_client_that_leaves_a_stream_pays_what_it_got(world):
    pieces = Pieces(sse(*[{"choices": []}] * 20))
    world.do["a"] = lambda r: httpx.Response(200, stream=pieces)

    async def run():
        body = {"model": "chat", "messages": [{"role": "user", "content": "hi"}]}
        got, _ = await world.relay.stream(world.client, body)
        await anext(got)
        await got.aclose()

    asyncio.run(run())
    assert pieces.closed and 0 < world.store.spent("web")


def test_stream_from_cache(world):
    world.ask(model="same", temperature=0)
    text, call = world.stream(model="same", temperature=0)
    assert call.source == "cache" and '"content": "hello"' in text and text.endswith("data: [DONE]\n\n")


@pytest.mark.parametrize(
    "body",
    [
        [],
        {},
        {"messages": []},
        {"messages": ["x"]},
        {"messages": [{}], "max_tokens": -5},
        {"messages": [{}], "n": True},
    ],
)
def test_bad_bodies(world, body):
    with pytest.raises(Problem) as e:
        asyncio.run(world.relay.complete(world.client, body))
    assert e.value.status == 400 and not world.seen


def test_answers_asked_n_times_are_reserved_n_times(world):
    target = world.config.targets["a"]
    assert worst(target, {"messages": [{}], "n": 3}) - worst(target, {"messages": [{}], "n": 1}) == 2 * 50 * 2000


def test_prompts_are_not_stored(world, tmp_path):
    world.store = world.relay.store = Store(str(tmp_path / "r.db"))
    world.ask(model="same", temperature=0, messages=[{"role": "user", "content": "SECRET-QUESTION"}])
    world.store.close()
    assert not any(b"SECRET-QUESTION" in f.read_bytes() for f in tmp_path.iterdir())


@pytest.mark.parametrize(
    "change",
    [{"routes": {}}, {"routes": {"x": {"targets": ["nope"]}}}, {"targets": {"a": {"url": "file:///x", "model": "m"}}}],
)
def test_bad_configuration(change):
    with pytest.raises(ValueError):
        Config.read(RAW | change)


def test_http(monkeypatch):
    monkeypatch.setenv("WEB_KEY", "k1")
    monkeypatch.setenv("ADMIN", "k2")
    raw = RAW | {"clients": {"web": {"key_env": "WEB_KEY"}}, "relay": {"admin_key_env": "ADMIN"}}
    world = World(raw)
    world.do["b"] = lambda r: httpx.Response(200, stream=Pieces(sse({"choices": []})))
    with TestClient(create_app(world.config, world.relay)) as http:
        body = {"model": "chat", "messages": [{"role": "user", "content": "hi"}]}
        good, admin = {"Authorization": "Bearer k1"}, {"Authorization": "Bearer k2"}
        assert http.post("/v1/chat/completions", json=body).status_code == 401
        r = http.post("/v1/chat/completions", json=body, headers=good)
        assert r.status_code == 200 and r.headers["x-relay-target"] == "a"
        assert http.post("/v1/chat/completions", content="{", headers=good).json()["error"]["type"] == "invalid_request"
        assert http.post("/v1/chat/completions", json=body | {"model": "x"}, headers=good).status_code == 404
        world.do["a"] = fail(500)
        r = http.post("/v1/chat/completions", json=body | {"stream": True}, headers=good)
        assert r.headers["content-type"].startswith("text/event-stream") and r.text.endswith("[DONE]\n\n")
        assert [m["id"] for m in http.get("/v1/models", headers=good).json()["data"]] == ["chat", "same"]
        assert http.get("/api/stats", headers=good).status_code == 401
        stats = http.get("/api/stats", headers=admin).json()
        assert (stats["calls"], stats["rescued"]) == (2, 1) and stats["targets"]["a"]["errors"] == 1
        assert http.get("/health").json()["targets"]["a"] == "closed" and "llm-relay" in http.get("/").text


def test_a_client_whose_key_is_not_set_gets_no_access(monkeypatch):
    monkeypatch.delenv("WEB_KEY", raising=False)
    world = World(RAW | {"clients": {"web": {"key_env": "WEB_KEY"}}})
    with TestClient(create_app(world.config, world.relay)) as http:
        assert http.get("/v1/models", headers={"Authorization": "Bearer "}).status_code == 401


def test_a_reasoning_model_gets_its_own_limit_field():
    raw = {**RAW, "targets": {**RAW["targets"], "a": {**RAW["targets"]["a"], "limit_field": "max_completion_tokens"}}}
    world = World(raw)
    world.do["a"] = fail(500)
    world.ask(max_tokens=20)
    (_, first), (_, second) = world.seen
    assert first["max_completion_tokens"] == 20 and "max_tokens" not in first
    assert second["max_tokens"] == 20 and "max_completion_tokens" not in second
    with pytest.raises(ValueError, match="limit_field"):
        Config.read({**RAW, "targets": {"a": {**RAW["targets"]["a"], "limit_field": "max"}}})


def test_everything_that_is_sent_counts_for_the_reserve(world):
    target = world.config.targets["a"]
    body = {"messages": [{"role": "user", "content": "hi"}]}
    assert (
        worst(target, body | {"functions": [{"name": "f", "description": "x" * 500}]}) >= worst(target, body) + 500_000
    )
