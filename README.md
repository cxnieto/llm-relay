# llm-relay

[![ci](https://github.com/cxnieto/llm-relay/actions/workflows/ci.yml/badge.svg)](https://github.com/cxnieto/llm-relay/actions/workflows/ci.yml)

A gateway that sits between your programs and the APIs of language models. It speaks the format of the OpenAI API, so a program only has to change the address. If a provider fails it asks the next one, it never goes over the daily budget, and it shows what every call cost.

![Panel with the calls of a day, the state of each provider and the budget of each client](docs/panel.png)

*The panel, filled with simulated calls by `python evals/demo.py`.*

## Try it

```bash
pip install -e .
cp relay.example.toml relay.toml
llm-relay relay.toml
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Authorization: Bearer $WEBSITE_KEY" \
  -d '{"model": "chat", "messages": [{"role": "user", "content": "hello"}]}'
```

`model` is the name of a route, and a route is a list of providers in order. The configuration has the names of the variables with the keys, never the keys. The panel is at `http://127.0.0.1:8080`.

## Results

`python evals/run_evals.py` starts the relay and three fake providers on the same computer and makes them fail. It measures the relay, not a model.

| Each provider fails | Answered, one provider | Answered, three providers | Expected with three |
| ---: | ---: | ---: | ---: |
| 5% | 93.0% | 100.0% | 100.0% |
| 20% | 79.9% | 99.2% | 99.2% |
| 50% | 49.2% | 87.6% | 87.5% |

| First provider hangs | Half of the calls take | Calls to the broken provider |
| --- | ---: | ---: |
| Without the circuit breaker | 1,076 ms | 100 of 100 |
| With the circuit breaker | 67 ms | 5 of 100 |

- **Budget.** With a limit of $0.0200 and 1,000 calls, 200 at once, the providers billed $0.0198 and 910 calls were refused.
- **Equal questions at once.** Of 200, one reached the provider and all 200 got the answer.
- **Cost of the relay.** 2.1 ms more for each call, measured on two CPU cores shared with the test itself.

## How it works

1. **Check.** The body is validated before spending anything.
2. **Cache.** Only for routes that ask for it and only at temperature 0. If the same question is already on its way, the call waits for that answer.
3. **Reserve.** The most the call can cost is taken from the budget in one SQL statement. That is why calls at the same time can't spend the same money, not even from several processes. A token is at least one byte, so the bytes of the prompt are a safe limit.
4. **Ask in order.** Errors 408, 429, 5xx, bad keys, lost connections and timeouts go to the next provider. An invalid request does not, because it would fail everywhere.
5. **Settle.** What was not used goes back. A timeout counts as spent, because the provider may charge for it.

A provider that fails three times in a row is not called for 30 seconds. After that, one request goes through to see if it is back.

With streaming, the provider can only change before the first piece. If it stops after that, the client gets an error and not an answer that looks complete.

## What I found by measuring

The first version handled 83 calls per second with 100 at once, and with 200 some calls failed. The profiler showed that `httpx` looks at every connection of its pool for each call, and that `httpcore` tried to import a missing package each time. With 20 small pools and that package installed, the same test gave 701.

A test also found that after a timeout there was no money reserved for the second provider. Now the reservation grows, if the budget allows it.

## Limits

- The budget holds if the provider respects the limit of tokens. The reasoning models of OpenAI reject `max_tokens`: set `limit_field = "max_completion_tokens"` in their target, which also counts the hidden tokens.
- An image sent as a link weighs more than its address, so the reserve falls short for it. What it really cost is counted when the answer comes.
- The state of each provider and the sharing of equal calls live in memory, so they are not shared between processes. The budget and the cache are.
- If the relay is killed in the middle of a call, what it had reserved stays as spent until the next day.
- Streaming can read from the cache but does not write to it.
- It has only been tested with fake providers and the format of OpenAI. It does not translate other formats.
- For production there are complete projects such as [LiteLLM](https://github.com/BerriAI/litellm). This one is small enough to read in one sitting.

Prompts are never stored. Answers are, only on routes with cache.

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

MIT License
