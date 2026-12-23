"""llm-relay relay.toml"""

from __future__ import annotations

import argparse
import sys

from .app import create_app
from .config import Config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-relay", description="A gateway for language models.")
    parser.add_argument("config")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    ns = parser.parse_args(argv)
    try:
        config = Config.load(ns.config)
    except (OSError, ValueError, TypeError, KeyError) as e:
        print(f"{ns.config}: {e}", file=sys.stderr)
        return 2
    open_to_all = [c.name for c in config.clients.values() if not c.key_env]
    if ns.host not in ("127.0.0.1", "localhost", "::1") and (open_to_all or not config.admin_key_env):
        print("to listen outside this computer, every client and the panel need a key", file=sys.stderr)
        return 2
    import uvicorn

    uvicorn.run(create_app(config), host=ns.host, port=ns.port)
    return 0
