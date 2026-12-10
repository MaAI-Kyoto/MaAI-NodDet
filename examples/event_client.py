"""Receive nod events from a running server (``maai-noddet serve``) in your dialogue system.

    python examples/event_client.py [ws://localhost:8765/ws/events]
"""
import asyncio
import json
import sys

import aiohttp

URL = sys.argv[1] if len(sys.argv) > 1 else "ws://localhost:8765/ws/events"


async def main():
    async with aiohttp.ClientSession() as s, s.ws_connect(URL) as ws:
        async for msg in ws:
            ev = json.loads(msg.data)
            if ev["type"] == "nod_start":
                print(f"{ev['t']:8.2f} s  the user nods (p = {ev['p']:.2f})")
            elif ev["type"] == "nod_end":
                print(f"{ev['t']:8.2f} s  nod ended after {ev['duration']:.2f} s")


asyncio.run(main())
