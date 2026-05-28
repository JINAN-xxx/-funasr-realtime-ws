from __future__ import annotations

import argparse
import asyncio
import json

import websockets


async def run(url: str, seconds: float, language: str) -> None:
    async with websockets.connect(url, max_size=20 * 1024 * 1024) as websocket:
        print(await websocket.recv())
        await websocket.send(
            json.dumps(
                {
                    "type": "config",
                    "sample_rate": 16000,
                    "channels": 1,
                    "sample_width": 2,
                    "language": language,
                }
            )
        )
        print(await websocket.recv())

        silence = b"\x00\x00" * int(16000 * seconds)
        await websocket.send(silence)
        await websocket.send(json.dumps({"type": "stop"}))

        while True:
            message = await websocket.recv()
            print(message)
            payload = json.loads(message)
            if payload.get("type") == "done":
                return


def main() -> None:
    parser = argparse.ArgumentParser(description="WebSocket smoke test for the FunASR server.")
    parser.add_argument("--url", default="ws://127.0.0.1:8567/ws")
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument("--language", choices=["auto", "zh", "en"], default="auto")
    args = parser.parse_args()
    asyncio.run(run(args.url, args.seconds, args.language))


if __name__ == "__main__":
    main()
