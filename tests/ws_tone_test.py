from __future__ import annotations

import argparse
import asyncio
import json
import math
import struct
from typing import Any

import websockets


def build_tone(seconds: float, sample_rate: int, frequency: float, amplitude: float) -> bytes:
    samples = max(1, int(seconds * sample_rate))
    pcm = bytearray()
    for index in range(samples):
        value = math.sin(2.0 * math.pi * frequency * index / sample_rate)
        pcm.extend(struct.pack("<h", int(max(-1.0, min(1.0, value * amplitude)) * 32767)))
    return bytes(pcm)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Send a simple tone to the FunASR WebSocket server.")
    parser.add_argument("--url", default="ws://127.0.0.1:8567/ws")
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument("--language", choices=["auto", "zh", "en"], default="zh")
    parser.add_argument("--sample-rate", type=int, default=16000)
    args = parser.parse_args()

    audio = build_tone(args.seconds, args.sample_rate, frequency=440.0, amplitude=0.2)
    async with websockets.connect(args.url, max_size=20 * 1024 * 1024) as websocket:
        await websocket.send(
            json.dumps(
                {
                    "type": "config",
                    "sample_rate": args.sample_rate,
                    "channels": 1,
                    "sample_width": 2,
                    "language": args.language,
                }
            )
        )
        await websocket.send(audio)
        await websocket.send(json.dumps({"type": "stop"}))

        while True:
            message = await websocket.recv()
            payload: dict[str, Any] = json.loads(message)
            print(json.dumps(payload, ensure_ascii=False))
            if payload.get("type") == "done":
                break


if __name__ == "__main__":
    asyncio.run(main())
