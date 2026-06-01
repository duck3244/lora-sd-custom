"""JSONL tail → SSE stream. Each SSE connection runs an independent async
tailer: maintain a byte offset, reread on new bytes, parse each complete line
as JSON, yield an SSE frame. Stops on a terminal event so the stream closes."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import AsyncIterator, Iterable, Optional

_TERMINAL_TYPES = {"completed", "error", "cancelled"}


def sse_frame(data: dict, event: Optional[str] = None) -> str:
    lines = []
    if event:
        lines.append(f"event: {event}")
    payload = json.dumps(data, ensure_ascii=False)
    for p in payload.splitlines() or [""]:
        lines.append(f"data: {p}")
    lines.append("")
    lines.append("")
    return "\n".join(lines)


async def tail_jsonl(
    path: Path,
    *,
    poll_interval: float = 0.25,
    initial_wait: float = 5.0,
    heartbeat_interval: float = 15.0,
    is_job_alive: Optional[callable] = None,
    terminal_types: Iterable[str] = _TERMINAL_TYPES,
) -> AsyncIterator[dict]:
    terminal_set = set(terminal_types)

    waited = 0.0
    while not path.exists():
        if waited >= initial_wait:
            yield {"type": "error", "error": f"event log not found: {path.name}"}
            return
        await asyncio.sleep(poll_interval)
        waited += poll_interval

    offset = 0
    buffer = b""
    last_activity = asyncio.get_event_loop().time()

    while True:
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            return

        if size > offset:
            try:
                with open(path, "rb") as f:
                    f.seek(offset)
                    chunk = f.read(size - offset)
            except FileNotFoundError:
                return
            buffer += chunk
            offset = size

            *complete, buffer = buffer.split(b"\n")
            for raw in complete:
                if not raw.strip():
                    continue
                try:
                    record = json.loads(raw.decode("utf-8"))
                except Exception as e:
                    yield {"type": "parse_error", "raw": raw.decode("utf-8", "replace"), "error": str(e)}
                    continue
                yield record
                last_activity = asyncio.get_event_loop().time()
                if record.get("type") in terminal_set:
                    return
        else:
            now = asyncio.get_event_loop().time()
            if now - last_activity >= heartbeat_interval:
                yield {"type": "__heartbeat__"}
                last_activity = now

            if is_job_alive is not None and not is_job_alive():
                try:
                    final_size = path.stat().st_size
                except FileNotFoundError:
                    return
                if final_size <= offset:
                    yield {"type": "cancelled", "reason": "subprocess exited without terminal event"}
                    return

            await asyncio.sleep(poll_interval)
