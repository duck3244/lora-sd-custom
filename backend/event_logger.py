"""
event_logger.py - 경량 JSONL 이벤트 로거 (코어)
트레이너가 학습 진행을 JSONL 한 줄씩 append하면 API 레이어가 tail하여 SSE로
스트리밍한다. event_log_path가 None이면 no-op이라 CLI 단독 실행에 영향 없음.
"""

import json
import threading
import time
from pathlib import Path
from typing import Any, Optional


class EventLogger:
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self._fp = None
        self._lock = threading.Lock()
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self._fp = open(path, "a", buffering=1, encoding="utf-8")

    def emit(self, event_type: str, *, step: int = 0, **fields: Any) -> None:
        if self._fp is None:
            return
        rec = {"ts": time.time(), "type": event_type, "step": step, **fields}
        try:
            with self._lock:
                self._fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self._fp.flush()
        except Exception:
            pass

    def close(self) -> None:
        if self._fp is not None:
            try:
                self._fp.close()
            except Exception:
                pass
            self._fp = None
