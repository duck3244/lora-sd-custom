"""Subprocess entry point for training.

    python -m backend.api.workers.train_worker --config cfg.json --event-log events.jsonl

The config JSON includes an "arch" key (sd15|sdxl) selecting the trainer; the
remaining keys hydrate LoRAConfig (sd15) or SDXLLoRAConfig (sdxl). Progress is
appended to --event-log as JSONL for the API to tail and stream as SSE.
"""

import sys

# xformers guard: the py311_pt env has xformers built for an older torch, which
# raises on import paths diffusers probes. Force SDPA fallback unless opted in.
import os as _os
if _os.environ.get("LORASD_ENABLE_XFORMERS", "0") != "1":
    sys.modules["xformers"] = None
    sys.modules["xformers.ops"] = None

import argparse
import json
import time
import traceback
from pathlib import Path

_THIS = Path(__file__).resolve()
_BACKEND_DIR = _THIS.parents[2]
_PROJECT_ROOT = _BACKEND_DIR.parent
for p in (str(_PROJECT_ROOT), str(_BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _append_error_event(event_log: str, error: str, error_type: str) -> None:
    try:
        Path(event_log).parent.mkdir(parents=True, exist_ok=True)
        with open(event_log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), "type": "error", "step": 0,
                                "error": error, "error_type": error_type}) + "\n")
    except Exception:
        pass


def _load(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    arch = data.pop("arch", "sd15")
    if arch == "sdxl":
        from config_sdxl import SDXLLoRAConfig as Cfg
    else:
        from config import LoRAConfig as Cfg
    valid = set(Cfg.__dataclass_fields__.keys())
    unknown = set(data) - valid
    if unknown:
        print(f"[train_worker] dropping unknown config fields: {unknown}", file=sys.stderr)
        data = {k: v for k, v in data.items() if k in valid}
    return arch, Cfg(**data)


def main() -> int:
    ap = argparse.ArgumentParser(description="LoRA/LyCORIS/SDXL training subprocess worker")
    ap.add_argument("--config", required=True)
    ap.add_argument("--event-log", dest="event_log", required=True)
    args = ap.parse_args()

    try:
        arch, config = _load(args.config)
    except Exception as e:
        _append_error_event(args.event_log, str(e), type(e).__name__)
        traceback.print_exc()
        return 2

    try:
        if arch == "sdxl":
            from trainer_sdxl import SDXLLoRATrainer as Trainer
        else:
            from trainer import LoRATrainer as Trainer
    except Exception as e:
        _append_error_event(args.event_log, str(e), type(e).__name__)
        traceback.print_exc()
        return 3

    try:
        Trainer(config, event_log_path=args.event_log).train()
    except KeyboardInterrupt:
        print("[train_worker] interrupted", file=sys.stderr)
        return 130
    except Exception:
        traceback.print_exc()  # trainer already emitted an 'error' event
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
