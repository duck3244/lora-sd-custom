#!/usr/bin/env python3
"""
download_dataset.py — CC0 / Public Domain 학습 이미지 다운로더

라이선스 제약이 없는(CC0 1.0 / Public Domain Mark) 이미지만 받아 LoRA 학습용
데이터셋 디렉토리를 구성한다. 이미지별 `.txt` 캡션과 출처/라이선스를 기록한
`PROVENANCE.jsonl` · `LICENSE.txt`를 함께 생성하므로, 본 프로젝트의 캡션 데이터셋
규칙(같은이름.txt)과 그대로 호환된다.

백엔드(소스):
  - openverse : Openverse API 검색. `license=cc0,pdm`로 명시 필터(권장, 검색어 지정).
                Met/Art Institute는 이 환경에서 404/Cloudflare 차단이라 미사용.
  - hf-stock  : HuggingFace `KoalaAI/StockImages-CC0`(CC0) 스톡 사진. 검색어 없이 N장.

예시:
  PY=~/miniconda3/envs/py311_pt/bin/python
  # 우키요에 스타일(스타일 LoRA용), 캡션=제목 + 트리거 토큰
  $PY download_dataset.py --query "ukiyo-e woodblock print" --count 30 \
      --out ../data/ukiyoe --captions title --token "in sks style"
  # CC0 스톡 사진 40장, 캡션=태그
  $PY download_dataset.py --source hf-stock --count 40 --out ../data/stock --captions tags

받은 디렉토리는 바로 학습에 사용:
  $PY train.py --preset style --instance_data_dir ../data/ukiyoe --output_dir ../outputs/ukiyoe
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
from pathlib import Path
from typing import Iterator, Optional

import requests
from PIL import Image

UA = "lora-sd-custom/0.1 (CC0 dataset downloader; +https://github.com/)"
OPENVERSE_URL = "https://api.openverse.org/v1/images/"
# 무제약으로 간주하는 라이선스만 허용 (CC0 1.0, Public Domain Mark)
FREE_LICENSES = {"cc0", "pdm"}
HF_STOCK_REPO = "KoalaAI/StockImages-CC0"


def slugify(text: str, maxlen: int = 50) -> str:
    # ASCII만 유지 → 웹 업로드(safe_filename)·타 파일시스템 이식성 보장.
    # (non-ASCII 파일명은 API 업로드 엔드포인트가 보안상 거부한다)
    keep = re.sub(r"[^a-zA-Z0-9 _-]", "", text or "").strip()
    return ("_".join(keep.split())[:maxlen]) or "image"


def clean_tags(raw: str) -> str:
    """KoalaAI 데이터셋의 tags는 따옴표·대괄호가 섞인 문자열(예: "' a, b '")일 수 있어
    각 토큰 양끝의 공백·따옴표·괄호를 함께 제거한다."""
    strip_chars = " \t'\"[](){}"
    raw = (raw or "").strip(strip_chars)
    parts = [p.strip(strip_chars) for p in raw.split(",")]
    return ", ".join(dict.fromkeys(p for p in parts if p))


# ──────────────────────────────────────────────────────────────────────────
# Openverse 백엔드
# ──────────────────────────────────────────────────────────────────────────
def openverse_iter(session: requests.Session, query: str, licenses: str,
                   mature: bool) -> Iterator[dict]:
    """검색 결과를 페이지네이션하며 dict를 순서대로 내보낸다(익명 page_size<=20)."""
    page = 1
    while True:
        r = session.get(OPENVERSE_URL, timeout=30, params={
            "q": query, "license": licenses, "page_size": 20, "page": page,
            "mature": "true" if mature else "false",
        })
        if r.status_code != 200:
            print(f"  [openverse] page {page} HTTP {r.status_code}; 중단", file=sys.stderr)
            return
        data = r.json()
        results = data.get("results", [])
        if not results:
            return
        for it in results:
            yield it
        if page >= (data.get("page_count") or 1):
            return
        page += 1
        time.sleep(0.3)


def openverse_caption(it: dict, mode: str, token: Optional[str]) -> Optional[str]:
    if mode == "none":
        return None
    if mode == "tags":
        names = [t.get("name", "") for t in (it.get("tags") or []) if t.get("name")]
        base = ", ".join(dict.fromkeys(n for n in names if n))[:200]
    else:  # title
        base = (it.get("title") or "").strip()
    parts = [p for p in (base, token) if p]
    return ", ".join(parts) if parts else None


# ──────────────────────────────────────────────────────────────────────────
# 공통 저장 로직
# ──────────────────────────────────────────────────────────────────────────
def save_image(content: bytes, dest_jpg: Path, min_size: int,
               resize: Optional[int]) -> Optional[tuple[int, int]]:
    """bytes를 RGB JPG로 저장. 최소 변(short edge)이 min_size 미만이면 skip(None)."""
    try:
        img = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception:
        return None
    w, h = img.size
    if min(w, h) < min_size:
        return None
    if resize:
        # 짧은 변을 resize로 맞추되 비율 유지(업스케일은 하지 않음)
        scale = resize / min(w, h)
        if scale < 1.0:
            img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    img.save(dest_jpg, "JPEG", quality=95)
    return img.size


def write_sidecar(out_dir: Path, stem: str, caption: Optional[str], prov: dict,
                  prov_fp) -> None:
    if caption:
        (out_dir / f"{stem}.txt").write_text(caption, encoding="utf-8")
    prov_fp.write(json.dumps(prov, ensure_ascii=False) + "\n")
    prov_fp.flush()


def write_license_file(out_dir: Path, source: str, query: Optional[str], n: int) -> None:
    txt = (
        "이 디렉토리의 모든 이미지는 CC0 1.0 또는 Public Domain Mark(저작권 제약 없음)로\n"
        "수집되었습니다. 출처·작성자·라이선스 URL은 PROVENANCE.jsonl에 이미지별로 기록됩니다.\n\n"
        f"source   : {source}\n"
        f"query    : {query or '(n/a)'}\n"
        f"count    : {n}\n"
        "license  : CC0 1.0 / Public Domain Mark\n"
        "note     : CC0/PDM은 출처표시 의무가 없으나, 감사를 위해 출처를 보존합니다.\n"
    )
    (out_dir / "LICENSE.txt").write_text(txt, encoding="utf-8")


# ──────────────────────────────────────────────────────────────────────────
def run_openverse(args, out_dir: Path) -> int:
    session = requests.Session()
    session.headers["User-Agent"] = UA
    licenses = ",".join(sorted(l for l in args.license.split(",") if l in FREE_LICENSES)) \
        or "cc0,pdm"
    print(f"[openverse] query='{args.query}' license={licenses} → {out_dir}")

    saved, seen = 0, set()
    prov_path = out_dir / "PROVENANCE.jsonl"
    with open(prov_path, "w", encoding="utf-8") as prov_fp:
        for it in openverse_iter(session, args.query, licenses, args.mature):
            if saved >= args.count:
                break
            oid = it.get("id")
            lic = (it.get("license") or "").lower()
            url = it.get("url")
            if not oid or oid in seen or lic not in FREE_LICENSES or not url:
                continue
            seen.add(oid)
            try:
                ir = session.get(url, timeout=40)
                if ir.status_code != 200:
                    continue
            except Exception:
                continue
            stem = f"{saved:03d}_{slugify(it.get('title') or oid)}"
            size = save_image(ir.content, out_dir / f"{stem}.jpg", args.min_size, args.resize)
            if size is None:
                continue
            caption = openverse_caption(it, args.captions, args.token)
            write_sidecar(out_dir, stem, caption, {
                "filename": f"{stem}.jpg", "id": oid, "title": it.get("title"),
                "creator": it.get("creator"), "license": lic,
                "license_version": it.get("license_version"),
                "license_url": it.get("license_url"), "source": it.get("source"),
                "source_url": it.get("foreign_landing_url"), "width": size[0], "height": size[1],
            }, prov_fp)
            saved += 1
            print(f"  [{saved}/{args.count}] {stem}.jpg  ({size[0]}x{size[1]}, {lic})")
            time.sleep(0.2)

    write_license_file(out_dir, "openverse", args.query, saved)
    return saved


def run_hf_stock(args, out_dir: Path) -> int:
    try:
        from datasets import load_dataset
    except ImportError:
        print("datasets 라이브러리가 필요합니다: pip install datasets", file=sys.stderr)
        return 0
    print(f"[hf-stock] {HF_STOCK_REPO} (CC0) → {out_dir}")
    ds = load_dataset(HF_STOCK_REPO, split="train", streaming=True)

    saved = 0
    with open(out_dir / "PROVENANCE.jsonl", "w", encoding="utf-8") as prov_fp:
        for row in ds:
            if saved >= args.count:
                break
            img = row.get("image")
            if img is None:
                continue
            try:
                img = img.convert("RGB")
            except Exception:
                continue
            w, h = img.size
            if min(w, h) < args.min_size:
                continue
            if args.resize and min(w, h) > args.resize:
                s = args.resize / min(w, h)
                img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
            tags = clean_tags(row.get("tags") or "")
            first = tags.split(",")[0].strip() if tags else "stock"
            stem = f"{saved:03d}_{slugify(first)}"
            img.save(out_dir / f"{stem}.jpg", "JPEG", quality=95)
            caption = None
            if args.captions != "none":
                base = tags if args.captions == "tags" else first
                caption = ", ".join(p for p in (base, args.token) if p) or None
            write_sidecar(out_dir, stem, caption, {
                "filename": f"{stem}.jpg", "source": "KoalaAI/StockImages-CC0",
                "license": "cc0", "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                "tags": tags, "width": img.size[0], "height": img.size[1],
            }, prov_fp)
            saved += 1
            print(f"  [{saved}/{args.count}] {stem}.jpg ({img.size[0]}x{img.size[1]})")

    write_license_file(out_dir, HF_STOCK_REPO, None, saved)
    return saved


def parse_args():
    p = argparse.ArgumentParser(description="CC0/Public Domain 학습 이미지 다운로더")
    p.add_argument("--source", choices=["openverse", "hf-stock"], default="openverse")
    p.add_argument("--query", type=str, default="landscape painting",
                   help="openverse 검색어 (스타일/사물/장면 등)")
    p.add_argument("--count", type=int, default=30, help="받을 이미지 수 (LoRA는 15~50 권장)")
    p.add_argument("--out", type=str, required=True, help="저장 디렉토리")
    p.add_argument("--license", type=str, default="cc0,pdm",
                   help="openverse 허용 라이선스 (cc0/pdm만 적용됨)")
    p.add_argument("--captions", choices=["title", "tags", "none"], default="title",
                   help="이미지별 .txt 캡션 소스")
    p.add_argument("--token", type=str, default=None,
                   help="캡션에 덧붙일 트리거 토큰 (예: 'in sks style')")
    p.add_argument("--min-size", dest="min_size", type=int, default=512,
                   help="짧은 변이 이 값 미만이면 제외 (기본 512)")
    p.add_argument("--resize", type=int, default=None,
                   help="짧은 변을 이 값으로 다운스케일 (업스케일 안 함). 기본 원본 유지")
    p.add_argument("--mature", action="store_true", help="openverse 성인 콘텐츠 포함(기본 제외)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.source == "openverse":
        n = run_openverse(args, out_dir)
    else:
        n = run_hf_stock(args, out_dir)

    if n == 0:
        print("\n받은 이미지가 없습니다. 검색어/필터를 바꿔 다시 시도하세요.", file=sys.stderr)
        return 1
    print(f"\n✓ {n}장 저장 완료 → {out_dir}")
    print(f"  학습: python train.py --preset style --instance_data_dir {out_dir}")
    return 0


if __name__ == "__main__":
    code = main()
    # datasets 스트리밍(pyarrow)의 백그라운드 스레드가 인터프리터 finalize 단계에서
    # PyGILState 충돌을 내며 비정상 종료코드를 남기는 경우가 있다. 모든 파일은 이미
    # flush/close 되었으므로, 깔끔한 종료를 위해 os._exit로 즉시 종료한다.
    sys.stdout.flush()
    sys.stderr.flush()
    import os
    os._exit(code)
