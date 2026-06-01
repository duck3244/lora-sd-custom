# 아키텍처 문서 — lora-sd-custom

> 8GB VRAM 환경을 목표로 한 풀스택 **LoRA 학습 스튜디오**.
> Stable Diffusion 1.5 / SDXL 에 대해 LoRA · LoHa · LoKr 어댑터를 학습하고,
> 웹 UI에서 실시간으로 진행 상황을 관찰하며, 학습된 어댑터로 이미지를 생성한다.

---

## 1. 전체 구성 (High-Level)

```
┌─────────────────────────────┐         ┌──────────────────────────────────┐
│   Frontend (React + Vite)   │  /api   │   Backend API (FastAPI, torch-X) │
│   :5173                     │ ──────► │   :8000                          │
│   - Dashboard / Datasets    │  proxy  │   - routes/ (train, infer, ...)  │
│   - TrainNew / TrainLive    │ ◄────── │   - JobManager / InferenceManager│
│   - Models / Generate       │   SSE   │   - 상태: state.json (atomic)     │
└─────────────────────────────┘         └───────────────┬──────────────────┘
                                                         │ subprocess (spawn)
                                                         ▼
                                       ┌──────────────────────────────────┐
                                       │  Worker 프로세스 (torch-heavy)    │
                                       │  train_worker / infer_worker     │
                                       │  └─ LoRATrainer / SDXLLoRATrainer │
                                       │     diffusers · peft · accelerate │
                                       │     events.jsonl 로 진행 기록      │
                                       └──────────────────────────────────┘
```

핵심 설계 원칙은 **API 프로세스와 GPU 작업의 분리**다. API 본체는 torch를
import하지 않아 빠르게 기동하며, 모든 GPU 연산은 격리된 서브프로세스 워커에서
수행된다. 워커가 죽어도 API는 살아있고, 단일 8GB GPU는 동시성 가드로 보호된다.

---

## 2. 레이어 구조

### 2.1 Frontend (`frontend/`)
React 18 + TypeScript + Vite + Tailwind + React Query.

| 영역 | 파일 | 역할 |
|------|------|------|
| 라우터 | `src/App.tsx` | 5개 네비 → 6개 페이지 라우팅 |
| API 클라이언트 | `src/api.ts` | fetch 래퍼 + EventSource URL 생성 |
| 타입 | `src/types.ts` | 백엔드 스키마의 TS 미러 |
| 페이지 | `src/pages/*.tsx` | Dashboard, Datasets, TrainNew, TrainLive, Models, Generate |
| 컴포넌트 | `src/components/*.tsx` | GpuStatusCard, JobStatusBadge, AdapterBadge, LossChart |

- 서버 상태는 React Query로 캐시/폴링한다 (잡 목록 3s, GPU 2s, 잡 상태 1s).
- 학습/생성 실시간 갱신은 `EventSource`(SSE)로 `events.jsonl` 스트림을 구독한다.
- Vite dev 서버가 `/api` → `http://127.0.0.1:8000` 으로 프록시한다.

### 2.2 API 레이어 (`backend/api/`, torch-free)
FastAPI 기반. **torch를 import하지 않는다.**

| 모듈 | 역할 |
|------|------|
| `app.py` | `create_app()` — lifespan에서 디렉터리 보장, 매니저 생성, reaper 백그라운드 태스크 등록 |
| `routes/` | health, gpu, datasets, train, models, inference 엔드포인트 |
| `workers/` | `train_worker.py`, `infer_worker.py` — 서브프로세스 진입점 |
| `job_manager.py` | `JobManager` — 학습 잡 생명주기(상태 + 서브프로세스) |
| `inference_manager.py` | `InferenceManager` — 추론 잡 생명주기 |
| `state.py` | `read_json` / `write_json_atomic` — 원자적 상태 저장 |
| `paths.py` | `safe_component`, `resolve_under` — 경로 탈출 방어 |
| `settings.py` | 환경변수 기반 경로/모델/제한 설정 |
| `concurrency.py` | `require_gpu_free` — 단일 GPU 동시성 가드(409) |
| `gpu.py` | pynvml 기반 GPU 정보(torch-free) |
| `event_log.py` | `tail_jsonl`, `sse_frame` — SSE 스트리밍 |
| `schemas.py` | Pydantic 모델(TrainStartRequest, JobState 등) |

### 2.3 학습 코어 (`backend/`, torch-heavy)
SD1.5 계열과 SDXL 계열이 동일한 인터페이스로 분리되어 있다.

| 관심사 | SD1.5 | SDXL (실험적) |
|--------|-------|----------------|
| 설정 | `config.py` `LoRAConfig` + `Presets` | `config_sdxl.py` `SDXLLoRAConfig` |
| 모델 | `model.py` `LoRAModel` | `model_sdxl.py` `SDXLModel` |
| 데이터셋 | `dataset.py` `LoRADataset` | `dataset_sdxl.py` `SDXLDataset` |
| 트레이너 | `trainer.py` `LoRATrainer` | `trainer_sdxl.py` `SDXLLoRATrainer` |
| CLI 학습 | `train.py` | `train_sdxl.py` |
| CLI 추론 | `infer.py` | `infer_sdxl.py` |

공통 유틸:
- `event_logger.py` `EventLogger` — JSONL append로 진행 기록
- `download_dataset.py` — Openverse API + HF로 CC0/PDM 이미지·캡션 수집

---

## 3. 핵심 컴포넌트 책임

### JobManager (`backend/api/job_manager.py`)
학습 잡의 CRUD + 서브프로세스 오케스트레이션.
- `start(config_dict, dataset_id, arch, adapter_type)` → `train_worker` 서브프로세스 spawn
  - env: `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512`, `TOKENIZERS_PARALLELISM=false`
  - `start_new_session=True` (PGID 격리 → graceful kill)
- `read_state` / `write_state` (원자적 JSON)
- `stop` (SIGTERM), `reap_finished` (returncode 폴링), `has_running_job` (동시성 가드)

`state.json` 구조:
```json
{
  "id": "abc123", "status": "running",
  "created_at": 0, "started_at": 0, "finished_at": null,
  "pid": 12345, "return_code": null, "error": null,
  "dataset_id": "xyz", "arch": "sd15", "adapter_type": "lora",
  "output_dir": "...", "event_log": "...",
  "max_train_steps": 1000, "latest_step": 150, "latest_loss": 0.042
}
```

### LoRAModel (`backend/model.py`)
- `load_components()` — tokenizer / text_encoder / vae / unet 로드 후 베이스 가중치 동결
- `add_adapters()` — `make_peft_config()`로 LoRA/LoHa/LoKr peft config 생성 → `unet.add_adapter()`
- `enable_optimizations()` — gradient checkpointing, xFormers(실패 시 SDPA), VAE slicing, TF32
- `cast_and_move(weight_dtype)` — 베이스는 fp16, LoRA 파라미터는 항상 FP32

### LoRATrainer (`backend/trainer.py`)
- `setup()` — 모델+어댑터+최적화, dataset/dataloader, param_groups(UNet/TE 별 LR), 8bit AdamW, cosine 스케줄러, Accelerate prepare
- `train()` — 스텝 루프: VAE 인코딩 → 노이즈/타임스텝 샘플 → UNet 예측 → 손실(L2 또는 Min-SNR 가중) → backward/step → `"step"` 이벤트 emit → 주기적 검증/체크포인트
- `save_checkpoint(step)` — 어댑터 가중치만 저장 + `adapter_meta.json`

### SDXL 변형의 차이점
1. 텍스트 인코더 2개(CLIPTextModel + CLIPTextModelWithProjection), 임베딩 concat
2. UNet `added_cond_kwargs` (text_embeds pooled + time_ids)
3. SDXL VAE fp16 NaN 회피 → fp32 사용
4. 8GB에서 rank=8에도 OOM 위험

---

## 4. 데이터 흐름

### 4.1 학습 파이프라인
```
TrainNew (POST /train)
  → routes/train.py: 데이터셋 검증(이미지 ≥3) + config dict 구성
  → JobManager.start(): 서브프로세스 spawn
  → train_worker.py: config의 "arch"로 SD15/SDXL 분기
  → LoRATrainer/SDXLLoRATrainer.train()
       ├ forward(VAE+UNet) → loss → backward → step
       ├ "step" 이벤트 → events.jsonl
       ├ 주기적 검증(파이프라인 이미지 생성)
       └ 체크포인트(safetensors + adapter_meta.json)
  ↑↑ 병렬: TrainLive
       GET /train/{id} 폴링 + SSE /train/{id}/events
       → tail_jsonl → sse_frame → React 리렌더(loss 차트, 스텝)
```

### 4.2 추론 파이프라인
```
Generate (POST /inference/generate)
  → routes/inference.py: 모델 해석(JOBS_DIR 또는 EXTERNAL_MODELS_DIR)
  → InferenceManager.start(): 서브프로세스 spawn
  → infer_worker.py: request.json 로드
       ├ adapter_meta.json → adapter_type 판별
       ├ lora       → pipe.load_lora_weights()
       └ loha/lokr  → add_adapter() + set_peft_model_state_dict()
       → 프롬프트별 이미지 생성 → "image" 이벤트 → output/ 저장
  ↑↑ 병렬: Generate(live)
       SSE /inference/{id}/events → 도착하는 이미지 렌더
       (GET /inference/{id}/images/{filename})
```

### 4.3 데이터셋 관리
```
POST /datasets               → uuid 디렉터리 + images/ + meta.json
POST /datasets/{id}/images   → multipart 업로드(확장자/크기 검증)
                                image.png(인스턴스) + image.txt(캡션, 선택)
GET  /datasets[/{id}]        → image_count / caption_count / total_bytes
DELETE /datasets/{id}        → 정리
```

---

## 5. API 엔드포인트 요약

| 메서드 | 경로 | 설명 |
|--------|------|------|
| GET | `/health` | `{ "ok": true }` |
| GET | `/gpu` | pynvml GPU 정보(torch-free) |
| POST/GET | `/datasets` | 데이터셋 생성 / 목록 |
| GET/DELETE | `/datasets/{id}` | 조회 / 삭제 |
| POST | `/datasets/{id}/images` | 이미지·캡션 업로드 |
| POST/GET | `/train` | 학습 시작 / 잡 목록 |
| GET/DELETE | `/train/{id}` | 잡 상태 / 삭제 |
| POST | `/train/{id}/stop` | graceful 중지(SIGTERM) |
| GET | `/train/{id}/events` | SSE 진행 스트림 |
| GET | `/models` | 어댑터 디스커버리(웹+CLI) |
| POST | `/inference/generate` | 이미지 생성 |
| GET | `/inference/{id}` | 추론 잡 상태 |
| GET | `/inference/{id}/events` | SSE 이미지 스트림 |
| GET | `/inference/{id}/images/{file}` | 생성 이미지 서빙 |

---

## 6. 주요 설계 패턴

1. **Torch-Free API 레이어** — API 본체는 torch 미import → 빠른 기동, GPU 작업은 워커로 격리
2. **서브프로세스 오케스트레이션** — `start_new_session=True` + SIGTERM + returncode 폴링
3. **이벤트 기반 실시간 갱신** — 트레이너 JSONL append → `tail_jsonl` + SSE → 프론트 리렌더
4. **경로 탈출 방어** — `safe_component` / `resolve_under`로 base 디렉터리 이탈 차단
5. **어댑터 다형성** — `adapter_meta.json` 기반 LoRA(diffusers) / LoHa·LoKr(PEFT) 자동 분기
6. **외부 모델 디스커버리** — CLI는 `outputs/`로 저장, API가 `EXTERNAL_MODELS_DIR` 스캔(job_id=null)
7. **단일 GPU 안전성** — 동시성 가드(409), graceful shutdown
8. **설정 주도 학습** — Presets → LoRAConfig 기본값, CLI/API 모두 config dict 수용(클래스 비결합)

---

## 7. 기술 스택

**Backend**: FastAPI · uvicorn · pydantic · pynvml · python-multipart
**ML 코어**: torch 2.4+ · diffusers 0.36+ · transformers 4.46+ · peft 0.17+ · accelerate 1.0+ · safetensors · bitsandbytes(8bit AdamW) · Pillow
**Frontend**: React 18 · TypeScript 5.6 · Vite 5.4 · React Query 5 · Tailwind 3.4 · Recharts 2 · React Router 6 · Playwright(e2e)
**데이터**: CC0/PDM 이미지(Openverse API + HF) · JSONL/txt 캡션 · `adapter_meta.json` 메타

---

## 8. 실행 방법 (Entry Points)

```bash
# API 서버
./scripts/dev_backend.sh           # uvicorn :8000

# 프론트엔드
./scripts/dev_frontend.sh          # Vite :5173 (/api → :8000 프록시)

# CLI 학습 (SD1.5 / SDXL)
cd backend
python train.py      --preset style     --instance_data_dir ../data/my_style  --output_dir ../outputs/my_style
python train_sdxl.py --preset character --instance_data_dir ../data/my_char   --output_dir ../outputs/sdxl_char

# CLI 추론
python infer.py --lora ../outputs/my_style --prompt "a castle in sks style" --num_images 4

# 데이터셋 다운로드 (CC0/PDM)
python download_dataset.py --query "ukiyo-e woodblock print" --count 30 \
    --out ../data/cc0_ukiyoe --captions title --token "in sks style"

# E2E 테스트
cd frontend
npm run e2e                        # 12 결정적(비GPU)
E2E_GPU=1 npm run e2e              # + 3 GPU 풀파이프라인
```

---

## 9. 어댑터 포맷

| 타입 | 파일명 | 크기(UNet) | 호환 | 로딩 |
|------|--------|-----------|------|------|
| LoRA | `pytorch_lora_weights.safetensors` | ~13MB | diffusers, WebUI | `pipe.load_lora_weights()` |
| LoHa | `adapter_unet.safetensors`(+TE) | ~25MB | PEFT | `add_adapter()` + `set_peft_model_state_dict()` |
| LoKr | `adapter_unet.safetensors`(+TE) | ~3MB | PEFT | PEFT native |

모든 타입은 자동 분기를 위한 `adapter_meta.json`을 함께 저장한다.

---

## 10. 디렉터리 맵 (요약)

```
lora-sd-custom/
├── backend/
│   ├── api/                 # FastAPI 레이어 (torch-free)
│   │   ├── routes/          # train, inference, datasets, models, gpu, health
│   │   ├── workers/         # train_worker, infer_worker (서브프로세스 진입점)
│   │   ├── job_manager.py · inference_manager.py · state.py · paths.py
│   │   ├── settings.py · concurrency.py · gpu.py · event_log.py · schemas.py
│   │   └── data/            # datasets/ · jobs/ · inference/ (런타임 상태)
│   ├── config·model·dataset·trainer·train·infer.py        # SD1.5 코어
│   ├── *_sdxl.py                                           # SDXL 코어
│   ├── event_logger.py · download_dataset.py · requirements.txt
│   └── outputs/             # CLI 학습 산출물(외부 모델 디스커버리)
├── frontend/                # React + Vite + TS
│   ├── src/ (App, api, types, pages/, components/)
│   └── e2e/ (Playwright)
├── data/                    # 학습 데이터셋(CC0/PDM)
├── outputs/                 # 학습 산출물
├── scripts/                 # dev_backend.sh · dev_frontend.sh
└── docs/                    # 본 문서 · UML.md
```
