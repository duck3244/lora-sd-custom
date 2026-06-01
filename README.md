# LoRA SD Studio — 8GB VRAM LoRA 학습 스튜디오

`dreambooth_project`의 검증된 **8GB VRAM 학습 코어**를 기반으로 재설계한 풀스택
이미지 생성 프로젝트입니다. **SD1.5 / SDXL**에 대해 **LoRA · LoHa · LoKr** 어댑터를
학습하고, 웹 UI에서 실시간으로 진행 상황을 관찰하며, 학습된 어댑터로 이미지를
생성합니다. RTX 4060 8GB에서 **확실히 동작하는 SD1.5 LoRA**가 핵심이며, SDXL은
실험적 경로로 함께 제공합니다.

![LoRA SD Studio — Generate 페이지 (LoKr 어댑터로 우키요에 스타일 생성)](demo.png)

> 위 화면은 웹 UI의 **Generate** 페이지입니다. `LOKR · ukiyoe_lokr` 어댑터를 골라
> "tiger in cherry blossoms" 프롬프트로 생성한 결과(우키요에 톤)가 하단에 스트리밍됩니다.
> LoHa/LoKr는 full strength로 적용되므로 `LoRA scale` 컨트롤은 자동 비활성화됩니다.

> **왜 SDXL이 아니라 SD1.5가 기본인가?** 웹 조사 결과 SDXL LoRA *학습*은 8GB에서
> 한계(512px·rank8로도 빠듯, 통상 10~12GB 필요)인 반면, SD1.5 LoRA는 8GB에서 안정적입니다.
> "SDXL Turbo 4~6GB"류 수치는 *추론* 기준입니다. SDXL은 실험적 경로로 분리했습니다.

---

## 주요 기능

- **3개 아키텍처/어댑터 매트릭스** — SD1.5 · SDXL × LoRA · LoHa · LoKr, 그리고 텍스트 인코더 LoRA
- **CLI + 웹 UI 양방향** — 동일한 학습 코어를 CLI(`train.py`)와 FastAPI/React 웹에서 모두 사용
- **실시간 관찰** — 학습 loss·ETA, 이미지 생성 진행을 JSONL 이벤트 → **SSE**로 스트리밍
- **8GB 최적화** — gradient checkpointing, 8bit AdamW, xFormers→SDPA fallback, VAE slicing
- **단일 GPU 안전성** — API는 torch 미import, GPU 작업은 subprocess 격리 + 동시성 409 가드
- **CC0/PD 데이터셋 다운로더** — 라이선스 제약 없는 이미지 + 캡션 + 출처 기록 자동 생성

---

## DreamBooth 대비 차별점

| 항목 | dreambooth_project | 본 프로젝트 |
|------|--------------------|-------------|
| 학습 방식 | 풀 파인튜닝 + LoRA 옵션 | **LoRA / LoHa / LoKr 전용** |
| Learning rate | 1e-6 (풀 파인튜닝값) | **1e-4 스타일 / 5e-5 캐릭터** |
| LoRA rank | 4 | **16 스타일 / 32 캐릭터** |
| 데이터셋 | 단일 instance_prompt | **이미지별 캡션(.txt) 지원** |
| Text Encoder | 미적용 | **TE LoRA 옵션 (SDXL은 인코더 2개)** |
| 어댑터 저장 | `.bin` | **`.safetensors` (커뮤니티 호환)** |
| Loss 가중 | — | **Min-SNR-gamma 옵션** |
| 인터페이스 | CLI | **CLI + FastAPI + React 웹 UI** |

---

## 빠른 시작 (웹 UI)

```bash
./scripts/dev_backend.sh    # 터미널 1: API :8000 (torch 미사용, 즉시 시작)
./scripts/dev_frontend.sh   # 터미널 2: Vite :5173 (/api 프록시 → :8000)
# http://localhost:5173 접속
```

웹 UI 흐름: **Datasets**(이미지+캡션 업로드) → **Train**(프리셋/어댑터 선택) →
**Train Live**(실시간 loss) → **Models**(학습 결과 확인) → **Generate**(이미지 생성).

> 아키텍처 상세와 UML 다이어그램은 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md),
> [`docs/UML.md`](docs/UML.md) 참조.

---

## 환경

```bash
# 권장: 기존 conda py311_pt (torch 2.8+cu128, peft 0.19, accelerate 1.13 등 완비)
~/miniconda3/envs/py311_pt/bin/python backend/train.py --help
```

xformers는 이 env에서 비활성(torch 버전 불일치)이지만, **PyTorch SDPA로 자동
fallback**되어 8GB 메모리 효율은 동일합니다.

---

## CLI 사용법

### 1) 데이터 준비
- `data/instance_images/`에 학습 이미지 **15~50장** (잘 고른 소수 > 다수).
- 스타일 LoRA: 이미지마다 `같은이름.txt` 캡션 파일을 두면 자동 사용.

#### CC0 / Public Domain 이미지 자동 다운로드 (`download_dataset.py`)
라이선스 제약이 없는(CC0 1.0 / Public Domain Mark) 이미지만 받아 캡션 `.txt` +
출처 기록(`PROVENANCE.jsonl`, `LICENSE.txt`)까지 생성한다. 그대로 학습에 사용 가능.
```bash
cd backend
PY=~/miniconda3/envs/py311_pt/bin/python

# Openverse 검색 (license=cc0,pdm 강제). 스타일/사물/장면 등 검색어로 수집
$PY download_dataset.py --query "ukiyo-e woodblock print" --count 30 \
    --out ../data/cc0_ukiyoe --captions title --token "in sks style"

# HuggingFace KoalaAI/StockImages-CC0 (CC0 스톡 사진), 캡션=태그
$PY download_dataset.py --source hf-stock --count 40 --out ../data/cc0_stock --captions tags
```
- `--min-size 512`(기본): 짧은 변이 512 미만인 저해상도는 제외. `--resize 768`로 다운스케일 옵션.
- CC0/PDM은 출처표시 의무가 없으나 `PROVENANCE.jsonl`에 작성자·라이선스 URL·원본 링크를 보존한다.
- 참고: The Met·Art Institute API는 이 환경에서 404/Cloudflare 차단이라 Openverse·HF를 사용.

### 2) 학습
```bash
cd backend
PY=~/miniconda3/envs/py311_pt/bin/python

# 빠른 스모크 테스트 (50 step)
$PY train.py --preset fast --instance_data_dir ../data/instance_images

# 스타일 LoRA
$PY train.py --preset style --instance_data_dir ../data/my_style \
    --output_dir ../outputs/my_style

# 캐릭터 LoRA (TE LoRA 포함)
$PY train.py --preset character --instance_data_dir ../data/my_char \
    --instance_prompt "a photo of sks person" --output_dir ../outputs/my_char

# LyCORIS — LoHa (표현력↑) / LoKr (초경량 어댑터)
$PY train.py --preset style_loha --instance_data_dir ../data/my_style
$PY train.py --preset character_lokr --instance_data_dir ../data/my_char
# 임의 프리셋에 어댑터만 바꾸기:
$PY train.py --preset style --adapter_type lokr --lokr_decompose_factor 8 ...
```
결과:
- `lora` → `pytorch_lora_weights.safetensors` (diffusers/WebUI 호환)
- `loha`/`lokr` → `adapter_unet.safetensors` (+ `adapter_text_encoder.safetensors`)
- 공통 → `adapter_meta.json` (추론 시 로딩 경로 자동 판별) + `validation/` 미리보기

### 3) 추론
```bash
$PY infer.py --lora ../outputs/my_style \
    --prompt "a castle in sks style" --num_images 4 --lora_scale 0.9 \
    --out ../outputs/my_style/samples
```

---

## 어댑터 타입 비교 (smoke 검증 기준, UNet 어댑터 크기)

| 타입 | 학습 파라미터 | 어댑터 크기 | 저장/추론 경로 |
|------|--------------|------------|----------------|
| `lora` | 0.37% | 13 MB | diffusers `load_lora_weights` (커뮤니티 호환) |
| `loha` | 0.74% | 25 MB | PEFT 네이티브 (`add_adapter`+`set_peft_model_state_dict`) |
| `lokr` | 0.09% | 3.1 MB | PEFT 네이티브 (초경량) |

> **중요:** `load_lora_weights()`는 LoHa/LoKr를 지원하지 않는다. 그래서 `infer.py`는
> `adapter_meta.json`을 읽어 LyCORIS는 PEFT 네이티브 경로로 자동 분기한다.
> (단, `--lora_scale`은 현재 `lora` 타입에만 적용 — 위 데모 화면에서 LoKr 선택 시
> `LoRA scale` 컨트롤이 비활성화된 이유)

---

## 프로젝트 구조

```
lora-sd-custom/
├── backend/
│   ├── config.py     # LoRAConfig + 용도별 프리셋(style/character/object/fast)
│   ├── model.py      # SD1.5 로딩, LoRA 주입(UNet+TE), 8GB 최적화, safetensors 저장
│   ├── dataset.py    # 캡션(.txt) 지원 + 선택적 prior-preservation
│   ├── trainer.py    # Accelerate LoRA 학습 루프, 검증, 체크포인트 회전
│   ├── train.py      # 학습 CLI
│   ├── infer.py      # 추론 CLI (load_lora_weights + lora_scale)
│   ├── config_sdxl.py / model_sdxl.py / dataset_sdxl.py / trainer_sdxl.py
│   ├── train_sdxl.py / infer_sdxl.py   # SDXL 경로 (실험적)
│   ├── api/            # FastAPI(torch 미import) + subprocess 워커 + SSE
│   └── requirements.txt
├── frontend/           # React + Vite + Tailwind (SSE 실시간 UI)
│   ├── src/{pages,components,hooks}/
│   └── e2e/            # Playwright 브라우저 테스트
├── docs/               # ARCHITECTURE.md · UML.md
├── scripts/            # dev_backend.sh (:8000), dev_frontend.sh (:5173)
├── data/ , outputs/
├── demo.png            # 웹 UI 데모 스크린샷
└── README.md
```

---

## SDXL (실험적) — LoRA · LyCORIS · TE LoRA

별도 경로(`*_sdxl.py`)로 구현. SD1.5와의 차이를 모두 처리:
- 텍스트 인코더 **2개**(CLIPTextModel + WithProjection), 토크나이저 2개
- UNet `added_cond_kwargs` = `{text_embeds(pooled), time_ids}`
- penultimate hidden state(-2) 2개 concat, pooled는 text_encoder_2에서
- SDXL VAE는 fp16에서 NaN → **VAE만 fp32** 유지

SD1.5와 동일하게 **LoRA / LoHa / LoKr**와 **텍스트 인코더 LoRA**(인코더 2개 모두)를
지원한다. 저장/추론 포맷은 SD1.5 규칙을 그대로 따른다:

| adapter_type | TE LoRA off | TE LoRA on | 추론 로딩 |
|--------------|-------------|-----------|-----------|
| `lora` | `pytorch_lora_weights.safetensors`(UNet) | 위 파일에 TE/TE2 레이어 포함 | `load_lora_weights` |
| `loha`/`lokr` | `adapter_unet.safetensors` | `+adapter_text_encoder{,_2}.safetensors` | PEFT 네이티브 |

```bash
# 실제 SDXL (⚠️ ~13GB 다운로드, 8GB에서 512px·rank8도 OOM 가능)
$PY train_sdxl.py --instance_data_dir ../data/my_char --output_dir ../outputs/sdxl_char
# LyCORIS(LoKr) + 텍스트 인코더 LoRA
$PY train_sdxl.py --adapter_type lokr --lokr_decompose_factor 8 --train_text_encoder \
    --instance_data_dir ../data/my_char --output_dir ../outputs/sdxl_lokr
# 추론은 어댑터 디렉토리만 지정 (adapter_meta.json으로 타입 자동 판별)
$PY infer_sdxl.py --lora ../outputs/sdxl_lokr --prompt "a photo of sks person"
```

> **8GB 현실:** SDXL LoRA *학습*은 RTX 4060 8GB에서 한계다(통상 10~12GB 필요).
> 텍스트 인코더 LoRA(2개)·LyCORIS를 켜면 메모리 부담이 더 커진다. 코드 경로는
> `tiny-stable-diffusion-xl-pipe`(구조 동일·초경량)로 **4종**(lora+TE / loha / lokr /
> lokr+TE) 전부 train→save→load→generate 검증했지만, 실제 SDXL-base를 8GB에서 돌리면
> OOM 가능성이 높다. **8GB에서 확실한 경로는 SD1.5 LoRA/LyCORIS다.**

---

## 웹 백엔드 API (FastAPI)

`dreambooth_project`의 검증된 아키텍처를 이식: **API 프로세스는 torch를 import하지
않고**, 모든 GPU 작업을 subprocess 워커로 분리 → 8GB GPU를 한 번에 한 프로세스만
소유(OOM 방지). 학습/추론 진행은 JSONL 이벤트 → **SSE**로 실시간 스트리밍.

```bash
./scripts/dev_backend.sh         # uvicorn :8000
pip install fastapi uvicorn[standard] python-multipart pynvml  # py311_pt엔 이미 설치됨
```

엔드포인트 (`/api`):
- `GET /health`, `GET /gpu` (pynvml, torch 없이 VRAM 조회)
- `POST /datasets`, `POST /datasets/{id}/images` (이미지+캡션.txt), `GET/DELETE`
- `POST /train` (arch=sd15/sdxl, adapter_type=lora/loha/lokr), `GET /train/{id}`,
  `POST /train/{id}/stop`, `GET /train/{id}/events` (SSE), `DELETE`
- `GET /models` (adapter_meta.json으로 kind/arch 판별). **웹 API 학습분(JOBS_DIR)에
  더해 외부 저장 어댑터도 로드** — `LORASD_EXTERNAL_MODELS_DIR`(기본 `outputs/`)의
  하위 디렉토리에 어댑터가 있으면 모델로 노출(`job_id=null`, id=디렉토리명).
  → CLI(`train.py`)로 학습한 `outputs/<name>/`를 웹 UI에서 바로 선택·생성 가능.
- `POST /inference/generate`, `GET /inference/{id}/events` (SSE),
  `GET /inference/{id}/images/{file}`

```bash
# 외부 모델 디렉토리 변경(기본 outputs/)
LORASD_EXTERNAL_MODELS_DIR=/path/to/adapters ./scripts/dev_backend.sh
```

설계 포인트: 원자적 state.json, 경로 traversal 가드(외부 모델 id도 `safe_component`
통과분만), GPU 동시성 409 가드, 서버 재시작 시 orphan job 정리, SSE heartbeat.

> 검증: TestClient 엔드포인트 15종 통과 + 라이브 서버 end-to-end(dataset→train
> subprocess→SSE→models→generate→image)를 캐시된 sd-v1-4로 GPU 검증 완료.

---

## 웹 프론트엔드 (React)

Vite + React + TypeScript + Tailwind + React Query. 백엔드 SSE를 그대로 소비해
학습 loss 실시간 차트·이미지 생성 진행을 보여준다. (위 스크린샷이 실제 화면)

페이지 (`frontend/src/pages/`):
- **Dashboard** — GPU/VRAM 카드(8GB 경고 포함), 최근 job 표(어댑터/arch 뱃지)
- **Datasets** — 생성/삭제, 이미지+`.txt` 캡션 드래그&드롭 업로드, 캡션 수 표시
- **Train** — 프리셋(style/character/object/fast/style_loha/character_lokr),
  arch(sd15/sdxl)·adapter_type(lora/loha/lokr) 선택, rank/alpha/LR/Min-SNR/TE LoRA.
  SDXL+LyCORIS 충돌·8GB OOM 경고 인라인 표시
- **Train Live** — SSE 실시간 step/loss/ETA, Loss 차트, 이벤트 로그, Stop
- **Models** — 학습된 어댑터 목록(kind·arch·base_model), Generate 바로가기
- **Generate** — 모델·프롬프트(최대 8)·CFG·해상도·LoRA scale·seed. SSE로 이미지
  스트리밍 표시. LoHa/LoKr 선택 시 lora_scale 비활성(full strength) 안내

> 검증: `npm run build`(tsc + vite) 통과, 라이브 dev 서버에서 index 서빙·`/api`
> 프록시(health/gpu/datasets POST)·전 페이지 모듈 트랜스폼(200) 확인.

### 브라우저 e2e (Playwright)

```bash
cd frontend
npx playwright install chromium   # 최초 1회
npm run e2e                        # 결정론적 UI 스위트 (GPU 불필요)
E2E_GPU=1 npm run e2e              # + 실제 train→generate 풀 플로우(GPU)
```

`playwright.config.ts`가 백엔드(:8000, 격리된 `LORASD_API_DATA_ROOT`)와 Vite(:5173)를
자동 기동한다. 커버리지(`frontend/e2e/`):
- **navigation** — 사이드바 5개 라우트 이동
- **dashboard** — GPU 카드가 백엔드 `/api/gpu` 실데이터 렌더
- **datasets** — 생성 → 이미지+`.txt` 캡션 업로드 → 카운트 갱신 → 삭제
- **train-form** — Start 비활성(데이터셋 미선택), SDXL 선택 시 8GB 경고+어댑터 LoRA 잠금,
  프리셋이 rank/LR/TE/캡션/LoKr factor 필드를 채움
- **models + generate** — 빈 상태, 안전 고지, LoRA scale 컨트롤
- **full-flow.gpu** (E2E_GPU=1) — SD1.5: 브라우저로 데이터셋→학습→모델→이미지 생성
- **full-flow-sdxl.gpu** (E2E_GPU=1) — SDXL **lora**·**lokr+TE** 2종을 브라우저로 동일 검증
  (백엔드를 `LORASD_DEFAULT_SDXL=tiny-stable-diffusion-xl-pipe`로 띄워 13GB·OOM 없이
  실제 API/워커/SSE 경로 검증). GPU 테스트는 afterEach로 jobs/datasets를 API 정리

> 검증: 결정론적 12 + GPU 풀 플로우 3(SD1.5 / SDXL lora / SDXL lokr+TE) = **15/15 통과**
> (E2E_GPU=1, ~1.3분; SD1.5는 캐시된 sd-v1-4, SDXL은 tiny-SDXL).

---

## 로드맵

- **1단계** — SD1.5 LoRA CLI 코어 ✅
- **2단계** — LyCORIS(LoHa/LoKr): PEFT 학습 + 네이티브 로딩 분기 ✅ (GPU 검증)
- **3단계** — SDXL LoRA/LyCORIS + TE LoRA(2 TE/added-cond/fp32 VAE) ✅ (tiny-SDXL 4종 검증)
- **4단계** — 웹 백엔드 API(FastAPI + subprocess 워커 + SSE) ✅ (TestClient + e2e 검증)
- **5단계** — React 프론트엔드(6페이지 + SSE 실시간) ✅ (build + dev 프록시 검증)
- **6단계** — Playwright 브라우저 e2e(결정론적 12 + GPU 풀 플로우 3) ✅
- **7단계** — SDXL TE LoRA(2 인코더) + LyCORIS-SDXL(LoHa/LoKr) ✅ (tiny-SDXL 4종 검증)
- **향후** — 실제 SDXL-base 24GB GPU 학습 가이드, 멀티-어댑터 합성
