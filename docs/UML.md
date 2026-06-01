# UML 다이어그램 — lora-sd-custom

> Mermaid 기반 다이어그램. GitHub, VS Code(Mermaid 확장), Obsidian 등에서 렌더링된다.
> 컴포넌트/클래스/시퀀스/상태/배포 관점을 각각 담는다.

---

## 1. 컴포넌트 다이어그램 (Component)

```mermaid
flowchart TB
  subgraph FE["Frontend (React + Vite, :5173)"]
    direction TB
    APP["App.tsx (라우터)"]
    PAGES["pages/<br/>Dashboard · Datasets · TrainNew<br/>TrainLive · Models · Generate"]
    APICLIENT["api.ts (fetch + EventSource)"]
    APP --> PAGES --> APICLIENT
  end

  subgraph API["Backend API (FastAPI, torch-free, :8000)"]
    direction TB
    ROUTES["routes/<br/>train · inference · datasets<br/>models · gpu · health"]
    JM["JobManager"]
    IM["InferenceManager"]
    STATE["state.py (atomic JSON)"]
    EVENT["event_log.py (tail_jsonl / sse_frame)"]
    GUARD["concurrency.py (GPU 가드)"]
    ROUTES --> JM & IM
    JM --> STATE
    IM --> STATE
    ROUTES --> EVENT
    ROUTES --> GUARD
  end

  subgraph WORKER["Worker 프로세스 (torch-heavy, subprocess)"]
    direction TB
    TW["train_worker.py"]
    IW["infer_worker.py"]
    TRAINER["LoRATrainer / SDXLLoRATrainer"]
    MODEL["LoRAModel / SDXLModel"]
    DS["LoRADataset / SDXLDataset"]
    TW --> TRAINER --> MODEL
    TRAINER --> DS
    IW --> MODEL
  end

  subgraph DISK["영속 데이터 (data/)"]
    DSDIR["datasets/{id}/ (images + meta.json)"]
    JOBDIR["jobs/{id}/ (state.json + config.json + events.jsonl + output/)"]
    INFDIR["inference/{id}/ (state + events + output/)"]
    OUTDIR["outputs/ (CLI 산출물 + adapter_meta.json)"]
  end

  APICLIENT -- "HTTP /api (프록시)" --> ROUTES
  ROUTES -. "SSE events" .-> APICLIENT
  JM -- "spawn" --> TW
  IM -- "spawn" --> IW
  TRAINER -- "append" --> JOBDIR
  IW -- "save imgs" --> INFDIR
  EVENT -- "read" --> JOBDIR
  ROUTES --> DSDIR
  ROUTES -- "discover" --> OUTDIR
  TRAINER --> OUTDIR
```

---

## 2. 클래스 다이어그램 (Class) — 백엔드 코어

```mermaid
classDiagram
  class LoRAConfig {
    +str pretrained_model_name_or_path
    +str instance_data_dir
    +str output_dir
    +str instance_prompt
    +int resolution = 512
    +int max_train_steps = 1000
    +float learning_rate = 1e-4
    +str adapter_type = "lora"
    +int lora_rank = 16
    +int lora_alpha = 16
    +bool train_text_encoder = false
    +str mixed_precision = "fp16"
    +bool use_8bit_adam = true
    +float snr_gamma
    +style()$ LoRAConfig
    +character()$ LoRAConfig
    +object()$ LoRAConfig
    +fast()$ LoRAConfig
  }

  class LoRAModel {
    +config: LoRAConfig
    +tokenizer
    +text_encoder
    +vae
    +unet
    +load_components()
    +add_adapters()
    +make_peft_config()
    +enable_optimizations()
    +cast_and_move(weight_dtype)
  }

  class LoRADataset {
    +instance_data_dir
    +use_captions: bool
    +_build_transforms()
    +__len__()
    +__getitem__(i)
  }

  class LoRATrainer {
    +config: LoRAConfig
    +model: LoRAModel
    +dataset: LoRADataset
    +setup()
    +train()
    +compute_loss()
    +save_checkpoint(step)
  }

  class SDXLLoRAConfig
  class SDXLModel {
    +text_encoder
    +text_encoder_2
    +added_cond_kwargs()
  }
  class SDXLDataset
  class SDXLLoRATrainer

  LoRAConfig <|-- SDXLLoRAConfig : 동일 인터페이스
  LoRAModel <|-- SDXLModel
  LoRADataset <|-- SDXLDataset
  LoRATrainer <|-- SDXLLoRATrainer

  LoRATrainer --> LoRAModel : 구성
  LoRATrainer --> LoRAConfig : 사용
  LoRATrainer --> LoRADataset : 사용
  LoRAModel --> LoRAConfig : 사용
```

---

## 3. 클래스 다이어그램 (Class) — API 레이어

```mermaid
classDiagram
  class JobManager {
    +data_dir
    +start(config, dataset_id, arch, adapter_type) job_id
    +read_state(job_id) dict
    +write_state(job_id, state)
    +stop(job_id)
    +reap_finished()
    +has_running_job() bool
  }

  class InferenceManager {
    +start(request) job_id
    +read_state(job_id) dict
    +stop(job_id)
    +reap_finished()
  }

  class Settings {
    +DATA_ROOT
    +DATASETS_DIR
    +JOBS_DIR
    +INFERENCE_DIR
    +EXTERNAL_MODELS_DIR
    +DEFAULT_PRETRAINED
    +DEFAULT_SDXL_MODEL
    +MAX_UPLOAD_BYTES
    +ensure_dirs()
  }

  class StateIO {
    <<module: state.py>>
    +read_json(path)
    +write_json_atomic(path, data)
  }

  class Paths {
    <<module: paths.py>>
    +safe_component(name)
    +resolve_under(base, rel)
  }

  class EventLog {
    <<module: event_log.py>>
    +tail_jsonl(path)
    +sse_frame(data)
  }

  class Concurrency {
    <<module: concurrency.py>>
    +active_gpu_job(req)
    +require_gpu_free(req)
  }

  JobManager --> StateIO : 원자적 저장
  InferenceManager --> StateIO
  JobManager --> Settings
  InferenceManager --> Settings
  JobManager --> Paths : 경로 검증
  Concurrency --> JobManager : has_running_job
  Concurrency --> InferenceManager
```

---

## 4. 시퀀스 다이어그램 — 학습 흐름 (Training)

```mermaid
sequenceDiagram
  autonumber
  actor U as 사용자
  participant FE as TrainNew/TrainLive
  participant API as routes/train.py
  participant JM as JobManager
  participant W as train_worker (subprocess)
  participant T as LoRATrainer
  participant FS as events.jsonl / state.json

  U->>FE: 폼 제출
  FE->>API: POST /train (TrainStartRequest)
  API->>API: 데이터셋 검증(이미지 ≥3) + config dict 구성
  API->>JM: start(config, dataset_id, arch, adapter_type)
  JM->>FS: write_state(status=running)
  JM->>W: spawn (start_new_session=True)
  JM-->>API: job_id
  API-->>FE: { job_id }
  FE->>FE: navigate /train/{job_id}

  W->>T: setup() → train()
  loop 매 스텝
    T->>T: VAE 인코딩 → 노이즈/타임스텝 → UNet 예측 → loss → step
    T->>FS: append "step" 이벤트
  end
  T->>FS: 체크포인트(safetensors + adapter_meta.json)
  W->>FS: write_state(status=completed)

  par 실시간 관찰
    FE->>API: GET /train/{id}/events (SSE)
    API->>FS: tail_jsonl
    FS-->>API: 신규 라인
    API-->>FE: sse_frame(data)
    FE->>FE: loss 차트/스텝 리렌더
  end

  Note over JM,FS: reaper가 2s 주기로 returncode 폴링 → 상태 정리
```

---

## 5. 시퀀스 다이어그램 — 추론 흐름 (Inference)

```mermaid
sequenceDiagram
  autonumber
  actor U as 사용자
  participant FE as Generate
  participant API as routes/inference.py
  participant IM as InferenceManager
  participant W as infer_worker (subprocess)
  participant FS as events.jsonl / output/

  U->>FE: 모델 선택 + 프롬프트 입력
  FE->>API: POST /inference/generate (InferRequest)
  API->>API: 모델 해석(JOBS_DIR 또는 EXTERNAL_MODELS_DIR)
  API->>IM: start(request)
  IM->>W: spawn
  IM-->>FE: { job_id }

  W->>W: adapter_meta.json → adapter_type 판별
  alt lora
    W->>W: pipe.load_lora_weights()
  else loha / lokr
    W->>W: add_adapter() + set_peft_model_state_dict()
  end
  loop 프롬프트별
    W->>W: 이미지 생성
    W->>FS: append "image" 이벤트 + output/ 저장
  end

  par 실시간 스트림
    FE->>API: GET /inference/{id}/events (SSE)
    API-->>FE: sse_frame(image filename)
    FE->>API: GET /inference/{id}/images/{file}
    API-->>FE: 이미지 렌더
  end
```

---

## 6. 상태 다이어그램 — 잡 생명주기 (Job Lifecycle)

```mermaid
stateDiagram-v2
  [*] --> pending : start() 호출
  pending --> running : 서브프로세스 spawn 성공
  running --> completed : returncode == 0
  running --> failed : returncode != 0 / 예외
  running --> cancelled : POST /stop (SIGTERM)
  completed --> [*]
  failed --> [*]
  cancelled --> [*]

  note right of running
    reaper(2s 주기)가
    popen.returncode 폴링
    → finished_at / return_code 기록
  end note
```

---

## 7. 동시성 가드 (GPU Concurrency)

```mermaid
flowchart TD
  REQ["POST /train 또는 /inference/generate"] --> CHK{"active_gpu_job?"}
  CHK -- "있음(train/inference 실행 중)" --> R409["409 Conflict 반환"]
  CHK -- "없음" --> START["잡 시작 (spawn)"]
  START --> RUN["GPU 점유(단일 8GB)"]
  RUN --> DONE["완료/실패/취소 → GPU 해제"]
  DONE --> FREE["다음 잡 허용"]
```

---

## 8. 배포/런타임 토폴로지 (Deployment)

```mermaid
flowchart LR
  subgraph DEV["개발 머신 (단일 호스트)"]
    direction TB
    BROWSER["브라우저<br/>localhost:5173"]
    VITE["Vite dev 서버 :5173<br/>/api → :8000 프록시"]
    UVICORN["uvicorn :8000<br/>FastAPI (torch-free)"]
    subgraph GPU["단일 8GB GPU"]
      WP["Worker 프로세스<br/>(동시 1개, 가드 보호)"]
    end
    DISKV["디스크<br/>data/ · outputs/"]

    BROWSER --> VITE --> UVICORN
    UVICORN -- spawn --> WP
    WP --> DISKV
    UVICORN --> DISKV
  end
```

---

## 9. 다이어그램 인덱스

| # | 다이어그램 | 관점 |
|---|-----------|------|
| 1 | 컴포넌트 | 프론트/API/워커/디스크 연결 |
| 2 | 클래스(코어) | LoRAConfig·Model·Dataset·Trainer + SDXL 상속 |
| 3 | 클래스(API) | JobManager·InferenceManager·유틸 모듈 |
| 4 | 시퀀스(학습) | 폼 제출 → spawn → 스텝 루프 → SSE |
| 5 | 시퀀스(추론) | 어댑터 분기 → 생성 → 이미지 스트림 |
| 6 | 상태 | 잡 생명주기(pending→running→종료) |
| 7 | 동시성 | 단일 GPU 409 가드 |
| 8 | 배포 | 단일 호스트 런타임 토폴로지 |

> 참고: 아키텍처 서술과 엔드포인트/실행 방법은 [`ARCHITECTURE.md`](./ARCHITECTURE.md) 참조.
