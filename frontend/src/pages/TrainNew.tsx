import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";

import { api } from "../api";
import type { AdapterType, Arch, Preset, TrainStartRequest } from "../types";

// 프리셋은 백엔드 config.py의 Presets와 맞춘 클라이언트측 기본값.
// (백엔드 /train 은 preset 이름이 아니라 개별 필드를 사용하므로 여기서 폼을 채운다.)
type PresetDef = Partial<TrainStartRequest> & { label: string; hint: string };

const PRESETS: Record<Preset, PresetDef> = {
  style: {
    label: "Style — LoRA (캡션, lr 1e-4, rank 16)",
    hint: "이미지별 .txt 캡션 사용. 1500 steps.",
    adapter_type: "lora",
    instance_prompt: "in sks style",
    use_captions: true,
    train_text_encoder: false,
    learning_rate: 1e-4,
    lora_rank: 16,
    lora_alpha: 16,
    max_train_steps: 1500,
  },
  character: {
    label: "Character — LoRA + TE (lr 5e-5, rank 32)",
    hint: "얼굴/캐릭터. 텍스트 인코더 LoRA 포함. 1800 steps.",
    adapter_type: "lora",
    instance_prompt: "a photo of sks person",
    class_prompt: "a photo of person",
    use_captions: false,
    train_text_encoder: true,
    learning_rate: 5e-5,
    lora_rank: 32,
    lora_alpha: 32,
    max_train_steps: 1800,
  },
  object: {
    label: "Object — LoRA (lr 1e-4, rank 16)",
    hint: "사물. 1200 steps.",
    adapter_type: "lora",
    instance_prompt: "a photo of sks object",
    class_prompt: "a photo of object",
    use_captions: false,
    train_text_encoder: false,
    learning_rate: 1e-4,
    lora_rank: 16,
    lora_alpha: 16,
    max_train_steps: 1200,
  },
  fast: {
    label: "Fast — 스모크 테스트 (50 steps)",
    hint: "동작 확인용. rank 16.",
    adapter_type: "lora",
    instance_prompt: "a photo of sks subject",
    use_captions: true,
    train_text_encoder: false,
    learning_rate: 1e-4,
    lora_rank: 16,
    lora_alpha: 16,
    max_train_steps: 50,
  },
  style_loha: {
    label: "Style — LyCORIS LoHa (표현력↑)",
    hint: "LoRA보다 적은 파라미터로 표현력 확보. 추론은 PEFT 네이티브.",
    adapter_type: "loha",
    instance_prompt: "in sks style",
    use_captions: true,
    train_text_encoder: false,
    learning_rate: 1e-4,
    lora_rank: 16,
    lora_alpha: 16,
    max_train_steps: 1500,
  },
  character_lokr: {
    label: "Character — LyCORIS LoKr (초경량)",
    hint: "매우 작은 어댑터 파일. decompose factor 8.",
    adapter_type: "lokr",
    instance_prompt: "a photo of sks person",
    class_prompt: "a photo of person",
    use_captions: false,
    train_text_encoder: true,
    learning_rate: 5e-5,
    lora_rank: 32,
    lora_alpha: 32,
    lokr_decompose_factor: 8,
    max_train_steps: 1800,
  },
};

const PRESET_ORDER: Preset[] = [
  "style",
  "character",
  "object",
  "fast",
  "style_loha",
  "character_lokr",
];

function Field({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: React.ReactNode;
}) {
  return (
    <label className="flex flex-col gap-1">
      <span className="text-sm text-slate-300">{label}</span>
      {children}
      {hint && <span className="text-xs text-slate-500">{hint}</span>}
    </label>
  );
}

function Checkbox({
  id,
  checked,
  onChange,
  label,
}: {
  id: string;
  checked: boolean;
  onChange: (v: boolean) => void;
  label: string;
}) {
  return (
    <div className="flex items-center gap-2 mt-1">
      <input type="checkbox" id={id} checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <label htmlFor={id} className="text-sm text-slate-300">
        {label}
      </label>
    </div>
  );
}

const inputCls =
  "rounded bg-slate-800 border border-slate-700 px-3 py-1.5 text-sm focus:outline-none focus:border-blue-500";

const DEFAULTS: TrainStartRequest = {
  dataset_id: "",
  arch: "sd15",
  adapter_type: "lora",
  preset: "style",
  instance_prompt: "in sks style",
  class_prompt: "",
  use_captions: true,
  train_text_encoder: false,
  max_train_steps: 1500,
  learning_rate: 1e-4,
  resolution: 512,
  lora_rank: 16,
  lora_alpha: 16,
  lokr_decompose_factor: -1,
  mixed_precision: "fp16",
  with_prior_preservation: false,
  snr_gamma: null,
  seed: 42,
};

export default function TrainNew() {
  const nav = useNavigate();
  const { data: dsData } = useQuery({ queryKey: ["datasets"], queryFn: api.listDatasets });
  const datasets = dsData?.datasets ?? [];

  const [form, setForm] = useState<TrainStartRequest>(DEFAULTS);

  // 데이터셋이 로드되면 가장 최근 것을 기본 선택 (사용자가 매번 고르지 않도록).
  useEffect(() => {
    if (!form.dataset_id && datasets.length > 0) {
      setForm((f) => ({ ...f, dataset_id: datasets[0].id }));
    }
  }, [datasets, form.dataset_id]);

  const update = <K extends keyof TrainStartRequest>(k: K, v: TrainStartRequest[K]) =>
    setForm((f) => ({ ...f, [k]: v }));

  const applyPreset = (p: Preset) => {
    const def = PRESETS[p];
    setForm((f) => ({
      ...f,
      preset: p,
      // 프리셋이 지정한 필드만 덮어쓰고 lokr factor는 명시 없으면 -1(auto)로 초기화
      lokr_decompose_factor: def.lokr_decompose_factor ?? -1,
      adapter_type: def.adapter_type ?? f.adapter_type,
      instance_prompt: def.instance_prompt ?? f.instance_prompt,
      class_prompt: def.class_prompt ?? f.class_prompt,
      use_captions: def.use_captions ?? f.use_captions,
      train_text_encoder: def.train_text_encoder ?? f.train_text_encoder,
      learning_rate: def.learning_rate ?? f.learning_rate,
      lora_rank: def.lora_rank ?? f.lora_rank,
      lora_alpha: def.lora_alpha ?? f.lora_alpha,
      max_train_steps: def.max_train_steps ?? f.max_train_steps,
    }));
  };

  const start = useMutation({
    mutationFn: (req: TrainStartRequest) => api.startTraining(req),
    onSuccess: (state) => nav(`/train/${state.id}`),
  });

  const isSdxl = form.arch === "sdxl";
  const canSubmit =
    !!form.dataset_id && !!form.instance_prompt?.trim() && !start.isPending;

  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!canSubmit) return;
    const payload: TrainStartRequest = {
      ...form,
      class_prompt: form.class_prompt?.trim() ? form.class_prompt : null,
      snr_gamma: form.snr_gamma && form.snr_gamma > 0 ? form.snr_gamma : null,
    };
    start.mutate(payload);
  };

  return (
    <div className="max-w-3xl space-y-4">
      <h1 className="text-2xl font-semibold">Start new training</h1>

      {datasets.length === 0 && (
        <div className="rounded border border-amber-800 bg-amber-950/40 p-3 text-amber-200 text-sm">
          Dataset이 없습니다. 먼저{" "}
          <button className="underline" onClick={() => nav("/datasets")}>
            Datasets 페이지
          </button>
          에서 이미지를 업로드하세요.
        </div>
      )}

      {isSdxl && (
        <div className="rounded border border-amber-800 bg-amber-950/40 p-3 text-amber-200 text-sm">
          ⚠️ SDXL 학습은 RTX 4060 8GB에서 OOM 위험이 높습니다(통상 10~12GB). 8GB에서 확실한
          경로는 SD1.5입니다. SDXL은 실험적 모드로 LoRA·LyCORIS(LoHa/LoKr) + 텍스트 인코더
          LoRA(2개)를 지원하지만, TE/LyCORIS를 켜면 메모리 부담이 더 커집니다.
        </div>
      )}

      <form
        className="grid grid-cols-1 md:grid-cols-2 gap-4 rounded-lg border border-slate-800 bg-slate-900 p-4"
        onSubmit={submit}
      >
        <Field label="Dataset">
          <select
            className={inputCls}
            value={form.dataset_id}
            onChange={(e) => update("dataset_id", e.target.value)}
            required
          >
            <option value="">-- select --</option>
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name} ({d.image_count} imgs{d.caption_count > 0 ? `, ${d.caption_count} cap` : ""})
              </option>
            ))}
          </select>
        </Field>

        <Field label="Preset" hint={PRESETS[form.preset ?? "style"].hint}>
          <select
            className={inputCls}
            value={form.preset}
            onChange={(e) => applyPreset(e.target.value as Preset)}
          >
            {PRESET_ORDER.map((p) => (
              <option key={p} value={p}>
                {PRESETS[p].label}
              </option>
            ))}
          </select>
        </Field>

        <Field label="Base architecture">
          <select
            className={inputCls}
            value={form.arch}
            onChange={(e) => update("arch", e.target.value as Arch)}
          >
            <option value="sd15">SD 1.5 (8GB 권장)</option>
            <option value="sdxl">SDXL (실험적)</option>
          </select>
        </Field>

        <Field label="Adapter type" hint="loha/lokr는 PEFT 네이티브 추론 (SDXL도 지원)">
          <select
            className={inputCls}
            value={form.adapter_type}
            onChange={(e) => update("adapter_type", e.target.value as AdapterType)}
          >
            <option value="lora">LoRA</option>
            <option value="loha">LoHa (LyCORIS)</option>
            <option value="lokr">LoKr (LyCORIS)</option>
          </select>
        </Field>

        <div className="md:col-span-2">
          <Field label="Instance prompt" hint='예: "in sks style" 또는 "a photo of sks person"'>
            <input
              className={inputCls}
              value={form.instance_prompt ?? ""}
              onChange={(e) => update("instance_prompt", e.target.value)}
              required
            />
          </Field>
        </div>

        <Field label="Class prompt" hint="prior preservation 용 (선택)">
          <input
            className={inputCls}
            value={form.class_prompt ?? ""}
            onChange={(e) => update("class_prompt", e.target.value)}
            placeholder="a photo of person"
          />
        </Field>

        <Field label="Max train steps">
          <input
            type="number"
            min={1}
            max={5000}
            className={inputCls}
            value={form.max_train_steps}
            onChange={(e) => update("max_train_steps", Number(e.target.value))}
          />
        </Field>

        <Field label="Learning rate" hint="LoRA: 스타일 1e-4 / 캐릭터 5e-5">
          <input
            type="number"
            step={1e-5}
            className={inputCls}
            value={form.learning_rate}
            onChange={(e) => update("learning_rate", Number(e.target.value))}
          />
        </Field>

        <Field label="Resolution">
          <select
            className={inputCls}
            value={form.resolution}
            onChange={(e) => update("resolution", Number(e.target.value))}
          >
            <option value={256}>256</option>
            <option value={512}>512</option>
            <option value={768}>768</option>
            {isSdxl && <option value={1024}>1024 (OOM 위험)</option>}
          </select>
        </Field>

        <Field label="LoRA rank">
          <input
            type="number"
            min={1}
            max={128}
            className={inputCls}
            value={form.lora_rank}
            onChange={(e) => update("lora_rank", Number(e.target.value))}
          />
        </Field>

        <Field label="LoRA alpha" hint="보통 rank와 동일">
          <input
            type="number"
            min={1}
            max={128}
            className={inputCls}
            value={form.lora_alpha}
            onChange={(e) => update("lora_alpha", Number(e.target.value))}
          />
        </Field>

        {form.adapter_type === "lokr" && (
          <Field label="LoKr decompose factor" hint="-1=auto, 8/16 등">
            <input
              type="number"
              min={-1}
              max={64}
              className={inputCls}
              value={form.lokr_decompose_factor}
              onChange={(e) => update("lokr_decompose_factor", Number(e.target.value))}
            />
          </Field>
        )}

        <Field label="Mixed precision">
          <select
            className={inputCls}
            value={form.mixed_precision}
            onChange={(e) =>
              update("mixed_precision", e.target.value as "no" | "fp16" | "bf16")
            }
          >
            <option value="fp16">fp16</option>
            <option value="bf16">bf16</option>
            <option value="no">no</option>
          </select>
        </Field>

        <Field label="Min-SNR gamma" hint="비우면 비활성 (예: 5)">
          <input
            type="number"
            step={0.5}
            min={0}
            max={20}
            className={inputCls}
            value={form.snr_gamma ?? ""}
            onChange={(e) =>
              update("snr_gamma", e.target.value === "" ? null : Number(e.target.value))
            }
          />
        </Field>

        <Field label="Seed">
          <input
            type="number"
            className={inputCls}
            value={form.seed}
            onChange={(e) => update("seed", Number(e.target.value))}
          />
        </Field>

        <Field label="Captions / Text encoder">
          <Checkbox
            id="use_captions"
            checked={form.use_captions}
            onChange={(v) => update("use_captions", v)}
            label="이미지별 .txt 캡션 사용 (스타일)"
          />
          <Checkbox
            id="train_te"
            checked={form.train_text_encoder}
            onChange={(v) => update("train_text_encoder", v)}
            label={
              isSdxl
                ? "텍스트 인코더 LoRA (SDXL은 TE 2개 · 8GB OOM 위험↑)"
                : "텍스트 인코더 LoRA (캐릭터 품질↑)"
            }
          />
          {!isSdxl && (
            <Checkbox
              id="prior"
              checked={form.with_prior_preservation}
              onChange={(v) => update("with_prior_preservation", v)}
              label="Prior preservation"
            />
          )}
        </Field>

        <div className="md:col-span-2 flex items-center justify-end gap-3 pt-2">
          {start.isError && (
            <span className="text-xs text-rose-400">{(start.error as Error).message}</span>
          )}
          <button
            type="submit"
            disabled={!canSubmit}
            className="px-4 py-2 rounded bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-sm font-medium"
          >
            {start.isPending ? "Starting…" : "Start training"}
          </button>
        </div>
      </form>
    </div>
  );
}
