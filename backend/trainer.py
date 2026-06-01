"""
trainer.py - SD 1.5 LoRA 학습 루프
Accelerate 기반. LoRA 어댑터만 학습/저장. 선택적 prior-preservation,
Min-SNR loss 가중, 검증 이미지 생성, 어댑터 체크포인트 회전.
"""

import gc
import logging
import math
import os
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from diffusers.optimization import get_scheduler
from tqdm.auto import tqdm

from config import LoRAConfig
from dataset import LoRADataset, create_dataloader
from event_logger import EventLogger
from model import LoRAModel


class LoRATrainer:
    def __init__(self, config: LoRAConfig, event_log_path=None):
        self.config = config
        self.global_step = 0
        self.start_time = None
        self.events = EventLogger(event_log_path)

        os.makedirs(config.output_dir, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[
                logging.FileHandler(os.path.join(config.output_dir, "training.log")),
                logging.StreamHandler(),
            ],
        )
        self.logger = logging.getLogger("lora-trainer")

        set_seed(config.seed)
        self.accelerator = Accelerator(
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            mixed_precision=config.mixed_precision,
            log_with="tensorboard",
            project_dir=os.path.join(config.output_dir, "logs"),
        )
        self.weight_dtype = {
            "fp16": torch.float16, "bf16": torch.bfloat16, "no": torch.float32
        }[config.mixed_precision]

        self.model: LoRAModel = None
        self.optimizer = None
        self.lr_scheduler = None
        self.dataloader = None

    # ── 셋업 ──────────────────────────────────────────────
    def setup(self) -> None:
        self.model = LoRAModel(self.config)
        self.model.load_components()
        self.model.add_adapters()
        self.model.enable_optimizations()
        self.model.cast_and_move(self.weight_dtype)
        self.model.set_train_mode()

        dataset = LoRADataset(
            instance_data_root=self.config.instance_data_dir,
            instance_prompt=self.config.instance_prompt,
            tokenizer=self.model.tokenizer,
            resolution=self.config.resolution,
            center_crop=self.config.center_crop,
            random_flip=self.config.random_flip,
            use_captions=self.config.use_captions,
            class_data_root=self.config.class_data_dir if self.config.with_prior_preservation else None,
            class_prompt=self.config.class_prompt if self.config.with_prior_preservation else None,
        )
        self.dataloader = create_dataloader(
            dataset, self.config.train_batch_size, self.config.num_workers,
            with_prior=self.config.with_prior_preservation,
        )

        # 옵티마이저: UNet/TE에 서로 다른 LR 적용
        param_groups = [{
            "params": [p for p in self.model.unet.parameters() if p.requires_grad],
            "lr": self.config.learning_rate,
        }]
        if self.config.train_text_encoder:
            param_groups.append({
                "params": [p for p in self.model.text_encoder.parameters() if p.requires_grad],
                "lr": self.config.text_encoder_lr,
            })

        if self.config.use_8bit_adam:
            try:
                import bitsandbytes as bnb
                opt_cls = bnb.optim.AdamW8bit
            except ImportError:
                self.logger.warning("bitsandbytes unavailable; using AdamW")
                opt_cls = torch.optim.AdamW
        else:
            opt_cls = torch.optim.AdamW
        self.optimizer = opt_cls(param_groups, betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8)

        self.lr_scheduler = get_scheduler(
            self.config.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=self.config.lr_warmup_steps * self.config.gradient_accumulation_steps,
            num_training_steps=self.config.max_train_steps * self.config.gradient_accumulation_steps,
        )

        if self.config.train_text_encoder:
            (self.model.unet, self.model.text_encoder, self.optimizer,
             self.dataloader, self.lr_scheduler) = self.accelerator.prepare(
                self.model.unet, self.model.text_encoder, self.optimizer,
                self.dataloader, self.lr_scheduler)
        else:
            (self.model.unet, self.optimizer, self.dataloader,
             self.lr_scheduler) = self.accelerator.prepare(
                self.model.unet, self.optimizer, self.dataloader, self.lr_scheduler)

    # ── 손실 ──────────────────────────────────────────────
    def _snr_weights(self, timesteps):
        """Min-SNR-gamma loss 가중 (선택)"""
        alphas_cumprod = self.model.noise_scheduler.alphas_cumprod.to(timesteps.device)
        sqrt_acp = alphas_cumprod[timesteps] ** 0.5
        sqrt_1m = (1 - alphas_cumprod[timesteps]) ** 0.5
        snr = (sqrt_acp / sqrt_1m) ** 2
        gamma = self.config.snr_gamma
        return (torch.stack([snr, gamma * torch.ones_like(snr)], dim=1).min(dim=1)[0] / snr)

    def compute_loss(self, batch) -> torch.Tensor:
        device = self.accelerator.device
        ns = self.model.noise_scheduler

        pixel_values = batch["pixel_values"].to(device=device, dtype=self.weight_dtype)
        with torch.no_grad():
            latents = self.model.vae.encode(pixel_values).latent_dist.sample()
            latents = latents * self.model.vae.config.scaling_factor

        noise = torch.randn_like(latents)
        bsz = latents.shape[0]
        timesteps = torch.randint(0, ns.config.num_train_timesteps, (bsz,), device=device).long()
        noisy = ns.add_noise(latents, noise, timesteps)

        enc_input = batch["input_ids"].to(device)
        encoder_hidden = self.model.text_encoder(enc_input)[0].to(dtype=self.weight_dtype)

        model_pred = self.model.unet(noisy, timesteps, encoder_hidden).sample

        if ns.config.prediction_type == "epsilon":
            target = noise
        elif ns.config.prediction_type == "v_prediction":
            target = ns.get_velocity(latents, noise, timesteps)
        else:
            raise ValueError(f"Unknown prediction_type {ns.config.prediction_type}")

        if self.config.with_prior_preservation:
            # collate가 [instance..., class...] 순으로 쌓음 → 절반씩 분리
            model_pred, prior_pred = model_pred.chunk(2)
            target, prior_target = target.chunk(2)
            loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
            prior_loss = F.mse_loss(prior_pred.float(), prior_target.float(), reduction="mean")
            return loss + self.config.prior_loss_weight * prior_loss

        if self.config.snr_gamma is not None:
            w = self._snr_weights(timesteps)
            loss = F.mse_loss(model_pred.float(), target.float(), reduction="none")
            loss = (loss.mean(dim=list(range(1, len(loss.shape)))) * w).mean()
        else:
            loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
        return loss

    # ── 학습 ──────────────────────────────────────────────
    def train(self) -> None:
        self.start_time = time.time()
        try:
            self.setup()
            self.logger.info(
                f"Start LoRA training: steps={self.config.max_train_steps}, "
                f"rank={self.config.lora_rank}, lr={self.config.learning_rate}, "
                f"train_te={self.config.train_text_encoder}, captions={self.config.use_captions}"
            )
            self.events.emit("started", max_train_steps=self.config.max_train_steps,
                             adapter_type=self.config.adapter_type,
                             output_dir=self.config.output_dir,
                             instance_prompt=self.config.instance_prompt)

            progress = tqdm(range(self.config.max_train_steps),
                            disable=not self.accelerator.is_local_main_process)
            running = 0.0
            done = False
            models_to_accum = [self.model.unet] + (
                [self.model.text_encoder] if self.config.train_text_encoder else [])

            while not done:
                for batch in self.dataloader:
                    with self.accelerator.accumulate(*models_to_accum):
                        loss = self.compute_loss(batch)
                        self.accelerator.backward(loss)
                        if self.accelerator.sync_gradients:
                            self.accelerator.clip_grad_norm_(
                                self.model.trainable_parameters(), self.config.max_grad_norm)
                        self.optimizer.step()
                        self.lr_scheduler.step()
                        self.optimizer.zero_grad(set_to_none=True)

                    if self.accelerator.sync_gradients:
                        self.global_step += 1
                        progress.update(1)
                        loss_val = loss.detach().item()
                        running += loss_val
                        lr_now = self.lr_scheduler.get_last_lr()[0]
                        self.events.emit("step", step=self.global_step, loss=float(loss_val),
                                         lr=float(lr_now), max_steps=self.config.max_train_steps,
                                         elapsed=time.time() - self.start_time)

                        if self.global_step % 25 == 0:
                            avg = running / 25
                            self.logger.info(f"step {self.global_step}/{self.config.max_train_steps} "
                                             f"loss={avg:.4f} lr={lr_now:.2e}")
                            self.accelerator.log({"loss": avg, "lr": lr_now}, step=self.global_step)
                            running = 0.0

                        if self.global_step % self.config.validation_steps == 0:
                            self.validate()
                        if self.global_step % self.config.checkpointing_steps == 0:
                            self.save_checkpoint()
                            self.events.emit("checkpoint", step=self.global_step)
                        if self.global_step % 20 == 0:
                            torch.cuda.empty_cache()

                        if self.global_step >= self.config.max_train_steps:
                            done = True
                            break

            self.save_final()
            elapsed = time.time() - self.start_time
            self.logger.info(f"Training done in {elapsed:.1f}s")
            self.events.emit("completed", step=self.global_step, elapsed=elapsed,
                             output_dir=self.config.output_dir)
            self.accelerator.end_training()
        except Exception as e:
            self.logger.exception("Training failed")
            self.events.emit("error", step=self.global_step, error=str(e),
                             error_type=type(e).__name__)
            raise
        finally:
            self.events.close()

    # ── 검증 / 저장 ───────────────────────────────────────
    @torch.no_grad()
    def validate(self) -> None:
        if not self.accelerator.is_main_process:
            return
        self.logger.info("Running validation...")
        try:
            from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
            pipe = StableDiffusionPipeline.from_pretrained(
                self.config.pretrained_model_name_or_path,
                unet=self.accelerator.unwrap_model(self.model.unet),
                text_encoder=self.accelerator.unwrap_model(self.model.text_encoder),
                vae=self.model.vae,
                safety_checker=None, requires_safety_checker=False,
                torch_dtype=self.weight_dtype,
            )
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
            pipe = pipe.to(self.accelerator.device)
            pipe.set_progress_bar_config(disable=True)

            val_dir = Path(self.config.output_dir) / "validation"
            val_dir.mkdir(exist_ok=True)
            gen = torch.Generator(device=self.accelerator.device).manual_seed(self.config.seed)
            # UNet은 base=fp16 + LoRA=fp32 혼합 정밀도라 그냥 forward하면
            # "Input type (float) and bias type (Half)" 충돌. autocast로 감싼다.
            for i in range(self.config.num_validation_images):
                with torch.autocast(self.accelerator.device.type, dtype=self.weight_dtype,
                                    enabled=(self.weight_dtype != torch.float32)):
                    img = pipe(self.config.validation_prompt, num_inference_steps=25,
                               guidance_scale=7.5, generator=gen).images[0]
                img.save(val_dir / f"step{self.global_step:06d}_{i:02d}.png")
            del pipe
        except Exception as e:
            self.logger.error(f"Validation failed: {e}")
        finally:
            torch.cuda.empty_cache(); gc.collect()

    def save_checkpoint(self) -> None:
        if not self.accelerator.is_main_process:
            return
        ckpt = Path(self.config.output_dir) / f"checkpoint-{self.global_step}"
        self.model.save_adapter(
            str(ckpt),
            unet_module=self.accelerator.unwrap_model(self.model.unet),
            text_encoder_module=self.accelerator.unwrap_model(self.model.text_encoder),
        )
        self._rotate_checkpoints()

    def _rotate_checkpoints(self) -> None:
        limit = self.config.checkpoints_total_limit
        if not limit:
            return
        ckpts = sorted(
            (d for d in Path(self.config.output_dir).iterdir()
             if d.is_dir() and d.name.startswith("checkpoint-")),
            key=lambda d: int(d.name.split("-")[1]),
        )
        for old in ckpts[:-limit]:
            shutil.rmtree(old)
            self.logger.info(f"Removed old checkpoint {old.name}")

    def save_final(self) -> None:
        self.accelerator.wait_for_everyone()
        if not self.accelerator.is_main_process:
            return
        self.model.save_adapter(
            self.config.output_dir,
            unet_module=self.accelerator.unwrap_model(self.model.unet),
            text_encoder_module=self.accelerator.unwrap_model(self.model.text_encoder),
        )
        self.logger.info(f"Final LoRA adapter saved to {self.config.output_dir}")
