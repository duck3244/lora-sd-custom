"""
trainer_sdxl.py - SDXL LoRA 학습 루프 (3단계, 실험적)
SD1.5 trainer와 구조는 동일하나 SDXL added_cond_kwargs(time_ids/pooled)와
fp32 VAE 경로가 다르다.
"""

import gc
import logging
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

from config_sdxl import SDXLLoRAConfig
from dataset_sdxl import SDXLDataset, create_dataloader
from event_logger import EventLogger
from model_sdxl import SDXLLoRAModel


class SDXLLoRATrainer:
    def __init__(self, config: SDXLLoRAConfig, event_log_path=None):
        self.config = config
        self.global_step = 0
        self.events = EventLogger(event_log_path)
        os.makedirs(config.output_dir, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(os.path.join(config.output_dir, "training.log")),
                      logging.StreamHandler()])
        self.logger = logging.getLogger("sdxl-lora")

        set_seed(config.seed)
        self.accelerator = Accelerator(
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            mixed_precision=config.mixed_precision,
            log_with="tensorboard",
            project_dir=os.path.join(config.output_dir, "logs"))
        self.weight_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
                             "no": torch.float32}[config.mixed_precision]
        self.model = None
        self.optimizer = None
        self.lr_scheduler = None
        self.dataloader = None

    def setup(self):
        self.model = SDXLLoRAModel(self.config)
        self.model.load_components()
        self.model.add_adapters()
        self.model.enable_optimizations()
        self.model.cast_and_move(self.weight_dtype)
        self.model.set_train_mode()

        ds = SDXLDataset(self.config.instance_data_dir, self.config.instance_prompt,
                         self.config.resolution, self.config.center_crop,
                         self.config.random_flip, self.config.use_captions)
        self.dataloader = create_dataloader(ds, self.config.train_batch_size, self.config.num_workers)

        # 옵티마이저: UNet/TE에 서로 다른 LR (SDXL은 TE가 2개 → 같은 그룹으로)
        param_groups = [{
            "params": [p for p in self.model.unet.parameters() if p.requires_grad],
            "lr": self.config.learning_rate,
        }]
        if self.config.train_text_encoder:
            te_params = [p for p in self.model.text_encoder.parameters() if p.requires_grad]
            te_params += [p for p in self.model.text_encoder_2.parameters() if p.requires_grad]
            param_groups.append({"params": te_params, "lr": self.config.text_encoder_lr})

        if self.config.use_8bit_adam:
            try:
                import bitsandbytes as bnb
                opt_cls = bnb.optim.AdamW8bit
            except ImportError:
                opt_cls = torch.optim.AdamW
        else:
            opt_cls = torch.optim.AdamW
        self.optimizer = opt_cls(param_groups, betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8)
        self.lr_scheduler = get_scheduler(
            self.config.lr_scheduler, optimizer=self.optimizer,
            num_warmup_steps=self.config.lr_warmup_steps * self.config.gradient_accumulation_steps,
            num_training_steps=self.config.max_train_steps * self.config.gradient_accumulation_steps)

        if self.config.train_text_encoder:
            (self.model.unet, self.model.text_encoder, self.model.text_encoder_2,
             self.optimizer, self.dataloader, self.lr_scheduler) = self.accelerator.prepare(
                self.model.unet, self.model.text_encoder, self.model.text_encoder_2,
                self.optimizer, self.dataloader, self.lr_scheduler)
        else:
            (self.model.unet, self.optimizer, self.dataloader,
             self.lr_scheduler) = self.accelerator.prepare(
                self.model.unet, self.optimizer, self.dataloader, self.lr_scheduler)

    def compute_loss(self, batch) -> torch.Tensor:
        ns = self.model.noise_scheduler
        # VAE는 fp32로 인코딩 후 latent를 weight_dtype으로
        pixel_values = batch["pixel_values"].to(self.model.device, dtype=self.model.vae_dtype)
        with torch.no_grad():
            latents = self.model.vae.encode(pixel_values).latent_dist.sample()
            latents = latents * self.model.vae.config.scaling_factor
            latents = latents.to(self.weight_dtype)

        noise = torch.randn_like(latents)
        bsz = latents.shape[0]
        timesteps = torch.randint(0, ns.config.num_train_timesteps, (bsz,),
                                  device=latents.device).long()
        noisy = ns.add_noise(latents, noise, timesteps)

        prompt_embeds, pooled = self.model.encode_prompt(batch["prompts"], self.weight_dtype)
        time_ids = self.model.compute_time_ids(bsz, self.weight_dtype)
        added = {"text_embeds": pooled, "time_ids": time_ids}

        model_pred = self.model.unet(noisy, timesteps, prompt_embeds,
                                     added_cond_kwargs=added).sample

        if ns.config.prediction_type == "epsilon":
            target = noise
        elif ns.config.prediction_type == "v_prediction":
            target = ns.get_velocity(latents, noise, timesteps)
        else:
            raise ValueError(f"Unknown prediction_type {ns.config.prediction_type}")
        return F.mse_loss(model_pred.float(), target.float(), reduction="mean")

    def train(self):
        start = time.time()
        try:
            self.setup()
            self.logger.info(f"Start SDXL LoRA: steps={self.config.max_train_steps}, "
                             f"rank={self.config.lora_rank}, res={self.config.resolution}")
            self.events.emit("started", max_train_steps=self.config.max_train_steps,
                             adapter_type=self.config.adapter_type, output_dir=self.config.output_dir,
                             instance_prompt=self.config.instance_prompt)
            progress = tqdm(range(self.config.max_train_steps),
                            disable=not self.accelerator.is_local_main_process)
            running = 0.0
            done = False
            accum_models = [self.model.unet] + (
                [self.model.text_encoder, self.model.text_encoder_2]
                if self.config.train_text_encoder else [])
            while not done:
                for batch in self.dataloader:
                    with self.accelerator.accumulate(*accum_models):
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
                        self.events.emit("step", step=self.global_step, loss=float(loss_val),
                                         lr=float(self.lr_scheduler.get_last_lr()[0]),
                                         max_steps=self.config.max_train_steps,
                                         elapsed=time.time() - start)
                        if self.global_step % 25 == 0:
                            avg = running / 25
                            self.logger.info(f"step {self.global_step}/{self.config.max_train_steps} "
                                             f"loss={avg:.4f} lr={self.lr_scheduler.get_last_lr()[0]:.2e}")
                            self.accelerator.log({"loss": avg}, step=self.global_step)
                            running = 0.0
                        if self.global_step % self.config.checkpointing_steps == 0:
                            self.save_checkpoint()
                        if self.global_step % 20 == 0:
                            torch.cuda.empty_cache()
                        if self.global_step >= self.config.max_train_steps:
                            done = True
                            break
            self.save_final()
            self.logger.info(f"SDXL training done in {time.time()-start:.1f}s")
            self.events.emit("completed", step=self.global_step, elapsed=time.time() - start,
                             output_dir=self.config.output_dir)
            self.accelerator.end_training()
        except Exception as e:
            self.logger.exception("SDXL training failed")
            self.events.emit("error", step=self.global_step, error=str(e),
                             error_type=type(e).__name__)
            raise
        finally:
            self.events.close()

    def _unwrapped_te(self):
        """TE LoRA 학습 시 unwrap된 (te, te2)를, 아니면 (None, None)을 반환."""
        if not self.config.train_text_encoder:
            return None, None
        return (self.accelerator.unwrap_model(self.model.text_encoder),
                self.accelerator.unwrap_model(self.model.text_encoder_2))

    def save_checkpoint(self):
        if not self.accelerator.is_main_process:
            return
        ckpt = Path(self.config.output_dir) / f"checkpoint-{self.global_step}"
        te, te2 = self._unwrapped_te()
        self.model.save_adapter(str(ckpt),
                                unet_module=self.accelerator.unwrap_model(self.model.unet),
                                text_encoder_module=te, text_encoder_2_module=te2)
        limit = self.config.checkpoints_total_limit
        if limit:
            ckpts = sorted((d for d in Path(self.config.output_dir).iterdir()
                            if d.is_dir() and d.name.startswith("checkpoint-")),
                           key=lambda d: int(d.name.split("-")[1]))
            for old in ckpts[:-limit]:
                shutil.rmtree(old)

    def save_final(self):
        self.accelerator.wait_for_everyone()
        if not self.accelerator.is_main_process:
            return
        te, te2 = self._unwrapped_te()
        self.model.save_adapter(self.config.output_dir,
                                unet_module=self.accelerator.unwrap_model(self.model.unet),
                                text_encoder_module=te, text_encoder_2_module=te2)
        gc.collect()
