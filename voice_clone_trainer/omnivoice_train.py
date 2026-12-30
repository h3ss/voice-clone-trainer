"""Epoch-controlled OmniVoice training entry point for the voice-clone harness."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import torch

from omnivoice.training.builder import build_dataloaders, build_model_and_tokenizer
from omnivoice.training.checkpoint import TrainLogger
from omnivoice.training.config import TrainingConfig
from omnivoice.training.trainer import OmniTrainer, _to_device


def _tokenize_split(input_jsonl: str, manifest: str, tokenizer_path: str) -> None:
    """Create OmniVoice token shards once, before the training loop starts."""
    manifest_path = Path(manifest)
    if manifest_path.is_file():
        return
    output = manifest_path.parent
    env = os.environ.copy()
    command = [
        sys.executable, "-m", "omnivoice.scripts.extract_audio_tokens",
        "--input_jsonl", input_jsonl,
        "--tar_output_pattern", str(output / "audios/shard-%06d.tar"),
        "--jsonl_output_pattern", str(output / "txts/shard-%06d.jsonl"),
        "--tokenizer_path", tokenizer_path,
        "--nj_per_gpu", "1",
        "--loader_workers", "1",
        "--min_num_shards", "1",
        "--shuffle", "True",
    ]
    subprocess.run(command, check=True, env=env)


def _tokenize(harness: dict) -> None:
    data_config = json.loads(Path(harness["data_config"]).read_text(encoding="utf-8"))
    train_manifest = data_config["train"][0]["manifest_path"][0]
    _tokenize_split(harness["input_train_jsonl"], train_manifest, harness["tokenizer_path"])
    if data_config.get("dev"):
        _tokenize_split(
            harness["input_dev_jsonl"],
            data_config["dev"][0]["manifest_path"][0],
            harness["tokenizer_path"],
        )


class EpochOmniTrainer(OmniTrainer):
    """OmniTrainer with epoch boundaries and epoch-named checkpoints."""

    def _save_epoch_checkpoint(self, epoch: int) -> None:
        self.save_checkpoint(self.global_step)
        source = Path(self.config.output_dir) / f"checkpoint-{self.global_step}"
        target = Path(self.config.output_dir) / f"checkpoint-epoch-{epoch}"
        if source == target:
            return
        if target.exists():
            shutil.rmtree(target)
        source.rename(target)

    def train(self):
        max_epochs = self.config.max_epochs
        save_interval = self.config.save_epoch_interval
        eval_interval = self.config.eval_epoch_interval
        if self.config.resume_from_checkpoint:
            self.load_checkpoint(self.config.resume_from_checkpoint)
            match = re.search(r"checkpoint-epoch-(\d+)", self.config.resume_from_checkpoint)
            if match:
                self.epoch = int(match.group(1))
        if hasattr(self.train_dataloader.dataset, "set_epoch"):
            self.train_dataloader.dataset.set_epoch(self.epoch)

        train_logger = TrainLogger(self.accelerator, self.config.steps, self.config.logging_steps)
        train_logger.start(self.global_step)
        self.model.train()
        train_iterator = iter(self.train_dataloader)
        logging_start_time = time.time()
        logging_start_step = self.global_step
        tr_loss = torch.tensor(0.0).to(self.accelerator.device)
        logging_loss_scalar = 0.0

        while (
            self.epoch < max_epochs
            if max_epochs is not None
            else self.global_step < self.config.steps
        ):
            try:
                batch = next(train_iterator)
            except StopIteration:
                self.epoch += 1
                logger_info = f"Epoch {self.epoch} starting. Resetting dataloader..."
                if max_epochs is None or self.epoch < max_epochs:
                    print(logger_info, flush=True)
                if save_interval and self.epoch % save_interval == 0:
                    self._save_epoch_checkpoint(self.epoch)
                if eval_interval and self.epoch % eval_interval == 0:
                    self.evaluate()
                if max_epochs is not None and self.epoch >= max_epochs:
                    break
                if hasattr(self.train_dataloader.dataset, "set_epoch"):
                    self.train_dataloader.dataset.set_epoch(self.epoch)
                train_iterator = iter(self.train_dataloader)
                batch = next(train_iterator)

            batch = _to_device(batch, self.accelerator.device)
            with self.accelerator.accumulate(self.model):
                outputs = self.model(**batch)
                loss = outputs.loss
                tr_loss += loss.detach()
                self.accelerator.backward(loss)
                if self.accelerator.sync_gradients:
                    grad_norm = 0.0
                    if self.config.max_grad_norm > 0:
                        grad_norm = self.accelerator.clip_grad_norm_(
                            self.model.parameters(), self.config.max_grad_norm
                        )
                        grad_norm = grad_norm.item() if grad_norm is not None else 0.0
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1
                    current_lr = self.lr_scheduler.get_last_lr()[0]
                    train_logger.update(step=self.global_step, loss=loss.item(), lr=current_lr)
                    if self.global_step % self.config.logging_steps == 0:
                        elapsed = time.time() - logging_start_time
                        steps_per_sec = (
                            (self.global_step - logging_start_step) / elapsed
                            if elapsed > 0 else 0
                        )
                        tr_loss_scalar = self.accelerator.gather(tr_loss).mean().item()
                        current_interval_loss = tr_loss_scalar - logging_loss_scalar
                        avg_loss = current_interval_loss / (
                            self.config.logging_steps * self.config.gradient_accumulation_steps
                        )
                        logging_loss_scalar = tr_loss_scalar
                        train_logger.log_metrics(self.global_step, {
                            "train/loss": avg_loss,
                            "train/learning_rate": current_lr,
                            "train/grad_norm": grad_norm,
                            "train/epoch": self.epoch,
                            "train/steps_per_sec": steps_per_sec,
                        })
                        logging_start_time = time.time()
                        logging_start_step = self.global_step
                    if (
                        max_epochs is None
                        and self.eval_dataloader is not None
                        and self.global_step % self.config.eval_steps == 0
                    ):
                        self.evaluate()
                    if max_epochs is None and self.global_step % self.config.save_steps == 0:
                        self.save_checkpoint(self.global_step)

        if max_epochs is not None:
            if not save_interval or self.epoch == 0 or self.epoch % save_interval != 0:
                self._save_epoch_checkpoint(self.epoch)
        else:
            self.save_checkpoint(self.global_step)
        train_logger.close()
        self.accelerator.end_training()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harness-config", required=True)
    args = parser.parse_args(argv)
    harness = json.loads(Path(args.harness_config).read_text(encoding="utf-8"))
    _tokenize(harness)
    config = TrainingConfig.from_json(harness["train_config"])
    config.output_dir = harness["output_dir"]
    config.data_config = harness["data_config"]
    model, tokenizer = build_model_and_tokenizer(config)
    train_loader, eval_loader = build_dataloaders(config, tokenizer)
    trainer = EpochOmniTrainer(
        model=model,
        config=config,
        train_dataloader=train_loader,
        eval_dataloader=eval_loader,
        tokenizer=tokenizer,
    )
    trainer.train()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
