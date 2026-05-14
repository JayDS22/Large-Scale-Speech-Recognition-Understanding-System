"""Fine-tune Whisper on People's Speech.

Standalone script that uses Hugging Face Transformers + the streaming
``datasets`` API so the full 30k-hour corpus is never materialised on
disk. Designed to be launched with ``accelerate`` or plain ``python``.

    accelerate launch -m speech_understanding.training.fine_tune \
        --output-dir runs/whisper-ps-small \
        --model-name openai/whisper-small \
        --config clean \
        --max-train-steps 4000

The script intentionally has *no* implicit defaults beyond what is sensible
for a single-GPU developer run; production runs should set batch size,
gradient accumulation and learning-rate schedule explicitly.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    model_name: str = "openai/whisper-small"
    dataset_name: str = "MLCommons/peoples_speech"
    dataset_config: str = "clean"
    train_split: str = "train"
    eval_split: str = "validation"
    output_dir: str = "runs/whisper-peoples-speech"
    language: str = "en"
    task: str = "transcribe"
    max_train_steps: int = 4000
    eval_steps: int = 500
    save_steps: int = 1000
    logging_steps: int = 50
    learning_rate: float = 1e-5
    warmup_steps: int = 200
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 2
    fp16: bool = True
    audio_column: str = "audio"
    text_column: str = "text"
    max_input_seconds: int = 30


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser()
    cfg = TrainConfig()
    for field_name, default in cfg.__dict__.items():
        arg_type = type(default)
        parser.add_argument(
            f"--{field_name.replace('_', '-')}",
            type=arg_type if arg_type is not bool else _str2bool,
            default=default,
        )
    namespace = parser.parse_args()
    return TrainConfig(**vars(namespace))


def _str2bool(value: str) -> bool:
    return str(value).lower() in {"1", "true", "yes", "y"}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s :: %(message)s")
    cfg = parse_args()

    # Heavy imports kept inside ``main`` so that ``python -m`` is fast and the
    # tests can import the module without dragging in torch/transformers.
    import torch
    from datasets import load_dataset
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperFeatureExtractor,
        WhisperForConditionalGeneration,
        WhisperProcessor,
        WhisperTokenizer,
    )

    log.info("loading processor for %s", cfg.model_name)
    feature_extractor = WhisperFeatureExtractor.from_pretrained(cfg.model_name)
    tokenizer = WhisperTokenizer.from_pretrained(cfg.model_name, language=cfg.language, task=cfg.task)
    processor = WhisperProcessor.from_pretrained(cfg.model_name, language=cfg.language, task=cfg.task)
    model = WhisperForConditionalGeneration.from_pretrained(cfg.model_name)
    model.generation_config.language = cfg.language
    model.generation_config.task = cfg.task
    model.generation_config.forced_decoder_ids = None

    train_ds = load_dataset(cfg.dataset_name, cfg.dataset_config, split=cfg.train_split, streaming=True)
    eval_ds = load_dataset(cfg.dataset_name, cfg.dataset_config, split=cfg.eval_split, streaming=True)

    def _prepare(batch):
        audio = batch[cfg.audio_column]
        features = feature_extractor(audio["array"], sampling_rate=audio["sampling_rate"]).input_features[0]
        labels = tokenizer(batch[cfg.text_column]).input_ids
        return {"input_features": features, "labels": labels}

    train_ds = train_ds.map(_prepare, remove_columns=[cfg.audio_column, cfg.text_column])
    eval_ds = eval_ds.map(_prepare, remove_columns=[cfg.audio_column, cfg.text_column])

    data_collator = _DataCollator(processor=processor)

    args = Seq2SeqTrainingArguments(
        output_dir=cfg.output_dir,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_steps=cfg.warmup_steps,
        max_steps=cfg.max_train_steps,
        gradient_checkpointing=True,
        fp16=cfg.fp16 and torch.cuda.is_available(),
        evaluation_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_steps=cfg.save_steps,
        logging_steps=cfg.logging_steps,
        predict_with_generate=True,
        generation_max_length=225,
        report_to=["tensorboard"],
        save_total_limit=3,
        push_to_hub=False,
        load_best_model_at_end=False,
        remove_unused_columns=False,
    )

    trainer = Seq2SeqTrainer(
        args=args,
        model=model,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=data_collator,
        tokenizer=processor.feature_extractor,
    )

    log.info("starting training: model=%s steps=%d", cfg.model_name, cfg.max_train_steps)
    trainer.train()
    trainer.save_model(cfg.output_dir)
    processor.save_pretrained(cfg.output_dir)
    log.info("done. checkpoint written to %s", cfg.output_dir)


class _DataCollator:
    """Pads input_features and labels independently (Whisper convention)."""

    def __init__(self, processor) -> None:
        self.processor = processor

    def __call__(self, features):
        import torch

        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


if __name__ == "__main__":
    main()
