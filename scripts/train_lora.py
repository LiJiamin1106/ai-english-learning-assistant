#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""LoRA 微调 Qwen2.5-1.5B-Instruct（校级共享：雅思助教风格适配）。

用法（先激活 .venv）：
    .venv\\Scripts\\activate
    python scripts/train_lora.py

数据：data/finetune/train.jsonl（messages 格式，1201 条）。
硬件：RTX 2070（8GB，Turing 无 bf16 → 用 fp16）。
"""
import json
import os

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

# ---- 配置 ----
MODEL_ID = os.environ.get("MODEL_ID", "E:/models/Qwen2.5-1.5B-Instruct")
DATA_PATH = "data/finetune/train.jsonl"
OUTPUT_DIR = "models/qwen2.5-1.5b-lora"
MAX_SEQ_LENGTH = 1024
EPOCHS = 3
LR = 2e-4
BATCH_SIZE = 2
GRAD_ACCUM = 4  # 有效 batch = 2*4 = 8


def load_dataset(path: str) -> Dataset:
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    return Dataset.from_list(rows)


def main():
    print(f"加载模型 {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,  # RTX2070 无 bf16
        device_map="auto",
        trust_remote_code=True,
    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
        task_type="CAUSAL_LM",
    )

    # messages -> chat template 文本（system/user/assistant 已在数据里）
    def formatting_func(example):
        msgs = example["messages"]
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)

    args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        warmup_steps=10,
        lr_scheduler_type="cosine",
        fp16=True,  # Turing 无 bf16
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        optim="adamw_torch",
        gradient_checkpointing=True,  # 省显存
        report_to=[],  # 不接 wandb
        max_length=MAX_SEQ_LENGTH,
    )

    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=load_dataset(DATA_PATH),
        processing_class=tokenizer,
        formatting_func=formatting_func,
        peft_config=lora_config,
    )

    print(f"训练数据 {len(trainer.train_dataset)} 条，开始训练 ...")
    trainer.train()

    print(f"保存 LoRA 权重到 {OUTPUT_DIR} ...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("完成。")


if __name__ == "__main__":
    main()
