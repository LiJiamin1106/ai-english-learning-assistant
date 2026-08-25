#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""合并 LoRA 到 base，输出完整 fp16 模型（供 candle 加载）。"""
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "E:/models/Qwen2.5-1.5B-Instruct"
LORA = "models/qwen2.5-1.5b-lora"
OUT = "models/qwen2.5-1.5b-merged"

print("加载 base + LoRA ...")
tokenizer = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype="float16")
model = PeftModel.from_pretrained(model, LORA)
model = model.merge_and_unload()

print(f"保存合并模型到 {OUT} ...")
model.save_pretrained(OUT)
tokenizer.save_pretrained(OUT)
print("完成。")
