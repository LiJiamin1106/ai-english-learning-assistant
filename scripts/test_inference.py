#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""加载 base + LoRA，测几个问题看微调效果。"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "E:/models/Qwen2.5-1.5B-Instruct"
LORA = "models/qwen2.5-1.5b-lora"

SYSTEM = ("你是一名面向国际高中雅思班学生的英语学习助教。学生的雅思水平在 4.0–6.5 分之间。"
          "请用中文讲解，内容准确、结构清晰、例句难度适中。讲解辨析和纠错时，要点出中国学生容易犯的错误。")

questions = [
    "important 和 crucial 有什么区别？",
    "I am agree with you 这句话对吗？",
    "写作里总是用 good，怎么换成更高级的词？",
]

print("加载模型 ...")
tokenizer = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, LORA)
model.eval()
print("加载完成。\n")

for q in questions:
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": q},
    ]
    prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )
    answer = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print("=" * 60)
    print("Q:", q)
    print("A:", answer.strip())
    print()
