# -*- coding: utf-8 -*-
"""合并 + 质检微调数据集。用法：python merge_qc.py"""
import json, os, sys
from collections import Counter

os.chdir(os.path.dirname(os.path.abspath(__file__)))

files = [
    "train_part01.jsonl",
    "train_01_word.jsonl",
    "train_02_synonym.jsonl",
    "train_03_error.jsonl",
    "train_04_collocation.jsonl",
    "train_05_speaking.jsonl",
    "train_06_grammar.jsonl",
    "train_07_upgrade.jsonl",
]

EXPECTED_SYS = ("你是一名面向国际高中雅思班学生的英语学习助教。学生的雅思水平在 4.0–6.5 分之间。"
                "请用中文讲解，内容准确、结构清晰、例句难度适中。讲解辨析和纠错时，要点出中国学生容易犯的错误。")

all_rows = []
per_file = {}
sys_variants = set()
bad_lines = []
user_seen = {}   # user content -> first file/line
dup_users = 0
asst_seen = {}
dup_assts = 0

for f in files:
    if not os.path.exists(f):
        print(f"[缺失] {f}")
        continue
    n = 0
    for i, line in enumerate(open(f, encoding="utf-8"), 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            msgs = obj["messages"]
            roles = [m["role"] for m in msgs]
            assert roles == ["system", "user", "assistant"], roles
        except Exception as e:
            bad_lines.append((f, i, str(e)[:60]))
            continue
        sys_content = msgs[0]["content"]
        user_content = msgs[1]["content"]
        asst_content = msgs[2]["content"]
        sys_variants.add(sys_content)
        if user_content in user_seen:
            dup_users += 1
        else:
            user_seen[user_content] = f
        if asst_content in asst_seen:
            dup_assts += 1
        else:
            asst_seen[asst_content] = f
        all_rows.append(obj)
        n += 1
    per_file[f] = n

# 写入合并文件
with open("train.jsonl", "w", encoding="utf-8") as out:
    for obj in all_rows:
        out.write(json.dumps(obj, ensure_ascii=False) + "\n")

# 统计 assistant 长度
lens = [len(r["messages"][2]["content"]) for r in all_rows]

print("=" * 50)
print("各文件条数：")
for f, n in per_file.items():
    print(f"  {f:28s} {n}")
print("-" * 50)
print(f"总条数          : {len(all_rows)}")
print(f"坏行数          : {len(bad_lines)}")
for b in bad_lines[:10]:
    print("  坏行:", b)
print(f"系统提示变体数   : {len(sys_variants)}（应为 1）")
if len(sys_variants) == 1 and list(sys_variants)[0] == EXPECTED_SYS:
    print("系统提示         : 全部逐字一致 ✓")
else:
    print("系统提示         : ⚠️ 与预期不符，需检查")
print(f"重复 user 提问   : {dup_users}")
print(f"重复 assistant  : {dup_assts}")
print(f"assistant 长度   : min={min(lens)} max={max(lens)} avg={sum(lens)//len(lens)}")
print("已写入合并文件   : train.jsonl")
