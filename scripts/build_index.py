#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用 PyTorch 的 BGE 建雅思高频词向量索引，写入 SQLite（比 candle 的 CPU 前向快约 100 倍）。

流程：词频表(10000 词，跳过前 50 功能词) → 朗道英汉词典 lookup 释义 → BGE embedding → vectors 表。
"""
import bisect
import gzip
import sqlite3
import struct

import torch
from transformers import AutoModel, AutoTokenizer

EC_IDX = "stardict-langdao-ec-gb-2.4.2/langdao-ec-gb.idx"
EC_DICT = "stardict-langdao-ec-gb-2.4.2/langdao-ec-gb.dict.dz"
WORD_LIST = "data/english-10000.txt"
BGE_DIR = "models/bge-small-zh-v1.5"
DB = "vocab.db"


def load_ec_lookup():
    idx = open(EC_IDX, "rb").read()
    entries = []
    pos = 0
    while pos < len(idx):
        nul = idx.index(b"\x00", pos)
        word = idx[pos:nul].decode("utf-8", "ignore")
        offset, size = struct.unpack(">II", idx[nul + 1 : nul + 9])
        entries.append((word, offset, size))
        pos = nul + 9
    entries.sort(key=lambda e: e[0])
    words = [e[0] for e in entries]
    raw = gzip.open(EC_DICT, "rb").read()

    def lookup(w):
        i = bisect.bisect_left(words, w)
        if i < len(words) and words[i] == w:
            word, offset, size = entries[i]
            return word, raw[offset : offset + size].decode("utf-8", "ignore")
        return None

    return lookup


def main():
    ec = load_ec_lookup()

    tokenizer = AutoTokenizer.from_pretrained(BGE_DIR)
    model = AutoModel.from_pretrained(BGE_DIR)
    model.eval()

    freq_words = [l.strip() for l in open(WORD_LIST, encoding="utf-8")][50:]
    texts = []
    for w in freq_words:
        if w:
            r = ec(w)
            if r:
                texts.append(f"{r[0]} {r[1]}")

    db = sqlite3.connect(DB)
    db.execute("DELETE FROM vectors WHERE collection = 'core'")

    BATCH = 64
    count = 0
    for i in range(0, len(texts), BATCH):
        batch = texts[i : i + BATCH]
        inputs = tokenizer(
            batch, return_tensors="pt", padding=True, truncation=True, max_length=128
        )
        with torch.no_grad():
            out = model(**inputs)
        cls = torch.nn.functional.normalize(
            out.last_hidden_state[:, 0, :], p=2, dim=1
        )
        for text, vec in zip(batch, cls.numpy()):
            blob = struct.pack("<512f", *vec)
            db.execute(
                "INSERT INTO vectors (collection, user, text, vec) VALUES ('core', NULL, ?, ?)",
                (text, blob),
            )
            count += 1
    db.commit()
    db.close()
    print(f"建索引完成：{count} 词条")


if __name__ == "__main__":
    main()
