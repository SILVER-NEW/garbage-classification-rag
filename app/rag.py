"""RAG 检索模块：从本地分类标准知识库检索相关条款。

为避免额外依赖，采用基于字符 n-gram 的轻量向量检索（TF-IDF + 余弦相似度）。
知识库文件放在 data/knowledge/ 下，每行一条条款，格式：类别|条款文本|来源。
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter

KB_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "knowledge")


def _tokenize(text: str):
    """中文按 2-gram，英文按单词切分。"""
    text = text.lower()
    words = re.findall(r"[a-z]+|\d+", text)
    zh = re.findall(r"[\u4e00-\u9fff]+", text)
    grams = []
    for seg in zh:
        grams += [seg[i:i + 2] for i in range(len(seg) - 1)] or [seg]
    return words + grams


def load_knowledge() -> list[dict]:
    docs = []
    if not os.path.isdir(KB_DIR):
        return docs
    for fn in sorted(os.listdir(KB_DIR)):
        if not fn.endswith(".txt"):
            continue
        with open(os.path.join(KB_DIR, fn), encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("|")
                if len(parts) >= 2:
                    docs.append({
                        "category": parts[0].strip(),
                        "text": parts[1].strip(),
                        "source": parts[2].strip() if len(parts) > 2 else fn,
                    })
    return docs


def _tfidf_vectors(docs: list[dict], query: str):
    corpus = [_tokenize(d["text"]) for d in docs]
    q = _tokenize(query)
    df = Counter()
    for toks in corpus:
        df.update(set(toks))
    n = len(docs)

    def vec(toks):
        tf = Counter(toks)
        v = {}
        for t, c in tf.items():
            idf = math.log((n + 1) / (df.get(t, 0) + 1)) + 1
            v[t] = (1 + math.log(c)) * idf
        return v

    return [vec(t) for t in corpus], vec(q)


def search(query: str, top_k: int = 2) -> list[dict]:
    """返回与 query 最相关的 top_k 条知识库条款。"""
    docs = load_knowledge()
    if not docs:
        return []
    doc_vecs, q_vec = _tfidf_vectors(docs, query)
    scored = []
    for d, dv in zip(docs, doc_vecs):
        if not dv or not q_vec:
            continue
        dot = sum(w * q_vec.get(t, 0) for t, w in dv.items())
        na = math.sqrt(sum(w * w for w in dv.values()))
        nb = math.sqrt(sum(w * w for w in q_vec.values()))
        sim = dot / (na * nb) if na and nb else 0.0
        scored.append((sim, d))
    scored.sort(key=lambda x: -x[0])
    return [d for s, d in scored[:top_k] if s > 0]


if __name__ == "__main__":
    import json
    print(json.dumps(search("塑料瓶 饮料瓶 可回收"), ensure_ascii=False, indent=2))
