"""多模态识别模块：调用本地 Ollama 视觉语言模型识别垃圾图像。

默认模型 qwen3-vl:4b，可通过环境变量 OLLAMA_VISION_MODEL 覆盖。
对外暴露 recognize(image_path, with_rag_context=None) -> dict。
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import urllib.request

from PIL import Image

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "qwen3-vl:4b")

CLASSES = ["glass", "paper", "cardboard", "plastic", "metal", "trash"]
CLASS_CN = {
    "glass": "玻璃", "paper": "纸张", "cardboard": "纸板",
    "plastic": "塑料", "metal": "金属", "trash": "其他垃圾",
    # 以下三类用于知识库检索（追问时可能命中厨余/有害/织物条款）
    "kitchen": "厨余垃圾", "hazardous": "有害垃圾", "textile": "织物",
}

SYSTEM_PROMPT = (
    "图中物品属于哪类垃圾？"
    "glass/paper/cardboard/plastic/metal/trash 直接回答一个英文词。"
)


def _encode_image(path: str, max_side: int = 512) -> str:
    """读取图片、按比例缩放到 max_side 以内、转 base64。"""
    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_class(text: str) -> str | None:
    """从模型输出中抽取类别词。

    qwen3-vl 是思考型模型，答案往往出现在 thinking 的末尾，
    因此取最后一次出现的类别词作为结论（更接近最终判断）。
    """
    low = text.lower()
    hits = [(low.rfind(c), c) for c in CLASSES]
    pos, cls = max(hits)
    if pos >= 0:
        return cls
    # 中文兜底
    zh_map = {"玻璃": "glass", "纸板": "cardboard", "纸": "paper",
              "塑料": "plastic", "金属": "metal", "其他": "trash"}
    for zh, en in zh_map.items():
        if zh in text:
            return en
    return None


def recognize(image_path: str, timeout: int = 300, max_side: int = 512) -> dict:
    """识别单张图片，返回 {raw, predicted, latency_sec, model}。"""
    b64 = _encode_image(image_path, max_side)
    payload = {
        "model": VISION_MODEL,
        "prompt": SYSTEM_PROMPT,
        "images": [b64],
        "stream": False,
        "options": {"temperature": 0, "num_predict": 80},
    }
    req = urllib.request.Request(
        f"{OLLAMA_HOST}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    latency = time.time() - t0
    # 思考型模型：response 可能为空，答案在 thinking 中
    raw = (data.get("response") or "").strip()
    thinking = (data.get("thinking") or "").strip()
    combined = (thinking + "\n" + raw).strip()
    result_text = raw if _parse_class(raw) else combined
    return {
        "raw": result_text[-200:],
        "predicted": _parse_class(result_text),
        "latency_sec": round(latency, 3),
        "model": VISION_MODEL,
    }


if __name__ == "__main__":
    import sys
    print(json.dumps(recognize(sys.argv[1]), ensure_ascii=False, indent=2))
