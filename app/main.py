"""FastAPI 后端：提供图片上传识别、分类判定与依据检索、多轮问答接口。"""
from __future__ import annotations

import os
import shutil
import tempfile

from fastapi import FastAPI, File, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import prompts, rag, vision

app = FastAPI(title="生活垃圾图像识别与投放规则问答系统")

HISTORY: list[dict] = []


class AskRequest(BaseModel):
    question: str


@app.get("/api/health")
def health():
    return {"status": "ok", "model": vision.VISION_MODEL}


@app.post("/api/recognize")
async def recognize(file: UploadFile = File(...)):
    """上传图片 -> 识别类别 -> 检索依据 -> 返回结构化结果。"""
    suffix = os.path.splitext(file.filename or "")[1] or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        result = vision.recognize(tmp_path)
        predicted = result["predicted"]
        hits = rag.search(f"{predicted or ''} {vision.CLASS_CN.get(predicted, '')}")
        context = "；".join(h["text"] for h in hits)
        answer = {
            "识别结果": result["raw"] or "未能识别",
            "类别归属": vision.CLASS_CN.get(predicted, predicted or "未知"),
            "判定依据": context or "暂无匹配条款",
            "投放建议": hits[0]["text"] if hits else "请咨询当地分类管理部门",
            "latency_sec": result["latency_sec"],
            "model": result["model"],
        }
        HISTORY.append({"role": "assistant", "content": answer, "category": predicted})
        return answer
    finally:
        os.unlink(tmp_path)


@app.post("/api/ask")
def ask(req: AskRequest):
    """多轮追问：优先按知识库检索条款作答；未命中时回退到最近一次识别结果。"""
    last = next((h for h in reversed(HISTORY) if h.get("category")), None)
    category = last["category"] if last else None
    hits = rag.search(req.question)
    if hits:
        best = hits[0]
        category = best.get("category") or category
        basis = f"{best['text']}（来源：{best['source']}）"
        reply = best["text"]
    else:
        basis = "暂无匹配条款"
        reply = (last["content"]["投放建议"] if last else
                 "知识库暂未收录该问题，请尝试询问具体物品（如“奶茶杯怎么投”）。")
    answer = {
        "问题": req.question,
        "相关类别": vision.CLASS_CN.get(category, category or "未识别"),
        "依据": basis,
        "回答": reply,
    }
    HISTORY.append({"role": "user", "content": req.question})
    HISTORY.append({"role": "assistant", "content": answer})
    return answer


# 静态前端（若存在）
STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
if os.path.isdir(STATIC_DIR):
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
