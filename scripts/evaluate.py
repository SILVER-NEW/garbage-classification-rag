"""评测脚本：对评测集跑分类，计算指标，生成 A/B 消融结果与图表。

用法：
  python scripts/evaluate.py --build-eval            # 从 TrashNet 构建 20 条评测集
  python scripts/evaluate.py --run                   # 跑完整评测（A/B 两组）
  python scripts/evaluate.py --run --limit 5         # 只跑前 5 条（冒烟测试）
  python scripts/evaluate.py --report                # 根据已有结果生成表格与图

所有结果来自真实模型推理，脚本不生成任何虚构数值。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app import vision, rag  # noqa: E402

DATA_DIR = os.path.join(ROOT, "data")
EVAL_SET = os.path.join(DATA_DIR, "eval_set.jsonl")
RESULTS = os.path.join(ROOT, "results")
METRICS_CSV = os.path.join(RESULTS, "metrics.csv")
RAW_JSONL = os.path.join(RESULTS, "predictions.jsonl")

TRASHNET_DIR = os.path.join(DATA_DIR, "dataset-resized")
CLASSES = ["glass", "paper", "cardboard", "plastic", "metal", "trash"]
# 每类抽取数量：正常 12（每类2）+ 边界 5 + 失败 3 = 20
NORMAL_PER_CLASS = 2


def build_eval_set(seed: int = 42):
    """从 TrashNet 分层抽取 20 条评测样本，写入 eval_set.jsonl。"""
    if not os.path.isdir(TRASHNET_DIR):
        raise SystemExit(f"找不到数据集目录 {TRASHNET_DIR}，请先下载 TrashNet 并解压到该路径")

    rng = random.Random(seed)
    samples = []
    # 正常情形：每类 2 张
    for c in CLASSES:
        folder = os.path.join(TRASHNET_DIR, c)
        imgs = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".png")))
        for name in rng.sample(imgs, min(NORMAL_PER_CLASS, len(imgs))):
            samples.append({
                "image": os.path.join("data", "dataset-resized", c, name),
                "label": c,
                "case": "normal",
            })

    # 边界情形：从易混类别（paper/cardboard、glass/plastic）再抽 5 张
    edge_classes = ["paper", "cardboard", "glass", "plastic", "metal"]
    for c in edge_classes:
        folder = os.path.join(TRASHNET_DIR, c)
        imgs = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".png")))
        name = rng.choice(imgs)
        samples.append({
            "image": os.path.join("data", "dataset-resized", c, name),
            "label": c,
            "case": "edge",
        })

    # 失败情形：从 trash 类抽 3 张（类内差异大、易误判）
    folder = os.path.join(TRASHNET_DIR, "trash")
    imgs = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".png")))
    for name in rng.sample(imgs, min(3, len(imgs))):
        samples.append({
            "image": os.path.join("data", "dataset-resized", "trash", name),
            "label": "trash",
            "case": "failure",
        })

    rng.shuffle(samples)
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(EVAL_SET, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"评测集已生成：{len(samples)} 条 -> {EVAL_SET}")


def load_eval_set(limit: int | None = None):
    with open(EVAL_SET, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[:limit] if limit else rows


def run_eval(limit: int | None = None):
    """跑 A/B 两组评测，逐条写入 predictions.jsonl（可断点续跑）。"""
    rows = load_eval_set(limit)
    os.makedirs(RESULTS, exist_ok=True)
    done = set()
    if os.path.exists(RAW_JSONL):
        with open(RAW_JSONL, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    done.add((d["image"], d["group"]))

    with open(RAW_JSONL, "a", encoding="utf-8") as out:
        for i, row in enumerate(rows):
            img_path = os.path.join(ROOT, row["image"])
            # 每条图片只调一次视觉模型；A/B 共享分类判定，B 组附加 RAG 依据
            need_a = (row["image"], "A") not in done
            need_b = (row["image"], "B") not in done
            if not (need_a or need_b):
                continue
            t0 = time.time()
            try:
                pred = vision.recognize(img_path)
                predicted = pred["predicted"]
                latency = pred["latency_sec"]
                error = ""
                raw = pred["raw"]
            except Exception as e:  # 记录真实失败，不掩盖
                predicted = None
                latency = round(time.time() - t0, 3)
                error = f"{type(e).__name__}: {e}"
                raw = ""

            for group in ("A", "B"):
                if group == "A" and not need_a:
                    continue
                if group == "B" and not need_b:
                    continue
                # B 组：附加 RAG 检索依据；A 组（消融）不注入依据
                context = ""
                if group == "B":
                    hits = rag.search(f"{predicted or ''} {vision.CLASS_CN.get(predicted, '')}")
                    # 存结构化结果：类别 + 条款文本，便于复算依据正确率
                    context = json.dumps(
                        [{"category": h["category"], "text": h["text"]} for h in hits],
                        ensure_ascii=False,
                    )
                out.write(json.dumps({
                    "image": row["image"], "label": row["label"], "case": row["case"],
                    "group": group, "predicted": predicted, "latency_sec": latency,
                    "raw": raw, "rag_context": context, "error": error,
                }, ensure_ascii=False) + "\n")
                out.flush()
                print(f"[{i+1}/{len(rows)}] {group} {os.path.basename(row['image'])} "
                      f"-> {predicted} 真值={row['label']} ({latency}s) {error}", flush=True)


def make_report():
    """根据 predictions.jsonl 生成 metrics.csv 和结果图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # 设置中文字体，避免结果图中文乱码
    plt.rcParams["font.sans-serif"] = ["Heiti TC", "Songti SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    if not os.path.exists(RAW_JSONL):
        raise SystemExit("没有评测结果，请先运行 --run")

    rows = []
    with open(RAW_JSONL, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    groups = {}
    for g in ("A", "B"):
        gr = [r for r in rows if r["group"] == g]
        valid = [r for r in gr if r["predicted"] is not None]
        acc = sum(r["predicted"] == r["label"] for r in valid) / len(valid) if valid else 0
        # 依据引用正确率：B 组检索到的条款类别与真实类别是否匹配
        if g == "B":
            ok = 0
            for r in gr:
                try:
                    hits = json.loads(r.get("rag_context") or "[]")
                except (ValueError, TypeError):
                    hits = []
                if any(h.get("category") == r["label"] for h in hits):
                    ok += 1
            basis_ok = ok / len(gr) if gr else 0
        else:
            basis_ok = 0  # 消融组无 RAG 依据，故为 0
        avg_lat = sum(r["latency_sec"] for r in gr) / len(gr) if gr else 0
        groups[g] = {"n": len(gr), "n_valid": len(valid), "accuracy": acc,
                     "basis_correct": basis_ok, "avg_latency": avg_lat}

    os.makedirs(RESULTS, exist_ok=True)
    with open(METRICS_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["group", "samples", "valid", "accuracy", "basis_correct_rate", "avg_latency_sec"])
        for g, m in groups.items():
            w.writerow([g, m["n"], m["n_valid"], f"{m['accuracy']:.4f}",
                        f"{m['basis_correct']:.4f}", f"{m['avg_latency']:.2f}"])

    # 结果图：A/B 准确率与依据正确率对比
    labels = ["类别判定准确率", "依据引用正确率"]
    a_vals = [groups["A"]["accuracy"], groups["A"]["basis_correct"]]
    b_vals = [groups["B"]["accuracy"], groups["B"]["basis_correct"]]
    x = range(len(labels))
    plt.figure(figsize=(7, 4.5))
    plt.bar([i - 0.18 for i in x], a_vals, width=0.36, label="A组(无RAG)")
    plt.bar([i + 0.18 for i in x], b_vals, width=0.36, label="B组(完整系统)")
    plt.xticks(list(x), labels)
    plt.ylim(0, 1.05)
    plt.ylabel("比率")
    plt.title("A/B 消融实验对比")
    plt.legend()
    for i, v in enumerate(a_vals):
        plt.text(i - 0.18, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    for i, v in enumerate(b_vals):
        plt.text(i + 0.18, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    plt.tight_layout()
    fig_path = os.path.join(RESULTS, "figures", "ablation.png")
    plt.savefig(fig_path, dpi=150)
    plt.close()

    print("指标：")
    for g, m in groups.items():
        print(f"  {g}组: n={m['n']} valid={m['n_valid']} acc={m['accuracy']:.3f} "
              f"basis={m['basis_correct']:.3f} latency={m['avg_latency']:.2f}s")
    print(f"表格 -> {METRICS_CSV}")
    print(f"结果图 -> {fig_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-eval", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if args.build_eval:
        build_eval_set()
    if args.run:
        run_eval(args.limit)
    if args.report:
        make_report()
    if not (args.build_eval or args.run or args.report):
        ap.print_help()
