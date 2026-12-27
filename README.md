# 基于多模态大模型与 RAG 的生活垃圾图像识别与投放规则问答系统

> **本项目为浙江树人学院《人工智能及其应用》研究生课程期末大作业。**
>
> 作者：刘银秀河　学号：2026010085404004

## 一、项目简介

面向居民垃圾分类时"分不清、记不住"的真实问题，构建一个可通过浏览器访问的系统：用户上传垃圾照片并提问，系统识别物体与材质，检索分类标准，输出"属于哪一类、判定依据、怎么投"的结构化回答，并支持多轮追问。

## 二、核心功能

1. **图像识别**：上传垃圾图片，调用视觉语言模型输出物体类别（glass/paper/cardboard/plastic/metal/trash）。
2. **分类判定与依据检索**：将识别结果作为查询，从分类标准知识库检索相关条款，给出四类归属（可回收 / 有害 / 厨余 / 其他）及可追溯依据。
3. **多轮问答**：围绕当前物品继续追问（如"奶茶杯怎么投？"），保持上下文并给出细分投放建议。

## 三、技术方案

- **多模态理解**：qwen3-vl:4b（本地 Ollama 部署，视觉语言模型，无需联网 API）
- **检索增强**：基于 TF-IDF + 余弦相似度的轻量向量检索，知识库依据 GB/T 19095—2019 与公开地方指南整理（`data/knowledge/`）
- **提示工程**：结构化提示词，约束模型输出单一类别词便于量化评测；Web 端追加"识别结果—类别归属—判定依据—投放建议"四段式输出
- **备选方案取舍**：曾考虑微调 CNN 分类器（ResNet-50），但其只能输出预定义类别、无法解释且新增类别需重训；多模态大模型 + RAG 在开放场景下可解释性与泛化性更强，故选后者

## 四、目录结构

```
.
├── README.md               # 本文件
├── requirements.txt        # 依赖清单
├── start.sh                # 一键启动脚本
├── .env.example            # 环境变量示例
├── app/
│   ├── main.py             # FastAPI 后端入口
│   ├── vision.py           # 多模态识别模块（Ollama）
│   ├── rag.py              # 知识库检索模块
│   └── prompts.py          # 提示词模板
├── data/
│   ├── knowledge/          # 分类标准知识库
│   ├── eval_set.jsonl      # 20 条评测样本（正常/边界/失败）
│   └── dataset-resized/    # TrashNet 数据（下载后放此，不随仓库提交）
├── scripts/
│   └── evaluate.py         # 评测脚本（构建评测集 / 跑评测 / 生成报告）
├── static/
│   └── index.html          # Web 交互界面
└── results/
    ├── predictions.jsonl   # 逐条预测记录（真实推理结果）
    ├── metrics.csv         # 评测指标（A/B 组）
    └── figures/            # 结果图
```

## 五、环境依赖

- Python 3.10+
- Ollama（本地运行 qwen3-vl:4b）：`ollama pull qwen3-vl:4b`
- 依赖安装：`pip install -r requirements.txt`

## 六、一键启动

```bash
# 1. 启动 Ollama 服务
ollama serve

# 2. 一键启动应用
bash start.sh
```

启动后浏览器访问 `http://localhost:8000`。

## 七、评测复现

```bash
# 1. 将 TrashNet 数据集解压到 data/dataset-resized/（6 类子文件夹）

# 2. 构建 20 条评测集（正常12 / 边界5 / 失败3）
python scripts/evaluate.py --build-eval

# 3. 跑评测（A/B 两组，可断点续跑）
python scripts/evaluate.py --run

# 4. 生成指标表与结果图
python scripts/evaluate.py --report
```

指标：类别判定准确率、分类依据引用正确率、平均响应时间；含 A 组（无 RAG 消融）/ B 组（完整系统）对照。

## 八、数据来源

- TrashNet（MIT）：https://github.com/garythung/trashnet ，2527 张、6 类
- 分类规则：《生活垃圾分类标志》GB/T 19095—2019 及公开地方指南

## 九、AI 工具使用声明

本次作业的 AI 辅助环节通过 WorkBuddy（AI 编程助手）完成，涵盖选题调研、代码编写、评测脚本与文档初稿；选题方向、数据合规要求与真实运行结果的核验由本人负责，关键代码已通读并可现场解释。代表性提示词与人机边界说明见实验报告第五章。

## 十、提交记录

本仓库包含多次有意义提交（骨架 → 核心模块 → 评测 → 文档），非截止前一次性上传。
