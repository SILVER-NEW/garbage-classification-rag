"""提示词模板模块。"""

# 识别 + 判定 + 依据 + 建议 的结构化输出提示词（完整系统 B 组使用）
FULL_PROMPT = """你是垃圾分类助手。请按以下四段输出，不要遗漏：
1. 识别结果：图中是什么物品、什么材质
2. 类别归属：从可回收/有害/厨余/其他中选一类
3. 判定依据：{rag_context}
4. 投放建议：一句话说明怎么投

只输出这四段，简洁明了。"""

# 消融对照 A 组：无 RAG，不注入检索依据
ABLATION_PROMPT_NO_RAG = """你是垃圾分类助手。请判断图中垃圾属于哪一类，并说明理由。
只从 glass/paper/cardboard/plastic/metal/trash 中选一个英文词回答，不要解释。"""

# 快速分类提示词（评测用，输出单一类别词）
CLASSIFY_PROMPT = "图中物体属于哪类垃圾？只答一个词：glass/paper/cardboard/plastic/metal/trash"


def build_full_prompt(rag_context: str) -> str:
    return FULL_PROMPT.format(rag_context=rag_context or "无检索依据，请基于常识判断")
