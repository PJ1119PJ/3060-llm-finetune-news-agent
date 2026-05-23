import json
import os

os.makedirs("data", exist_ok=True)

# 1. 定义多场景硬核数据
raw_dataset = [
    {
        "instruction": "你是一个无情的信息脱水机。请逐条完整审查输入的新闻列表，绝对不能漏掉任何涉及多模态RAG、TPU/GPU芯片底层、Agent演进等硬核技术动态。必须完全以 JSON 格式输出。",
        "input": "1. Week 21 · Agent 从「优等生」「到「好员工」还差什么？\n2. 本周，谷歌 2026 I/O 大会发布 Gemini 3.5 及一系列 AI 进展；英伟达公布第一季度财报。\n3. Agent 从「优等生」到「好员工」还差什么？\n4. 前谷歌 TPU 架构师：为何堆满算力仍无法消除推理卡顿？\n5. 多模态 RAG 才是企业知识库低效瓶颈的解药？",
        "output": json.dumps([
            {"title": "Agent 从「优等生」到「好员工」还差什么？", "type": "Agent 演进"},
            {"title": "谷歌 2026 I/O 大会发布 Gemini 3.5及一系列 AI 进展", "type": "发布会动态"},
            {"title": "英伟达公布第一季度财报", "type": "财报动态"},
            {"title": "前谷歌 TPU 架构师：为何堆满算力仍无法消除推理卡顿？", "type": "芯片底层"},
            {"title": "多模态 RAG 才是企业知识库低效瓶颈的解药？", "type": "RAG 技术"}
        ], ensure_ascii=False)
    },
    {
        "instruction": "你是一个无情的信息脱水机。请逐条完整审查输入的新闻列表，绝对不能漏掉任何涉及多模态RAG、TPU/GPU芯片底层、Agent演进等硬核技术动态。必须完全以 JSON 格式输出。",
        "input": "1. 某网红带货翻车引发全网热议。\n2. 微软联合 AMD 发布全新下一代 AI 加速芯片 MI350 部署方案。\n3. 深度解析：多模态 RAG 在法律大模型中的检索优化。",
        "output": json.dumps([
            {"title": "微软联合 AMD 发布全新下一代 AI 加速芯片 MI350 部署方案", "type": "芯片底层"},
            {"title": "深度解析：多模态 RAG 在法律大模型中的检索优化", "type": "RAG 技术"}
        ], ensure_ascii=False)
    }
]

# 2. 拼接为 Qwen 2.5 官方标准的 ChatML 格式并塞入 "text" 字段
with open("data/train.jsonl", "w", encoding="utf-8") as f:
    for item in raw_dataset:
        # 完美的 ChatML 拼接模版
        formatted_text = (
            f"<|im_start|>system\n{item['instruction']}<|im_end|>\n"
            f"<|im_start|>user\n{item['input']}<|im_end|>\n"
            f"<|im_start|>assistant\n{item['output']}<|im_end|>"
        )
        # 包装成 Trainer 极其喜欢的 {"text": "..."} 结构
        f.write(json.dumps({"text": formatted_text}, ensure_ascii=False) + "\n")

print("✨ 专为 Qwen 优化的标准 'text' 数据集已刷新！")