# 🚀 3060-Limitation LLM Finetune & News Agent

本项目实现了一套在消费级显卡（RTX 3060 12G）上全线闭环的**低显存大模型微调与结构化信息抽取智能体（Agent）**管线。基于 `Qwen2.5-1.5B-Instruct` 基座，通过轻量级 LoRA 微调，将其彻底训化为只输出标准 JSON 格式的“无情硬核新闻脱水机”。

## 🌟 项目亮点
- **极限显存微调**：专为单卡 3060 优化的脱水微调管线， loss 稳定下降。
- **ChatML 格式对齐**：数据集全量适配 Qwen 官方标准的 `<|im_start|>` 模版，确保微调与推理 100% 格式对齐。
- **Agent 泛化召回**：微调后的模型打破了硬编码依赖，具备极强的类目泛化推理能力，100% 完整召回硬核技术动态，拒绝幻觉。
- **严格结构化输出**：下游 Agent 无需重试机制，直接稳定吐出可被下游解析的扁平化 JSON 字符串。

## 📂 目录结构
```text
LLM_Finetune/
├── data/               # 训练数据集
│   └── train.jsonl     # ChatML 标准化格式数据
├── output/             # 训练输出产物
│   └── my_lora_model/  # 微调导出的专属 LoRA 补丁权重 (~4.2MB)
└── src/                # 核心源代码
    ├── prepare_data.py # 数据清洗与模板拼接
    ├── train.py        # 基于 TRL 的 LoRA 训练脚本
    └── news_agent.py   # 智能体网络抓取与信息脱水闭环