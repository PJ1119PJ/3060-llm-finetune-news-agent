import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def main():
    print("📦 正在单机加载基座模型与你的‘脱水机’ LoRA 补丁...")
    
    base_model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    lora_path = "output/my_lora_model"

    # 1. 强行离线加载基座与分词器
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True
    )

    # 2. 挂载你刚刚亲手训练出来的 LoRA 补丁
    model = PeftModel.from_pretrained(model, lora_path)
    print("✨ 脱水机合体成功！开始进行信息过滤测试...\n" + "="*50)

    # 3. 准备一段从未见过的“有毒”新闻列表（含广告、标题党、八卦、硬核AI动态）
    system_prompt = "你是一个无情的信息脱水机。请分析输入的科技新闻列表，过滤广告和无意义的水文，只保留有价值的硬核AI与科技动态。必须完全以 JSON 格式输出，不包含任何聊天和解释。"
    
    test_news = (
        "1. 突发！某明星宣布与相恋八年的女友分手，微博服务器瞬间瘫痪！\n"
        "2. 谷歌今日开源全新端侧模型 Gemma-3-2B，在手机上运行速度翻倍，支持多模态画图。\n"
        "3. 全网最低价！iPhone 17 预售开启，点击链接立减 1000 元，手慢无！\n"
        "4. 加州大学伯克利分校提出全新的 Transformer 替代架构，能将长文本上下文显存消耗降低 90%。"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": test_news}
    ]

    # 4. 转换并生成
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=256,
            temperature=0.1,    # 把温度调低，让它极度理智，绝不瞎编
            do_sample=False
        )
    
    # 5. 裁剪并解码
    generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    print("\n📰 【原始嘈杂新闻】：")
    print(test_news)
    print("\n🤖 【AI 脱水后的纯净 JSON 结果】：")
    print(response)
    print("="*50)

if __name__ == "__main__":
    main()