import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig 

# 配置 Hugging Face 国内镜像源
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def main():
    print("🚀 正在启动 3060 极限显存微调管线（纯离线脱水机版）...")

    # 1. 设置 4-bit 量化配置
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, 
        bnb_4bit_use_double_quant=True
    )

    # 2. 加载本地缓存的模型和分词器
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    print(f"📦 正在加载本地已缓存的基座模型: {model_id}")
    
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        local_files_only=True # 【核心修改】强制只读本地缓存，绝不联网，拒绝超时！
    )
    
    # 分词器也强制离线读取
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True) 
    tokenizer.pad_token = tokenizer.eos_token 

    # 3. 配置 LoRA
    peft_config = LoraConfig(
        r=8,                  
        lora_alpha=16,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"], 
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, peft_config)

    # 4. 加载我们刚刚用 Python 写入的新“脱水机”数据集
    print("📊 正在加载本地‘脱水机’数据集...")
    dataset = load_dataset("json", data_files="data/train.jsonl", split="train")

    # 5. 配置训练参数（拉长到 40 轮，大力出奇迹）
    training_args = SFTConfig(
        output_dir="output/lora_result",
        per_device_train_batch_size=1,     
        gradient_accumulation_steps=4,     
        learning_rate=2e-4,
        logging_steps=1,                   # 每步都打印日志，方便盯紧 Loss 下降
        num_train_epochs=3,               # 【修改】拉长到 40 轮，让它彻底学会吐 JSON
        gradient_checkpointing=True,       
        bf16=True,                         
        report_to="none",                  
        save_strategy="no",
        max_length=512,                    
    )

    # 6. 丢进 SFT 训练器
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        processing_class=tokenizer,        
        args=training_args,
    )

    print("🔥 显存锁已拉满，单机离线模式全开，开始训练！")
    trainer.train()

    # 7. 保存训练好的 LoRA 补丁
    print("💾 训练完成，正在保存专属‘脱水机’ LoRA 权重...")
    trainer.model.save_pretrained("output/my_lora_model")
    tokenizer.save_pretrained("output/my_lora_model")
    print("🎉 恭喜！脱水机 LoRA 补丁已成功出炉！")

if __name__ == "__main__":
    main()