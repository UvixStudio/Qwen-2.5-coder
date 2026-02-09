#!/usr/bin/env python3
"""
בדיקה מהירה של Qwen - שאלה אחת
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

print("🔄 טוען Qwen2.5-Coder...")

model_name = "Qwen/Qwen2.5-Coder-7B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)

print("✅ המודל נטען!\n")

# שאלת בדיקה
question = "Write a Python function to calculate fibonacci numbers"

messages = [
    {"role": "system", "content": "You are a helpful coding assistant."},
    {"role": "user", "content": question}
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

print(f"שאלה: {question}\n")
print("🤖 תשובה:")

with torch.no_grad():
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=256,
        temperature=0.7,
        do_sample=True
    )

generated_ids = [
    output_ids[len(input_ids):] 
    for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]

response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(response)
