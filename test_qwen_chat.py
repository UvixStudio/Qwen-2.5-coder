#!/usr/bin/env python3
"""
סקריפט פשוט לבדיקת Qwen בטרמינל
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def chat_with_qwen():
    print("🔄 טוען את Qwen2.5-Coder...")
    
    model_name = "Qwen/Qwen2.5-Coder-7B-Instruct"
    
    try:
        # טעינת המודל
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        
        print("✅ המודל נטען בהצלחה!")
        print("💬 התחל לשוחח (כתוב 'exit' ליציאה)\n")
        
        while True:
            # קבלת קלט מהמשתמש
            user_input = input("אתה: ")
            
            if user_input.lower() in ['exit', 'quit', 'יציאה']:
                print("להתראות! 👋")
                break
            
            # הכנת ההודעה
            messages = [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": user_input}
            ]
            
            # המרה לפורמט של המודל
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            # טוקניזציה
            model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
            
            # יצירת תשובה
            print("\n🤖 Qwen: ", end="", flush=True)
            with torch.no_grad():
                generated_ids = model.generate(
                    **model_inputs,
                    max_new_tokens=512,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            # פענוח התשובה
            generated_ids = [
                output_ids[len(input_ids):] 
                for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
            ]
            
            response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
            print(response + "\n")
    
    except Exception as e:
        print(f"❌ שגיאה: {e}")
        print("\nנסה להריץ:")
        print("conda activate qwen3_api")
        print("python test_qwen_chat.py")

if __name__ == "__main__":
    chat_with_qwen()
