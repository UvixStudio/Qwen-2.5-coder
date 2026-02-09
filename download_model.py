import os
import requests
from huggingface_hub import snapshot_download
import torch

def download_qwen_model():
    """הורדת Qwen3-Coder בגישה בטוחה"""
    
    # בחירת גרסה מתאימה ל-32GB RAM
    model_name = "Qwen/Qwen3-Coder-7B"  # האופטימלית
    
    print(f"מנסה להוריד: {model_name}")
    print("זוהי גרסה שדורשת ~14GB זיכרון")
    
    try:
        # יצירת תיקייה محلית
        local_dir = "./models/qwen3-coder-7b"
        os.makedirs(local_dir, exist_ok=True)
        
        # הורדה עם אימות
        print("מתחיל בהורדה...")
        snapshot_download(
            repo_id=model_name,
            local_dir=local_dir,
            resume_download=True,
            token=False  # ללא אימות - גישה ציבורית
        )
        
        print("✅ ההורדה הסתיימה בהצלחה!")
        print(f"המודל נמצא ב: {local_dir}")
        
        # בדיקת טעינה
        print("בודק טעינה...")
        from transformers import AutoTokenizer, AutoModelForCausalLM
        
        tokenizer = AutoTokenizer.from_pretrained(local_dir)
        model = AutoModelForCausalLM.from_pretrained(
            local_dir,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        
        print("✅ המודל נטען בהצלחה!")
        return local_dir
        
    except Exception as e:
        print(f"❌ שגיאה בהורדה: {e}")
        
        # נסה גרסה קלילה יותר
        print("מנסה גרסה קלילה יותר...")
        try:
            model_name_small = "Qwen/Qwen3-Coder-1.8B"
            local_dir_small = "./models/qwen3-coder-1.8b"
            os.makedirs(local_dir_small, exist_ok=True)
            
            snapshot_download(
                repo_id=model_name_small,
                local_dir=local_dir_small,
                resume_download=True,
                token=False
            )
            
            print("✅ הגרסה הקלילה הורדה בהצלחה!")
            return local_dir_small
            
        except Exception as e2:
            print(f"❌ גם הגרסה הקלילה נכשלה: {e2}")
            return None

if __name__ == "__main__":
    model_path = download_qwen_model()
    if model_path:
        print(f"\n🎉 מוכן! השתמש בתיקייה: {model_path}")
    else:
        print("\n❌ לא הצלחנו להוריד אף גרסה")