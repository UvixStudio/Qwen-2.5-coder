import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import json

app = FastAPI(title="Qwen3-Coder API")

class ChatRequest(BaseModel):
    prompt: str
    max_tokens: int = 512
    temperature: float = 0.7

class ChatResponse(BaseModel):
    response: str

# טעינת המודל
print("טוען את Qwen3-Coder...")
try:
    model_name = "Qwen/Qwen3-Coder-7B"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        load_in_8bit=True  # חיסכון בזיכרון
    )
    print("המודל נטען בהצלחה!")
except Exception as e:
    print(f"שגיאה בטעינת המודל: {e}")
    # נסה גרסה קלילה יותר
    try:
        model_name = "Qwen/Qwen3-Coder-1.8B"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        print("הגרסה הקלילה נטענה בהצלחה!")
    except Exception as e2:
        print(f"שגיאה בטעינת הגרסה הקלילה: {e2}")
        raise

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        # הכנת ה-prompt
        inputs = tokenizer.encode(request.prompt, return_tensors="pt").to(model.device)
        
        # ייצור התגובה
        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # עיבוד התוצאה
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # הסר את ה-prompt המקורי
        response = response[len(request.prompt):].strip()
        
        return ChatResponse(response=response)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "healthy"}

if __name__ == "__main__":
    print("מתחיל את השרת...")
    uvicorn.run(app, host="0.0.0.0", port=8000)