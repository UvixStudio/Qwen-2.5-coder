#!/usr/bin/env python3
"""
Qwen3-Coder Agent Service for VS Code
"""
import asyncio
import json
from typing import Dict, Any
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Qwen3-Coder Agent")

class CodeRequest(BaseModel):
    prompt: str
    language: str = "python"
    context: str = ""

class CodeResponse(BaseModel):
    code: str
    explanation: str

@app.post("/generate", response_model=CodeResponse)
async def generate_code(request: CodeRequest):
    """Generate code using Qwen3-Coder"""
    try:
        # כאן נחבר למודל המקומי
        # לדוגמה:
        code = f"# Generated code for {request.language}\n# Based on: {request.prompt}"
        explanation = f"This code was generated to address: {request.prompt}"
        
        return CodeResponse(code=code, explanation=explanation)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/explain")
async def explain_code(code: Dict[str, Any]):
    """Explain existing code"""
    try:
        explanation = f"Explanation of the code:\n{code.get('content', '')}"
        return {"explanation": explanation}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "ready", "model": "Qwen3-Coder"}

if __name__ == "__main__":
    print("Starting Qwen3-Coder Agent Service...")
    uvicorn.run(app, host="0.0.0.0", port=8001)