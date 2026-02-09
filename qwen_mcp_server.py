#!/usr/bin/env python3
"""
Qwen MCP Server - חיבור Qwen3 לקירו דרך MCP
"""
import asyncio
import json
import sys
from typing import Any
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# טעינת המודל גלובלית
print("🔄 טוען Qwen2.5-Coder...", file=sys.stderr)
model_name = "Qwen/Qwen2.5-Coder-7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)
print("✅ המודל נטען!", file=sys.stderr)

def send_message(msg: dict):
    """שליחת הודעה ב-JSON-RPC"""
    print(json.dumps(msg), flush=True)

def generate_response(prompt: str, max_tokens: int = 2048) -> str:
    """יצירת תשובה מהמודל"""
    messages = [
        {"role": "system", "content": "You are a helpful coding assistant integrated into Kiro IDE."},
        {"role": "user", "content": prompt}
    ]
    
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_tokens,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    generated_ids = [
        output_ids[len(input_ids):] 
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response

async def handle_request(request: dict):
    """טיפול בבקשות MCP"""
    method = request.get("method")
    params = request.get("params", {})
    req_id = request.get("id")
    
    try:
        if method == "initialize":
            result = {
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": {}
                },
                "serverInfo": {
                    "name": "qwen-coder",
                    "version": "1.0.0"
                }
            }
        
        elif method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": "generate_code",
                        "description": "Generate code using Qwen2.5-Coder",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "prompt": {
                                    "type": "string",
                                    "description": "The coding task or question"
                                },
                                "max_tokens": {
                                    "type": "number",
                                    "description": "Maximum tokens to generate",
                                    "default": 2048
                                }
                            },
                            "required": ["prompt"]
                        }
                    },
                    {
                        "name": "explain_code",
                        "description": "Explain code using Qwen2.5-Coder",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "code": {
                                    "type": "string",
                                    "description": "The code to explain"
                                }
                            },
                            "required": ["code"]
                        }
                    }
                ]
            }
        
        elif method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments", {})
            
            if tool_name == "generate_code":
                prompt = arguments.get("prompt")
                max_tokens = arguments.get("max_tokens", 2048)
                response = generate_response(prompt, max_tokens)
                result = {
                    "content": [
                        {
                            "type": "text",
                            "text": response
                        }
                    ]
                }
            
            elif tool_name == "explain_code":
                code = arguments.get("code")
                prompt = f"Explain this code:\n\n```\n{code}\n```"
                response = generate_response(prompt, 1024)
                result = {
                    "content": [
                        {
                            "type": "text",
                            "text": response
                        }
                    ]
                }
            else:
                raise ValueError(f"Unknown tool: {tool_name}")
        
        else:
            result = {}
        
        send_message({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": result
        })
    
    except Exception as e:
        send_message({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32603,
                "message": str(e)
            }
        })

async def main():
    """לולאה ראשית"""
    print("🚀 Qwen MCP Server מוכן!", file=sys.stderr)
    
    while True:
        try:
            line = sys.stdin.readline()
            if not line:
                break
            
            request = json.loads(line)
            await handle_request(request)
        
        except json.JSONDecodeError:
            continue
        except Exception as e:
            print(f"❌ שגיאה: {e}", file=sys.stderr)

if __name__ == "__main__":
    asyncio.run(main())
