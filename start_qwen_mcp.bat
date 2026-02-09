@echo off
echo Starting Qwen MCP Server...
call conda activate qwen3_api
python qwen_mcp_server.py
