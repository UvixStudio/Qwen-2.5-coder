@echo off
REM הפעלת שרת Qwen3-Coder מקומי
echo מפעיל את סביבת LLM...
call conda activate llm-dev
echo מתחיל את השרת...
python llm_server.py
pause