# Release Notes

## v1.0.0 - Initial Release (February 2026)

### ✨ תכונות ראשוניות

- **מודל מקומי**: Qwen2.5-Coder-7B-Instruct רץ לוקאלית
- **צ'אט אינטראקטיבי**: ממשק טרמינל לשיחה עם המודל
- **שרת MCP**: חיבור ישיר ל-Kiro IDE
- **שרת FastAPI**: תמיכה ב-VS Code עם Continue extension
- **סקריפטים מוכנים**: בדיקות מהירות והפעלה קלה

### 📦 קבצים כלולים

- `test_qwen_chat.py` - צ'אט אינטראקטיבי מלא
- `quick_test.py` - בדיקה מהירה של המודל
- `qwen_mcp_server.py` - שרת MCP ל-Kiro
- `llm_server.py` - שרת FastAPI ל-Continue
- `download_model.py` - הורדת המודל מ-HuggingFace
- `agent_service.py` - שירות אייג'נט בסיסי

### 🔧 דרישות

- Python 3.10
- 32GB RAM (מומלץ)
- GPU עם CUDA (אופציונלי)
- Conda environment

### 📝 הערות

- המודל מוריד אוטומטית בפעם הראשונה (~15GB)
- תומך ב-CUDA אם זמין, אחרת רץ על CPU
- מותאם לעבודה עם קוד בעברית ואנגלית

### 🐛 בעיות ידועות

- זמן טעינה ראשוני ארוך (2-3 דקות)
- דורש זיכרון רב
- ביצועים טובים יותר עם GPU

### 🔜 תכנון עתידי

- תמיכה במודלים נוספים
- אופטימיזציה של זיכרון
- ממשק גרפי
- תמיכה ב-streaming responses
