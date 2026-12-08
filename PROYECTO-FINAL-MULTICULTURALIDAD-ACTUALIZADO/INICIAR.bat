@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Cerrando versiones anteriores de la app...
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":850[0-9]" ^| findstr "LISTENING"') do taskkill /F /PID %%p >nul 2>&1
echo Iniciando la app en http://localhost:8501 ...
python -m streamlit run app.py --server.port 8501
pause
