@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    set "PY_CMD=.venv\Scripts\python.exe"
) else (
    set "PY_CMD=python"
)

if not exist ".env" (
    if exist ".env.example" (
        copy /Y ".env.example" ".env" >nul
        echo Created .env from .env.example
    )
)

echo Starting TechAssist AI FastAPI backend on http://127.0.0.1:8000 ...
start "TechAssist AI - Backend" cmd /k "%PY_CMD% -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload"

timeout /t 3 /nobreak >nul

echo Starting TechAssist AI Streamlit frontend on http://localhost:8501 ...
start "TechAssist AI - Frontend" cmd /k "%PY_CMD% -m streamlit run frontend/streamlit_app.py --server.address localhost --server.port 8501"

echo.
echo TechAssist AI is starting on localhost:
echo   Frontend: http://localhost:8501
echo   Backend:  http://127.0.0.1:8000/docs
echo.
endlocal
