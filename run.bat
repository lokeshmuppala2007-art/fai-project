@echo off
setlocal enabledelayedexpansion

if not exist ".venv" (
    python -m venv .venv
)

call .venv\Scripts\activate.bat
python -m pip install -q -r requirements.txt

if not exist ".env" if exist ".env.example" (
    copy .env.example .env >nul
)

streamlit run homeai\ui\app.py
