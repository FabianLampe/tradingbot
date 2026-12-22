@echo off
rem Startet den Bot: den Zeitplaner (macht die Arbeit) und das Dashboard (zeigt sie an).
rem Beides laeuft, solange die zwei Fenster in der Taskleiste offen sind.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Der Bot ist noch nicht eingerichtet. Die Schritte stehen in README.md.
  pause
  exit /b 1
)
start "Tradingbot Zeitplaner" /min .venv\Scripts\python.exe -X utf8 scripts\scheduler.py
start "Tradingbot Dashboard" /min .venv\Scripts\python.exe -X utf8 -m streamlit run app\dashboard.py --server.port 8501
timeout /t 6 /nobreak >nul
start "" http://localhost:8501
