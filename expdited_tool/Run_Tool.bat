@echo off
title Expedited Appeal FAX Triage Tool (Offline)
cd /d "%~dp0"
echo Starting Offline Expedited Appeal FAX Triage Tool...
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.headless false
pause
