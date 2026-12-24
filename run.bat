@echo off
echo ========================================================
echo  Autonomous Traffic Flow Management (Sensors 2023, 23, 2373)
echo  Multi-Agent Reinforcement Learning (IA2C / MA2C)
echo  7-Intersection Road Network with Dijkstra Rerouting
echo ========================================================
pip install -r requirements.txt
echo Starting Web Dashboard on http://localhost:8001 ...
python -m uvicorn app:app --host 127.0.0.1 --port 8001
pause
