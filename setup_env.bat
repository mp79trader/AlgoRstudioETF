@echo off
echo Setting up AlgoRstudioETF environment...
python -m venv .venv
call .venv\Scripts\activate
pip install --upgrade pip
pip install -r python_app\requirements.txt
echo Setup complete. Use '.venv\Scripts\activate' to start.
