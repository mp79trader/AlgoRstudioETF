#!/bin/bash
echo "Setting up AlgoRstudioETF environment..."
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r python_app/requirements.txt
echo "Setup complete. Use 'source .venv/bin/activate' to start."
