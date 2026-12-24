#!/usr/bin/env bash
# Install the weather recorder as a service on a fresh Ubuntu server.
# Usage, as the default user (needs sudo):  bash setup_recorder.sh
set -euo pipefail

REPO=https://github.com/GabuHruby/kalshi-trader
BRANCH=${1:-main}
DIR=$HOME/kalshi-trader

sudo apt-get update -q
sudo apt-get install -yq git python3-venv
[ -d "$DIR" ] || git clone --branch "$BRANCH" "$REPO" "$DIR"
cd "$DIR"
python3 -m venv .venv
.venv/bin/pip install -q --no-cache-dir -e .

sudo tee /etc/systemd/system/kalshi-recorder.service >/dev/null <<UNIT
[Unit]
Description=Record Kalshi weather markets
After=network-online.target
Wants=network-online.target

[Service]
User=$USER
WorkingDirectory=$DIR
ExecStart=$DIR/.venv/bin/python scripts/record_weather.py --out data/live
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable --now kalshi-recorder
echo "Recording. Check it with: systemctl status kalshi-recorder"
