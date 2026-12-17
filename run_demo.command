#!/bin/bash
# FieldEye demo launcher for macOS: double-click this file in Finder.
# First run: creates a private Python environment in .venv and installs what the demo needs (a few minutes).
# Later runs start in a few seconds.
cd "$(dirname "$0")" || exit 1
URL="http://127.0.0.1:7860"
finish() { echo; read -n 1 -s -r -p "Press any key to close this window."; echo; exit "${1:-0}"; }

echo "FieldEye demo"
echo "-------------"

# Apple Silicon or Intel? (Intel Macs need the last PyTorch that was built for them, 2.2.2, which supports Python 3.9 to 3.12.)
if [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = "1" ]; then CHIP="apple"; OK_VERSIONS="3.9 3.10 3.11 3.12 3.13"; else CHIP="intel"; OK_VERSIONS="3.9 3.10 3.11 3.12"; fi

if [ ! -x .venv/bin/python ] || [ ! -f .venv/.fieldeye_ready ]; then
  PY=""
  for c in python3.12 python3.11 python3.10 /usr/local/bin/python3.12 /usr/local/bin/python3.11 /usr/local/bin/python3.10 \
           /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 /opt/homebrew/bin/python3.10 \
           /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 \
           python3.13 python3 /usr/bin/python3 python3.9; do
    if command -v "$c" >/dev/null 2>&1; then
      v=$("$c" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null)
      for ok in $OK_VERSIONS; do if [ "$v" = "$ok" ]; then PY="$c"; PYV="$v"; break 2; fi; done
    fi
  done
  if [ -z "$PY" ]; then
    echo "No suitable Python was found (needed: one of $OK_VERSIONS)."
    echo "Install Python 3.12 from https://www.python.org/downloads/ and double-click this file again."
    finish 1
  fi
  echo "Using Python $PYV ($PY) on a Mac with ${CHIP} chip."
  echo "Setting up the environment. This happens once and takes a few minutes..."
  rm -rf .venv
  "$PY" -m venv .venv || { echo "Could not create the environment."; finish 1; }
  .venv/bin/python -m pip install --quiet --upgrade pip
  PKGS="pillow fastapi uvicorn python-multipart"
  if [ "$CHIP" = "intel" ]; then PKGS="$PKGS torch==2.2.2 numpy<2"; else PKGS="$PKGS torch numpy"; fi
  # Python 3.9 can only run Gradio 4, which needs older versions of two of its dependencies
  if [ "$PYV" = "3.9" ]; then PKGS="$PKGS gradio<5 huggingface_hub<1 pydantic<2.11"; else PKGS="$PKGS gradio"; fi
  # shellcheck disable=SC2086
  .venv/bin/python -m pip install $PKGS || { echo; echo "The installation failed. Copy the lines above and send them to get help."; finish 1; }
  touch .venv/.fieldeye_ready
  echo "Environment ready."
fi

# Which trained model? The real one if it is there, otherwise any other checkpoint as a stand-in.
if [ -f outputs/hybrid_best.pt ]; then
  CKPT="outputs/hybrid_best.pt"
else
  CKPT=$(ls outputs/*_best.pt 2>/dev/null | head -n 1)
  if [ -z "$CKPT" ]; then
    echo "No trained model found. Put hybrid_best.pt in the outputs folder and double-click this file again."
    finish 1
  fi
  echo "NOTE: outputs/hybrid_best.pt is missing, so the demo uses $CKPT as a stand-in."
  echo "      Put the real hybrid_best.pt in the outputs folder for the final demo."
fi

if lsof -i tcp:7860 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "The demo is already running. Opening it in your browser."
  open "$URL"; finish 0
fi

echo "Starting FieldEye with $CKPT. The page opens in your browser in a few seconds."
echo "Keep this window open while you use the demo. Press Ctrl+C here to stop it."
( for i in $(seq 1 60); do sleep 1; if curl -s -o /dev/null "$URL/api/info"; then open "$URL"; break; fi; done ) &
CKPT="$CKPT" .venv/bin/python app.py
finish $?
