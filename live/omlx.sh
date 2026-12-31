#!/usr/bin/env bash
# Run FlashCUA Live locally on macOS backed by a local oMLX server (e.g. Qwen4-35B-A3B).
set -euo pipefail
umask 077

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LIVE="$ROOT/live"
VENV="$ROOT/.venv"
PYTHON="$VENV/bin/python"
KEY_FILE="$LIVE/.run/key"
RUN_DIR="${LIVE_RUN:-$LIVE/.run}"
ENDPOINT_FILE="$RUN_DIR/endpoint"
MAC_ENDPOINT="$HOME/live/endpoint.json"

export LIVE_ENGINE=omlx
export LIVE_PORT="${LIVE_PORT:-9000}"
export LIVE_BIND="${LIVE_BIND:-127.0.0.1}"
export OMLX_URL="${OMLX_URL:-http://127.0.0.1:8001}"

if [[ "$(uname -s)" == "Darwin" ]]; then
  LIBEXT="dylib"
else
  LIBEXT="so"
fi
export LIVENET="${LIVENET:-$LIVE/net/target/release/liblivenet.$LIBEXT}"
ENDPOINT="$LIVE_BIND:$LIVE_PORT"

usage() {
  cat <<'EOF'
Usage: live/omlx.sh [setup | serve | app | help]

  setup   Create .venv, install Python deps, build Rust liblivenet, and build macOS Live.app.
  serve   Start the local FlashCUA server backed by oMLX (default) and write ~/live/endpoint.json.
  app     Launch Live.app connected to this local server (1280x736, 100ms tick).

Environment variables:
  OMLX_URL        oMLX server URL. Default: http://127.0.0.1:8001
  OMLX_MODEL      Model ID (default: auto-detect Qwen4 from /v1/models)
  OMLX_API_KEY    API key (default: auto-read from ~/.omlx/settings.json)
  LIVE_PORT       QUIC port for Live.app. Default: 9000
  LIVE_BIND       Bind address. Default: 127.0.0.1
  LIVE_OPTIONS    Extra session options JSON (default sets sizes=[[1280,736]])
EOF
}

setup() {
  if command -v uv >/dev/null 2>&1; then
    [[ -x "$PYTHON" ]] || uv venv --python 3.11 "$VENV"
    uv pip install --python "$PYTHON" aiohttp numpy pillow av webrtcvad-wheels
  else
    [[ -x "$PYTHON" ]] || python3 -m venv "$VENV"
    "$PYTHON" -m pip install aiohttp numpy pillow av webrtcvad-wheels
  fi

  echo "==> Building Rust livenet..."
  (cd "$LIVE/net" && CARGO_TARGET_DIR=target cargo build --release --locked)

  if [[ "$(uname -s)" == "Darwin" ]]; then
    echo "==> Building macOS Live.app..."
    (cd "$LIVE/mac" && swift build -c release && bash bundle.sh)
  fi
  echo "==> Setup complete. Run: live/omlx.sh serve"
}

load_key() {
  mkdir -p "$(dirname "$KEY_FILE")"
  if [[ ! -s "$KEY_FILE" ]]; then
    "$PYTHON" -c 'import secrets; print(secrets.token_hex(12))' > "$KEY_FILE"
  fi
  LIVE_KEY="$(<"$KEY_FILE")"
  export LIVE_KEY
}

write_mac_endpoint() {
  mkdir -p "$(dirname "$MAC_ENDPOINT")"
  local asr_flag="0"
  if [[ -n "${LIVE_EARS:-}" ]]; then
    asr_flag="1"
  fi
  "$PYTHON" -c 'import json, os, sys; p=sys.argv[1]; open(p,"w").write(json.dumps({"relay":sys.argv[2],"key":sys.argv[3],"asr":sys.argv[4]}, indent=2)+"\n"); os.chmod(p, 0o600)' \
    "$MAC_ENDPOINT" "$ENDPOINT" "$LIVE_KEY" "$asr_flag"
}

serve() {
  if [[ ! -x "$PYTHON" || ! -s "$LIVENET" ]]; then
    echo "First run: live/omlx.sh setup" >&2
    exit 1
  fi
  if [[ "${LIVE_ASR:-1}" != "0" && ( -n "${QWEN_ASR_TOKEN:-}" || -s "$HOME/.config/qwen3-asr-ane/token" ) ]]; then
    export LIVE_EARS="${LIVE_EARS:-ears_qwen.py}"
    export QWEN_ASR_URL="${QWEN_ASR_URL:-https://junrongs-mac-mini.kooka-haddock.ts.net:8765/v1/audio/transcriptions}"
  fi
  load_key
  write_mac_endpoint

  local run
  run="$RUN_DIR/omlx-$(date +%Y%m%d-%H%M%S)-$$"
  mkdir -p "$run"
  if [[ -n "${LIVE_OPTIONS:-}" ]]; then
    echo "$LIVE_OPTIONS" > "$run/options.json"
  else
    echo '{"sizes":[[1280,736]]}' > "$run/options.json"
  fi
  touch "$run/go"

  "$PYTHON" -u "$LIVE/server.py" "$run" &
  SERVER=$!
  trap 'kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true' EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  while [[ ! -e "$run/ready" ]]; do
    if ! kill -0 "$SERVER" 2>/dev/null; then
      wait "$SERVER"
      exit
    fi
    sleep 0.1
  done

  echo "$ENDPOINT" > "$ENDPOINT_FILE"
  echo "Serving FlashCUA (oMLX) on $ENDPOINT"
  echo "Updated $MAC_ENDPOINT for Live.app. Logs: $run"
  wait "$SERVER"
}

launch_app() {
  local app="$LIVE/mac/Live.app"
  if [[ ! -d "$app" ]]; then
    echo "Live.app not built yet. Run: live/omlx.sh setup" >&2
    exit 1
  fi
  open "$app" --args app --size 1280x736 --tick 100
}

case "${1:-serve}" in
  setup) setup ;;
  serve) serve ;;
  app) launch_app ;;
  help | -h | --help) usage ;;
  *) usage >&2; exit 2 ;;
esac
