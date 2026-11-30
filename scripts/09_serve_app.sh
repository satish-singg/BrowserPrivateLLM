#!/usr/bin/env bash
# 09_serve_app.sh - builds the WebAssembly engine if needed and serves the browser app on this computer
# (http://127.0.0.1:8080/app/ by default). Open that address in Chrome, Edge or Firefox on the same
# computer; stop the server with Ctrl+C. The app downloads the model once into the browser's own storage
# (or uses a GGUF file you pick) and runs it in the tab.
#   bash scripts/09_serve_app.sh
#   bash scripts/09_serve_app.sh --port 8090
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
bpl_log_start 09_serve_app
PORT=8080
while (($#)); do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    *) echo "[09_serve_app] unknown argument $1"; exit 1 ;;
  esac
done
bash "$BPL_ROOT/scripts/03_build_engine.sh" | tail -1
if python3 - "$PORT" <<'PY'
import socket, sys
s = socket.socket()
try:
    s.bind(("127.0.0.1", int(sys.argv[1])))
except OSError:
    sys.exit(0)
sys.exit(1)
PY
then
  echo "[09_serve_app] Port $PORT is already in use: the app is probably already being served at http://127.0.0.1:$PORT/app/ (or use --port)."
  exit 0
fi
echo "[09_serve_app] Serving the app at http://127.0.0.1:$PORT/app/  (Ctrl+C to stop)"
exec python3 "$BPL_ROOT/tools/serve_app.py" "$BPL_ROOT" "$PORT"
