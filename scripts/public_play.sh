#!/usr/bin/env bash
# The public live demo on this machine's GPU: tools/play.py --public behind Tailscale Funnel.
#
#   scripts/public_play.sh start   # refuses while a game or another program uses the GPU
#   scripts/public_play.sh stop
#
# The demo site (site/) shows Play while https://<this machine>.ts.net:8443/status answers.
# Funnel uses port 8443 because port 443 is in use on this machine's Tailscale address. The
# server port is not the tool's default (8767), so a private run can never be the public one.
set -euo pipefail
cd "$(dirname "$0")/.."
PORT=8768
FUNNEL=8443
CKPT=runs/fuse/wm.pt
SERVER="tools/play[.]py .*--public"  # found by its command line: no pid file to go stale

gpu_busy() {  # prints GPU users: compute (not a Sunshine stream), or >= 500 MiB (not Xorg)
  nvidia-smi | awk '/Processes:/ {p = 1}
    p && $6 ~ /^(G|C|C\+G)$/ {
      mem = $(NF - 1); sub(/MiB/, "", mem)  # the name can hold spaces: count from the end
      if (($6 ~ /C/ && $0 !~ /sunshine/) || (mem + 0 >= 500 && $0 !~ /Xorg/)) print
    }'
}

start() {
  if pgrep -f "$SERVER" > /dev/null; then
    echo "the demo runs already"
  else
    start_server
  fi
  publish
}

start_server() {
  busy=$(gpu_busy)
  [ -z "$busy" ] || { echo "the GPU is in use, so the demo does not start:"; echo "$busy"; exit 1; }
  mkdir -p logs
  setsid nohup .venv/bin/python -u tools/play.py "$CKPT" --compile --public --port $PORT \
    > logs/public_play.log 2>&1 < /dev/null &
  echo "loading the model and the first frame (about a minute)"
  # /status answers 503 until the first frame is on show
  until curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/status" | grep -q 200; do
    pgrep -f "$SERVER" > /dev/null || { tail -5 logs/public_play.log; exit 1; }
    sleep 3
  done
  # the first steps compile the model for each context length: publish once it keeps up
  echo "warming up"
  until curl -s -m 5 -D - -o /dev/null "http://127.0.0.1:$PORT/frame?seat=0&id=warmup0001" \
    | grep -q -E "X-Rate: (9|10)\."; do
    pgrep -f "$SERVER" > /dev/null || { tail -5 logs/public_play.log; exit 1; }
    sleep 3
  done
}

publish() {
  # without Funnel on the tailnet, tailscale prints a link to turn it on and waits
  if ! out=$(timeout 20 tailscale funnel --bg --https=$FUNNEL "http://127.0.0.1:$PORT" 2>&1); then
    echo "$out"; echo "the demo runs, but only on this machine: fix the Funnel step above, then run start again"
    exit 1
  fi
  host=$(tailscale status --self --json | python3 -c \
    'import json, sys; print(json.load(sys.stdin)["Self"]["DNSName"].rstrip("."))')
  echo "live: https://$host:$FUNNEL/"
}

stop() {
  # without Funnel on the tailnet, tailscale waits for it here too: a time limit
  timeout 10 tailscale funnel --https=$FUNNEL off > /dev/null 2>&1 || true
  pkill -f "$SERVER" || true
  for _ in $(seq 1 40); do pgrep -f "$SERVER" > /dev/null || break; sleep 0.5; done  # CUDA exit
  if pgrep -f "$SERVER" > /dev/null; then echo "the server did not exit in 20 s"; exit 1; fi
  echo "stopped"
}

case "${1:-}" in
  start) start ;;
  stop) stop ;;
  *) echo "usage: $0 start | stop" >&2; exit 2 ;;
esac
