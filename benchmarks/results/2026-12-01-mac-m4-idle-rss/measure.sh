#!/usr/bin/env bash
# Idle RSS per profile, as doc/configuration.md defines it: pion-server's resident
# memory 20 s after it answers PING, no data, --no-auto-embed, one worker.
# Usage: measure.sh <label>=<binary> ... ; rounds interleave the binaries.
set -u
ROUNDS=${ROUNDS:-3}
PORT=${PORT:-6580}
for r in $(seq "$ROUNDS"); do
  for prof in kv vector ai full; do
    for spec in "$@"; do
      label=${spec%%=*}; bin=${spec#*=}
      d=$(mktemp -d)
      (cd "$d" && exec "$bin" -p "$PORT" -w 1 --no-wal --no-auto-detect --no-auto-embed \
         --no-crash-log --profile "$prof" > "$d/server.log" 2>&1) &
      pid=$!
      for _ in $(seq 100); do redis-cli -p "$PORT" PING > /dev/null 2>&1 && break; sleep 0.1; done
      sleep 20
      rss=$(ps -o rss= -p "$pid" | tr -d ' ')
      echo "round=$r profile=$prof binary=$label rss_kb=${rss:-dead}"
      kill "$pid"; wait "$pid" 2> /dev/null
      rm -rf "$d"
    done
  done
done
