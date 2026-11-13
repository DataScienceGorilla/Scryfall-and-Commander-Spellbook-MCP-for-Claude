#!/usr/bin/env bash
# Watchdog for an unattended card-lab run: emits one line per notable event so a monitor can react.
#   lab_watch.sh <run log> [stall seconds, default 420]
# Emits: progress milestones, any error/traceback, STALL when the heartbeat log goes quiet, and
# EXIT when the run log says it finished (the runner appends "RUN-END rc=<code>").
LOG="$1"; STALL="${2:-420}"
HB="$(dirname "$0")/lab_reports/heartbeat.log"
last_size=-1; quiet=0; seen=0
while true; do
  if [ -f "$LOG" ]; then
    n=$(wc -l < "$LOG")
    if [ "$n" -gt "$seen" ]; then
      tail -n +"$((seen + 1))" "$LOG" | grep -E --line-buffered "Traceback|Error|FAILED|STALL|RUN-END|^\[|^run |STABILITY|identical|done -|cost \\$" || true
      seen=$n
    fi
    grep -q "RUN-END" "$LOG" && { echo "EXIT: $(grep RUN-END "$LOG" | tail -1)"; exit 0; }
  fi
  size=$( [ -f "$HB" ] && wc -c < "$HB" || echo 0 )
  if [ "$size" = "$last_size" ]; then quiet=$((quiet + 30)); else quiet=0; last_size=$size; fi
  if [ "$quiet" -ge "$STALL" ]; then echo "STALL: no heartbeat for ${quiet}s ($LOG)"; quiet=0; fi
  sleep 30
done
