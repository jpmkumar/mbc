#!/usr/bin/env bash
# Paper E runner: wraps any Paper E step with ntfy notifications and a log.
# ntfy contract (same as Paper D / Path A): topic from ~/.config/mbc/ntfy_topic
# (or $MBC_NTFY_TOPIC_FILE); silent no-op if the file is missing.
#
# Usage. Short steps (seconds) may run in the foreground:
#   papers/paper_e/scripts/run_paper_e.sh <step-name> <command...>
# Long steps must survive SSH logout. The server has no tmux, so use nohup:
#   nohup papers/paper_e/scripts/run_paper_e.sh <step> <command...> >/dev/null 2>&1 & disown
#   follow the log:  tail -f papers/paper_e/logs/*_<step>.log
#   (screen/tmux also fine where available)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"

[[ $# -ge 2 ]] || { echo "Usage: $0 <step-name> <command...>"; exit 2; }
STEP="$1"; shift

NTFY_TOPIC_FILE="${MBC_NTFY_TOPIC_FILE:-$HOME/.config/mbc/ntfy_topic}"
LOG_DIR="$ROOT/papers/paper_e/logs"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$LOG_DIR/${STAMP}_${STEP}.log"

notify() {
  local title="$1" body="$2" priority="${3:-default}"
  [[ -s "$NTFY_TOPIC_FILE" ]] || return 0
  local topic
  topic="$(tr -d '[:space:]' < "$NTFY_TOPIC_FILE")"
  [[ -n "$topic" ]] || return 0
  curl -fsS -H "Title: $title" -H "Priority: $priority" -d "$body" \
    "https://ntfy.sh/${topic}" >/dev/null 2>&1 || true
}

echo "Paper E step : $STEP"
echo "  command    : $*"
echo "  log        : $LOG"
echo "  git        : $(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
echo "  ntfy       : $([ -s "$NTFY_TOPIC_FILE" ] && echo "on ($NTFY_TOPIC_FILE)" || echo "OFF (no topic file)")"
if [[ -t 1 && -z "${TMUX:-}${STY:-}" ]]; then
  echo "  NOTE       : foreground run — fine for short steps; use nohup (see header) for long ones"
fi
echo

START=$(date +%s)
notify "Paper E started: $STEP" "$(hostname) $(git rev-parse --short HEAD 2>/dev/null) | $*"
set +e
{ echo "# $(date -Iseconds) git=$(git rev-parse HEAD 2>/dev/null) cmd: $*"; "$@"; } 2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}
set -e
MIN=$(( ($(date +%s) - START) / 60 ))
if [[ $RC -eq 0 ]]; then
  notify "Paper E done: $STEP" "OK in ${MIN} min | log $(basename "$LOG") | $(tail -n 3 "$LOG" | tr '\n' ' ' | cut -c1-300)"
else
  notify "Paper E FAILED: $STEP" "exit $RC after ${MIN} min | $(tail -n 5 "$LOG" | tr '\n' ' ' | cut -c1-400)" high
fi
exit $RC
