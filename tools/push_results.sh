#!/bin/bash
# Commit and push results/ from Alpine as Antoni, every 20 minutes, until a STOP file appears.
cd "$(dirname "$0")/.."
while true; do
  git add results/ >/dev/null 2>&1
  if ! git diff --cached --quiet; then
    git -c user.name="Antoni Czolgowski" -c user.email="antoni.czolgowski@gmail.com" commit -q -m "Replay results, $(date '+%H:%M')" && git push -q origin HEAD:main && echo "pushed $(date '+%H:%M:%S')"
  fi
  [ -f results/STOP_PUSH ] && break
  sleep 1200
done
