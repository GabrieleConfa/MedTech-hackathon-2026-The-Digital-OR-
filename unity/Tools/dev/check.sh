#!/usr/bin/env bash
# Refresh assets, recompile, wait, then print compile status and the console (first line per entry).
# Usage: bash Tools/dev/check.sh   (Unity Editor must be open with this project)
# Note: a "No Pipeline instance" / "Invalid response format" line right after the refresh is harmless
# (the domain reload interrupts the request); the "status":"completed","failed":false line is what counts.
P="$(cd "$(dirname "$0")/../.." && pwd -W)"  # Windows-style path for --project-path
D="$(dirname "$0")"
U() { unity command "$@" --project-path "$P" --no-banner 2>&1; }
U script eval --code 'UnityEditor.AssetDatabase.Refresh(); return "refreshed";' | tail -1 | cut -c1-60
sleep 2
U script recompile | tail -1 | cut -c1-120
for i in $(seq 1 60); do
  sleep 4
  r=$(U script recompile_status | tail -1)
  if echo "$r" | grep -qE '"status":"(completed|up_to_date|idle)"'; then break; fi
done
echo "$r" | cut -c1-3000
U script eval --file "$D/read_console.cs" | tail -1 | cut -f3 | sed 's/ ## /\n/g' | cut -c1-300
