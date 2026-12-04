#!/usr/bin/env bash
# create_sandbox.sh - Step 0: create the sandbox folder and the manifest on the remote machine.
#
# What:  creates the sandbox (~/difix_sandbox or $DIFIX_SANDBOX) with sub-folders for code, venv, caches, inputs,
#        outputs, logs and tmp; starts manifest.txt; records a BASELINE of ~/.cache, ~/.nv and
#        the user's entries in /tmp, so the cleanup can later prove that this run left nothing
#        there.
# Why:   everything of this test lives in one folder that can be deleted in one safe step.
# How:   run from the laptop with   ssh -o BatchMode=yes <user>@<host> 'bash -s' < create_sandbox.sh
#        (the folder does not exist yet, so the script is streamed instead of copied with scp).
set -euo pipefail
SANDBOX="${DIFIX_SANDBOX:-$HOME/difix_sandbox}"
case "$SANDBOX" in "$HOME"/difix_sandbox|"$HOME"/difix_sandbox_*) ;; *) echo "DIFIX_SANDBOX must be ~/difix_sandbox or ~/difix_sandbox_*" >&2; exit 1 ;; esac
if [ -e "$SANDBOX" ]; then echo "sandbox already exists: $SANDBOX"; exit 1; fi

mkdir -p "$SANDBOX"/{scripts,inputs,outputs,logs,tmp,cache}
MANIFEST="$SANDBOX/manifest.txt"
{
  echo "# Difix test sandbox - every file, folder and process created by this test."
  echo "# Owner: remote user $USER. Delete with cleanup.sh (refuses any path outside ~/difix_sandbox_*)."
} > "$MANIFEST"
for d in "" /scripts /inputs /outputs /logs /tmp /cache; do
  printf '%s | %-7s | %s | %s\n' "$(date '+%F %T')" folder "$SANDBOX$d" "created by create_sandbox.sh" >> "$MANIFEST"
done
printf '%s | %-7s | %s | %s\n' "$(date '+%F %T')" file "$MANIFEST" "this manifest" >> "$MANIFEST"

# Baseline of the places that must stay untouched (compared again at cleanup time).
{
  echo "== ~/.cache (top level, name + mtime)"; ls -1A --time-style=+%s -l "$HOME/.cache" 2>/dev/null || echo "(none)"
  echo "== ~/.nv"; ls -1A --time-style=+%s -l "$HOME/.nv" 2>/dev/null || echo "(none)"
  echo "== /tmp entries owned by $USER"; find /tmp -maxdepth 1 -user "$USER" -printf '%f %T@\n' 2>/dev/null || true
} > "$SANDBOX/logs/baseline_outside.txt"
printf '%s | %-7s | %s | %s\n' "$(date '+%F %T')" file "$SANDBOX/logs/baseline_outside.txt" "baseline of ~/.cache, ~/.nv, /tmp" >> "$MANIFEST"
echo "created $SANDBOX"
du -sh "$SANDBOX"
