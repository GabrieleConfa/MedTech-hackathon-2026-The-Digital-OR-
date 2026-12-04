#!/usr/bin/env bash
# In Play mode: wait until the splat is loaded and splat picking is ready, then print the state.
P="$(cd "$(dirname "$0")/../.." && pwd -W)"  # Windows-style path for --project-path
for i in $(seq 1 40); do
  r=$(unity command script eval --project-path "$P" --no-banner --code 'DigitalOR.Core.Services.TryGet<DigitalOR.Core.ISplatScene>(out var s); return s == null ? "none" : ("loading=" + s.IsLoading + " has=" + s.HasSplat + " pick=" + s.CanPickSplats + " key=" + s.SourceKey);' 2>&1 | tail -1)
  echo "$r" | grep -q "pick=True" && break
  sleep 3
done
echo "$r" | cut -f3
