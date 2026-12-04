<#
run_splat_transform.ps1 - Step 2 of the splat cleanup: SplatTransform presets.

What:  runs PlayCanvas SplatTransform (installed locally in this folder, node_modules) with
       three presets - gentle, default, aggressive - each into its own folder
       <RunDir>\st_<preset>\ . Filters, in this order:
         1. --filter-nan       remove NaN / Inf / zero-rotation Gaussians
         2. --filter-floaters  remove Gaussians that do not contribute to any solid voxel (GPU)
         3. --filter-cluster   keep only the voxel cluster connected to --seed-pos (GPU)
         4. --filter-value     opacity >= threshold ("opacity" in SplatTransform is the real
                               opacity after the sigmoid, not the stored logit)
       No spherical-harmonics filter: all SH bands are kept. Output is a standard .ply.
Why:   the floater and cluster filters look at the splat as a solid volume (GPU voxelisation),
       which catches haze that a point-based filter misses.
       IMPORTANT: SplatTransform's own .ply rewrites the property order and re-encodes the
       opacity logit (last-bit changes in ~5 % of rows). So its output is saved as
       splat_transform_raw.ply and restore_rows.py writes the final cleaned PLY from the
       ORIGINAL input rows (bit-exact deletion). The raw file is deleted afterwards unless
       -KeepRaw is given; its deviations are recorded in result.json.
How it connects: verify_and_report.py then checks every <RunDir>\*\ folder.
       Option names are the ones listed by `splat-transform --help` of v3.13.1 (kebab-case).
       Voxel sizes are in scene units; this splat is metric (1 unit = 1 m), so 0.05 = 5 cm.

Usage (from the repo root, PowerShell):
  .\tools\splat_cleanup\run_splat_transform.ps1 -InputPly data\sala_aruco_v2\results\ply\point_cloud_19999.ply `
      -RunDir outputs\splat_cleanup\20261204_aruco_v2 [-Presets gentle,default] [-SeedPos 0,0,0] [-KeepRaw]
#>
param(
    [Parameter(Mandatory = $true)][string]$InputPly,
    [Parameter(Mandatory = $true)][string]$RunDir,
    [string[]]$Presets = @("gentle", "default", "aggressive"),
    # A point inside the room that is part of the real scene. The default 0,0,0 is ArUco
    # marker 0 on the floor for the sala_aruco_v2 reconstruction.
    [string]$SeedPos = "0,0,0",
    [switch]$KeepRaw
)
$ErrorActionPreference = "Stop"

$here = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $here "..\..")).Path
$st = Join-Path $here "node_modules\.bin\splat-transform.cmd"
$python = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path $st)) { throw "SplatTransform not installed: run 'npm install' in $here" }
$inputFull = (Resolve-Path $InputPly).Path
$stem = [IO.Path]::GetFileNameWithoutExtension($inputFull)

# Preset table. Values: floaters "size,opacity,min contribution" (voxel size in scene units,
# opacity that makes a voxel solid, smallest contribution a Gaussian must make to a solid voxel),
# cluster "resolution,opacity,min" (coarse voxel size), and the opacity threshold.
# gentle uses SplatTransform's own floater defaults.
$table = @{
    "gentle"     = @{ floaters = "0.05,0.1,0.004"; cluster = "0.5,0.999,0.1";  opacity = "0.005" }
    "default"    = @{ floaters = "0.05,0.1,0.01";  cluster = "0.25,0.999,0.1"; opacity = "0.01" }
    "aggressive" = @{ floaters = "0.05,0.2,0.02";  cluster = "0.15,0.999,0.1"; opacity = "0.02" }
}

foreach ($preset in $Presets) {
    if (-not $table.ContainsKey($preset)) { throw "unknown preset '$preset'" }
    $p = $table[$preset]
    $out = Join-Path $RunDir "st_$preset"
    if (Test-Path $out) { throw "$out exists; use a new -RunDir (results are never overwritten)" }
    New-Item -ItemType Directory -Force $out | Out-Null
    $raw = Join-Path $out "splat_transform_raw.ply"
    $stArgs = @("--no-tty", $inputFull,
                "--filter-nan",
                "--filter-floaters", $p.floaters,
                "--filter-cluster", $p.cluster, "--seed-pos", $SeedPos,
                "--filter-value", "opacity,gte,$($p.opacity)",
                $raw)
    # Record the exact command before running it.
    $command = "splat-transform " + ($stArgs -join " ")
    Set-Content -Path (Join-Path $out "command.txt") -Value $command -Encoding utf8
    Write-Host "== $preset : $command"
    & $st @stArgs 2>&1 | Tee-Object -FilePath (Join-Path $out "splat_transform_log.txt")
    if ($LASTEXITCODE -ne 0) { throw "SplatTransform failed for preset $preset (see log)" }

    # Bit-exact deletion: copy the original rows that SplatTransform kept.
    & $python (Join-Path $here "restore_rows.py") --input $inputFull --raw $raw --out $out `
        --name "${stem}_st_$preset.ply" --preset $preset --command-file (Join-Path $out "command.txt")
    if ($LASTEXITCODE -ne 0) { throw "restore_rows.py failed for preset $preset" }
    if (-not $KeepRaw) { Remove-Item $raw }
}
Write-Host "done: $RunDir"
