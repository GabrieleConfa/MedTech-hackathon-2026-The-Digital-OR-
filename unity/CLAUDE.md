# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Unity viewer for the "Digital OR" hackathon (partner BEC Medical): fly through a 3DGS (3D Gaussian
Splatting) reconstruction of a room, calibrate the metric scale, measure distances, assess
measurement accuracy, label objects, and drive everything through a versioned JSON command
interface. This folder is `unity/` inside the `digital-or` repo; the Python pipeline that produces
the splats is the repo root (its own CLAUDE.md, `docs/PIPELINE.md`). **Demo only, not a validated safety system**: never claim
clinical or safety validation in code, docs or UI.

## Status (2026-12-04)

- Unity 6000.6.3f1, Built-in RP, D3D12, legacy Input Manager, IMGUI for all UI.
- Packages: `org.nesnausk.gaussian-splatting` (aras-p v2.0.0, MIT; **never modify its source**),
  `com.unity.pipeline` 1.0.1 (CLI control of the Editor), `com.unity.nuget.newtonsoft-json`.
- Milestones (`docs/PLAN.md`): M1 splat + fly camera, M2 scale + measurement, M3 registry +
  commands + console: **done**. M4 (LLM) **dropped by decision**. M5 (proxy geometry, stubs) and
  M6 (EditMode tests, docs, README) **not started**. Also done beyond the plan: splat picking,
  check-length accuracy assessment, robust bounds, auto up/down orientation, start pose inside
  the room (2026-12-04).
- Current splat: `Assets/StreamingAssets/Splats/camera_v3.ply` (700,701 Gaussians, a bedroom
  with a bed and a door, Y-up). Cleaned copies (from `digital-or/scripts/clean_splat.py`, 2026-12-04,
  not yet judged by the user): `camera_v3_clean.ply` (opacity >= 0.05, 130,765 kept) and
  `camera_v3_clean_op02.ply` (opacity >= 0.02, 301,305 kept). Older: `or_scene.ply` (259,667, Y-up). `sample_statue.spz` = package sample.
- Part of the `digital-or` git repo since 2026-12-04 (`unity/.gitignore`: Library, Temp, csproj, `*.ply`, `*.spz`,
  `StreamingAssets/Splats/`). No absolute paths in committed files: `SplatConfig.asset` ships with empty
  `sourcePath`/`highlightManifestPath`; scenes come from the start menu.
- **Start menu** (`Launcher/`, scene `Scenes/StartMenu.unity`, build index 0): video (drop / Browse / path) +
  objects text -> `scripts/run_pipeline.py` (`PipelineRunner`, `@@PROGRESS/@@RESULT/@@ERROR` lines, Cancel =
  `<run>/CANCEL`) -> `Core.SceneLaunch` -> `DigitalOR_Demo` with the run's PLY + highlights; F10 goes back.
  Repo found by walking up from `Application.dataPath`; paths editable in Settings (PlayerPrefs `dor.launcher.*`).
  Drag and drop only in the Windows player (Win32 hook), Browse also in the Editor.
- Next steps the user expects: measure the real door (height for calibration, width as check
  length) and run the assessment on the better-quality video; then M5/M6.

## Rules from the user (follow exactly)

- **Never launch or close Unity (or any GUI app) from the shell**: the shell runs elevated, so
  `unity open` starts Unity as admin. The user opens/closes Unity via Unity Hub. Drive the open
  Editor only with `unity command ... --project-path`. If Unity must restart, ask the user.
- **No assistant/LLM layer.** Do not add LLM providers, prompts, model ids, API keys, or comments
  that assume an LLM. Senders are described neutrally ("JSON sender"). Do not assume details the
  user did not give.
- When the user asks only for instructions ("tell me what to do, don't do it yourself"), give
  instructions only. Before larger work, say what you plan to do.
- Do not commit unless asked; never commit `.ply`/splat assets.
- Ask before installing anything outside the project, changing project-wide settings (other than
  the Graphics API), or adding paid/heavy dependencies.
- Do not invent APIs: read package source (`Library/PackageCache/...`) when unsure.
- Everything in English. API keys only from environment variables or a git-ignored
  ScriptableObject.
- Commenting rules for every C# file: header block (What / Why / How it connects / Extend),
  `///` docs on everything public, inline comments for the WHY and Unity gotchas.

## Driving the Editor (Unity CLI + Pipeline)

Always pass `--project-path "<path of this unity/ folder>" --no-banner`.
Helpers in `Tools/dev/` (outside Assets, not compiled):

```bash
bash "Tools/dev/check.sh"          # refresh + recompile + wait + print console (first line per entry)
bash "Tools/dev/wait_splat.sh"     # Play mode: wait until splat loaded + picking ready
# Edit mode, no Play needed: pick success rate on a grid of 2880 clicks
unity command script eval --project-path "$P" --no-banner --file Tools/dev/pick_grid_test.cs
unity command script eval --project-path "$P" --no-banner --file Tools/dev/read_console.cs
unity command script eval --project-path "$P" --no-banner --code 'return 1+1;'
unity command editor.playmode start|stop --project-path "$P" --no-banner
unity command capture game_view --width 1280 --height 720 --output-path <png> --project-path "$P" --no-banner
unity command script eval ... --code 'return DigitalOR.EditorTools.DemoSceneBuilder.BuildScene();'  # rebuild demo scene
```

- Run commands in Play mode from code: `Services.TryGet<ICommandExecutor>(out var ex);
  ex.ExecuteJson("{\"version\":1,\"command\":\"list_objects\"}", "test")`.
- Known harmless noise: "No Pipeline instance" / "Invalid response format" / `ObjectDisposedException`
  in `BasePipelineServer` right after a refresh (domain reload interrupts the request); the
  assertion "Mismatched state in DefaultScenario" after refreshing just after stopping Play mode.
- Stale CS2001 errors after deleting files (asset DB missed the deletion): ask the user to close
  Unity, delete `Library/Bee` and `Library/ScriptAssemblies`, reopen via Hub.
- Foreground `sleep` chains are blocked in the agent shell; poll inside a script (as the helpers do).
- `script eval` code runs in the Editor; to test runtime behaviour enter Play mode first.

## Architecture (`Assets/DigitalOR/`)

One folder + asmdef + namespace per module. Modules reference only `DigitalOR.Core`; only Editor
(and future Tests) reference several. Modules talk through interfaces in
`Core/Contracts/*.cs`, registered in `Services` (static locator, `Services.Register/TryGet`) and
through `EventBus` (static, typed events in `Core/Contracts/Events.cs`). Both reset on Play
(`RuntimeInitializeOnLoadMethod(SubsystemRegistration)`). `MainThreadDispatcher` brings work from
socket/worker threads to the main thread; `AppLog` logs + publishes `LogMessage` (thread-safe).
`InputGate` lets UI claim keyboard/pointer so typing does not move the camera.

| Module | Main types | Notes |
|---|---|---|
| Core | `Services`, `EventBus`, `AppLog`, `InputGate`, `BoxMath`, `SessionContext`, contracts | `ISplatScene`, `ISceneScale`, `IMeasurementService`, `IAnnotationService`, `IObjectRegistry`, `ICameraNavigator`, `IProxyGeometry`, `IClearanceVisualizer`, `ICommandExecutor`, `IMeasurementAssessment`, `ISplatCleaning`, `ISceneWalls` |
| Splat | `SplatSceneHost`, `GaussianSplatBackend`, `PlyPositionStats`, `SplatPickCloud`, `SplatOrientation`, `SplatStartPose`, `SplatCleaning`, `PlyFilter`, `SplatWalls`, `PlaceholderOperatingRoom` | After a `.ply` loads, a worker task computes orientation + robust bounds + start pose, then announces `SplatSceneChanged`; a second task builds the pick cloud |
| Navigation | `CameraNavigator`, `NavInput` | Fly/orbit, focus, viewpoints, adaptive clip planes |
| Measurement | `SceneScale`, `MeasurementService`, `AnnotationRenderer`, `PointPicker`, `MeasurementAssessment` | Meters only after calibration |
| Registry | `ObjectRegistry`, `RegistryJson`, `RegistrySocketServer` | JSON file (polled) + TCP socket 127.0.0.1:5055 (JSON lines) |
| Commands | `CommandHost`, `CommandRegistry`, `CommandParser`, `CommandValidator`, `Handlers/*` | Newtonsoft via `overrideReferences` + `precompiledReferences` |
| UI | `StatusHud`, `CommandConsole` | IMGUI; only Core |
| Editor | `DemoSceneBuilder` | Builds `Scenes/DigitalOR_Demo.unity` and the config assets in `Config/` |

Configs (ScriptableObjects in `Assets/DigitalOR/Config/`): `SplatConfig` (source path,
orientation, bounds, picking), `NavigationConfig`, `MeasurementConfig` (scale, pick radius,
check lengths, colors), `RegistryConfig` (json path, socket port).

### JSON command interface (schema v1)

Envelope: `{"version":1,"command":"<name>","args":{...}}` or
`{"version":1,"commands":[...],"reply":"..."}`; an array of envelopes is also accepted. The
validator rejects unknown args; `Target` args accept an object id/alias, a pronoun ("it",
"that"...) or a point `[x,y,z]`. Max 20 commands. The console's "Schema" button shows the full
schema. Commands: `look_at`, `fly_to`, `save_viewpoint`, `highlight_object`, `get_object_info`,
`list_objects`, `measure_distance`, `set_scale`, `show_clearance` (needs M5),
`clear_annotations`, `add_check_length`, `assess_measurements`, `remove_check_length`,
`create_proxy_mesh` (needs M5), `load_splat`, `set_min_opacity`, `set_highlight`. Add a command: class in `Commands/Handlers/` deriving
`CommandBase`, register it in `BuiltInCommands.RegisterAll`.

Socket message types: `ping`, `registry` (registry JSON), `remove`, `get_registry`, `command`
(or any object with `command`/`commands`).

### Controls (also in the F1 help)

Right drag look/orbit, WASD + Q/E move, Shift/Ctrl faster/slower, scroll speed/zoom, O fly/orbit,
F focus last object, H overview, T table gap sequence (TableGapSequence), F3 hide/show the whole HUD incl. console (StatusHud.HudHidden; the T gap label stays), 1..9 go to viewpoint, Alt+1..9 save viewpoint, left click
select, M measure (two clicks = one distance, repeatable; readout box shows the last one;
Backspace/Delete removes the last), C calibrate, K check length, Esc cancel, ` console,
Ctrl+Enter run JSON, F1 help, F2 cleaning panel (opacity threshold per file; room barriers + on/off only with enableWalls),
P room barrier mode (only with enableWalls; click a wall/floor/ceiling; Backspace removes the last).

## Domain behaviour and gotchas

- **Orientation:** `SplatConfig.orientationMode = Auto` (default) only decides whether the file is
  up or down along the hint axis (Y) and flips 180 degrees if needed; nothing else rotates (the
  user wants only the Y axis, not levelling). `autoLevelAndAlignWalls` (default off) also levels
  the tilt and aligns walls. Method: flat Gaussians' thinnest axis = surface normal; scatter
  matrix eigenvectors = room directions; up = side away from the splat mass (floor/furniture).
  Both real files are +Y up (camera_v3 tilted 15.1 deg, or_scene 9.3 deg). `flipYDown` is only the
  fallback (Manual mode, `.spz`, URLs) and is off. `mirrorX` (scale -1) is ON and verified (2026-12-04, data/raw/sala): 3DGS files are right-handed, the package copies positions unchanged, so without it the room is mirrored (checked against a real frame from its COLMAP pose: SIEMENS text reads correctly only with the mirror).
- **Robust bounds:** floaters stretch the raw box to ~50,000+ units for a ~18-unit room. The
  2-98 percentile box is used for framing, overview, fly speed and clip planes
  (far = diagonal x 10, near = clamp(diagonal x 0.0002, 0.0005, 0.1)).
- **Start pose** (`SplatStartPose`, user wants an "always true" start inside the room): the
  reconstruction's origin (COLMAP/gsplat recentre on the mean camera position, and the video is
  filmed inside), checked: inside the 2-98 box and nearest visible Gaussian (opacity >= 0.05)
  >= `startMinClearanceFraction` (0.03) x box diagonal. Fallback: occupancy grid + BFS distance
  transform, best clearance - 0.5 x distance from centre within the inner 20-80 % of the box. Look
  direction = horizontal direction to the median of visible Gaussians, pitch
  `NavigationConfig.startPitchDegrees` (10) down. Order on load: saved viewpoint "start" > start
  pose (`startInsideRoom`) > framing from outside. Real files: origin passes (2.2 / 1.6 units
  free, 11.6 / 9.6 % of the diagonal); ~0.3-0.5 s extra load time.
- **Splat picking** (`SplatPickCloud`): ray marching through the Gaussians' shapes (rotation +
  scales), front-to-back compositing, picked depth = where accumulated opacity reaches
  `pickStopOpacity` (0.5), i.e. the surface the render shows; retry rings at 3 and 6 px
  (`MeasurementConfig.splatPickRadiusPixels`), nearest hit wins. Gaussians below opacity 0.05
  ignored. Offline grid test (`Tools/dev/pick_grid_test.cs`, Edit mode): 100 % of 2880 clicks
  succeed, ~1.8 ms per pick (the old centre-cluster method: 12 %; kept only as the fallback for
  plain point clouds). Pick order in `PointPicker.TryPick`: proxy colliders -> splat -> registry
  boxes. In M/C/K modes a white hover cross shows where a click lands (re-picked <= 10x/s).
- **Scale:** arbitrary units until calibrated; `ISceneScale.FormatDistance` never shows meters
  uncalibrated. **Not saved between sessions** (user decision 2026-12-04: "I need to measure
  everything every time"): `persistCalibrationPerSource` and `persistCheckLengths` are off, so
  stopping Play clears scale, check lengths and measurements. The code can still save per
  reconstruction key if those flags are turned on.
- **Reconstruction key** (`ISplatScene.SourceKey`) = full path | size | mtime: a retrained file
  under the same name gets a new key, so scale, viewpoints and check lengths do not leak.
- **Check lengths:** tape-measured lengths, NOT the calibration reference (e.g. calibrate with the
  door height, check the door width). Kept in memory for the session (saving off). Report: per
  check error, mean abs error, RMSE, worst, implied scale (least squares sum(T*u)/sum(u^2)),
  repeatability (std of repeated names). CSV export via `assess_measurements {"export_csv":true}`.
- **Persistence** in `Application.persistentDataPath` =
  `Application.persistentDataPath` (Windows: `%USERPROFILE%/AppData/LocalLow/DefaultCompany/Digital OR`): `digital_or_viewpoints.json`
  (v2, per key) and exported `digital_or_checks_*.csv`. `digital_or_scale.json` /
  `digital_or_checks.json` are written only if their persist flags are turned on.
- **3DGS .ply:** binary little endian; positions x,y,z used unchanged by the package; opacity is a
  logit, scales are logs, `rot_0..3` = w,x,y,z. Changing the orientation changes world
  coordinates: saved viewpoints and registry entries in `unity_world` frame then point elsewhere.
- Registry JSON: `{"version":1,"frame":"unity_world"|"reconstruction","objects":[{id,center,size,
  rotation_xyzw|rotation_wxyz|rotation_euler_deg,...}]}`; plain `rotation` is rejected as ambiguous.
- With a real splat loaded, the registry is empty unless a JSON file/socket provides objects, so
  object commands ("robot", "patient_table") fail with "Unknown object" until then.

- **Current scene (2026-12-04): the CLEANED `sala_aruco_v2` splat**, user-approved ("beautiful"):
  `digital-or/outputs/splat_cleanup/20261204_aruco_v2/st_gentle/point_cloud_19999_st_gentle.ply`
  (941,966 Gaussians; delete-only cleanup, coordinates bit-identical to the original), highlights
  `digital-or/outputs/seg_aruco/highlights_st_gentle` (remapped with kept_indices.npy).
  Original: `digital-or/data/sala_aruco_v2` (1,000,000 Gaussians). The
  teammate's pipeline scaled COLMAP with 15 cm ArUco markers before training, so the PLY is in
  **meters**, Y up, origin = marker 0 on the floor (checked: floor at y = 0, table top ~0.93 m).
  `MeasurementConfig.startCalibrated = true`, 1 m per unit. **Turn it off again (or set the
  factor) before loading a non-metric PLY** such as the old `data/raw/sala` one (0.41 m/unit).
- **Player builds** (2026-12-04): a Windows development build failed with the package's "Could
  not read PLY vertex data" (its AsyncReadManager read of a local file) for a PLY that loads in
  the Editor. In a player `GaussianSplatBackend` now loads local files directly as a `file://`
  URL (package's UnityWebRequest path; verified in the build, all 660,595 Gaussians); the Editor
  keeps the fast local read and retries once as a URL only if it fails. (Retrying in the player
  also worked, but the package's error for the first attempt showed in the dev-build console.) Unity splash
  screen and logo are off in Player Settings (user request).
- **Highlights of segmented objects** (`SplatHighlights`, `ISceneHighlights`, 2026-12-04): the
  Python segmentation (digital-or `src/segmentation`, SAM 3 on the laptop's Arc GPU) labels the
  Gaussians of an object; `export_highlights.py` bundles results into a folder (`highlights.json`
  + `<id>.labels`, one byte per Gaussian in PLY row order). `SplatConfig.highlightManifestPath`
  points at that folder. On load it is read on a worker and **SHA-256-checked against the loaded
  .ply** (labels are row indices; any other file gets nothing). Enabled objects are painted in
  the same filtered copy as the opacity threshold (`PlyFilter.Recolor`: f_dc = colour, f_rest = 0;
  part of the cache signature `|h`), toggled in F2 or with `set_highlight {object, enabled}`
  (`{}` lists them). Each object is also upserted into the registry (source "segmentation", box =
  2-98 % of its centres mapped through the splat transform incl. mirror), so `highlight_object`,
  measuring and clearance work by name; the prompt is an alias ("MRI machine" -> `ct_scanner`).
  Verified on `data/raw/sala`: robot_arm 9,762 (red), white_box 2,378 (green), ct_scanner 18,791
  (blue) painted correctly from a real camera pose; all off restores the plain copy.
- **Runtime cleaning** (`SplatCleaning`, `ISplatCleaning`, 2026-12-04): user wants the opacity
  threshold tuned per `.ply` (a fixed 0.05 left holes in the walls). The package has no runtime
  cutoff and loads only from a path, so `PlyFilter` writes a filtered copy (opacity-only, rows
  copied byte for byte) to `Application.temporaryCachePath/CleanedSplats/<FNV hash of key>_op<t>.ply`
  and `SplatSceneHost.SwapRenderPath` reloads only the renderer (~6 s for camera_v3). SourcePath,
  SourceKey, orientation, bounds, start pose stay from the source, so camera/scale/check lengths
  do not reset; the pick cloud uses max(pickMinOpacity, threshold). Threshold saved per key in
  `digital_or_cleaning.json` (`persistCleaningPerSource`); next load uses the cached copy directly
  (one load). Opacity-only counts differ from `clean_splat.py` (which also drops scale/box/isolated):
  camera_v3 at 0.02 = 329,638 here vs 301,305 there.
- **Room barriers: OFF by default** (user request 2026-12-04: back to the threshold only).
  `SplatConfig.enableWalls = false` disables the whole feature: no `ISceneWalls` service, no cut,
  no surfaces, no P mode, no F2 barrier section. Set it true to bring everything below back.
- **Room barriers** (`SplatWalls`, `ISceneWalls`, 2026-12-04; user rule: Gaussians ON or OUTSIDE
  a barrier are cut, everything inside the room stays): P mode + click -> RANSAC in a cylinder
  around the click ray (radius `wallFitRadiusFraction` 0.06 x diagonal, from 1 radius before to 2
  behind the picked point, opacity >= `wallMinOpacity` 0.01), then region growing (2.5 radii) for
  the tilt; inside = camera side. Why the cylinder: clicks land in the haze in front of plain
  walls (camera_v3: 1.4 units in front of the wall, 0.65 above the floor). camera_v3's floor really
  is ~9.5 deg off file +Y (not levelled). Cut: dot(n,p)+d > barrier thickness
  (`wallBarrierFraction` 0.008 x diagonal, F2 slider) in the same filtered copy as the threshold
  (`PlyFilter.TryWriteFiltered`); a thick barrier also cuts things hanging on the wall (the
  picture). Surfaces: polygons clipped by the other barriers + room box, shader
  `DigitalOR/WallSurface` (opaque queue, ZWrite On -> drawn before the splats, which depth-test
  against it; verified: splats render at `CameraEvent.BeforeForwardAlpha` with the camera depth).
  Picking: splat first, surface where nothing nearer. Pick cloud = the rendered file. Saved per
  key in `digital_or_walls.json`. **Master switch `ISceneWalls.Enabled`** (F2 checkbox, stored
  globally in the same file): off = safe spot, only the opacity threshold (barriers stay saved).
  Infinite planes: fine for box-like rooms only. A wrong click (e.g. on the bed) cuts a lot:
  Backspace in P mode removes the last barrier.

- **Table gap sequence (2026-12-04, `Measurement/TableGapSequence.cs`, on the Measurement object):** T plays 5 s:
  central table (red sweep, 0-1.2 s), blue table (blue, 1.2-2.4 s), a line grows between their facing sides
  with a running length (2.4-4.4 s), then "length ± error" (T again hides). Highlights here are an OVERLAY
  (shader `DigitalOR/HighlightPoints`, soft discs on the labelled Gaussian centres with opacity >= 0.1, ZTest
  Always) because recolouring = rewrite + reload of the .ply (seconds). Points come from
  `ISceneHighlights.TryGetObjectPoints` (worker reads the labelled rows with `PlyPositionStats.ReadSelectedRows`).
  Gap: voxel-thinned sets, nearest central point per blue point, 2 % closest pairs -> ends + length; error =
  sqrt(edge^2 + (scale rel x L)^2), edge = spread of the 5 % closest distances + Gaussian size; scale rel = mean
  abs relative error of check lengths if any, else `assumedScaleRelativeError` (1 %, labelled "assumed").
  Verified on `finishv1/02` + `..._BEST_highlights_tables`: 1.02 m ± 0.02 m (edges ±0.013 m). F2 recolour
  switches still exist; `ISceneHighlights.SetEnabled(IReadOnlyList<string>, ...)` switches a group with one reload.

## Open items

- M5: Proxy module (`IProxyGeometry`: boxes from registry, voxels from PLY points, OBJ import) and
  Stubs (`IClearanceVisualizer` clearance heatmap, stereo rig, robot pose stream, voice, desktop XR).
- M6: EditMode tests (parser, validator, registry JSON, scale, BoxMath, PlyPositionStats,
  SplatOrientation), docs (ARCHITECTURE, HOW_TO_ADD_A_COMMAND, HOW_TO_ADD_A_MODULE), README with
  the demo disclaimer, MIT license of the splat package, note on the non-commercial INRIA 3DGS
  license, controls, what data to provide; a small Python socket client in `Tools/`.
- Known minor issue: a middle-mouse drag that starts over the console still pans the camera.
- `docs/PLAN.md` is the living task list; keep it in step with this file.
