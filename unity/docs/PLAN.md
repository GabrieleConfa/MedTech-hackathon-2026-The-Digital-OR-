# Digital OR viewer: plan and task list

Living document. Tick tasks as they land; keep the milestone notes short and factual.

## Modules (one folder + one asmdef + one namespace each, under `Assets/DigitalOR/`)

| Module | Namespace | Responsibility |
|---|---|---|
| Core | `DigitalOR.Core` | Event bus, service locator, shared contracts (interfaces + plain data types). Depends on nothing. |
| Navigation | `DigitalOR.Navigation` | Fly / orbit camera, focus, viewpoints, smooth fly-to. |
| Splat | `DigitalOR.Splat` | Thin wrapper around the splat renderer package; placeholder scene when no splat exists. |
| Measurement | `DigitalOR.Measurement` | Scene scale, point picking, distances, annotations (lines, labels, highlights). |
| Registry | `DigitalOR.Registry` | Named scene objects; JSON file + local socket updates. |
| Proxy | `DigitalOR.Proxy` | Invisible collider layer: boxes, voxels from a point cloud, imported OBJ meshes. |
| Commands | `DigitalOR.Commands` | Versioned JSON command schema, validation, registry of `ICommand` handlers. |
| UI | `DigitalOR.UI` | IMGUI request box, log panel, HUD. |
| Stubs | `DigitalOR.Stubs` | Stereo, clearance heatmap, robot pose stream, voice, desktop XR placeholders. |
| Editor | `DigitalOR.Editor` | Menu items that build the demo scene and config assets (editor only). |
| Tests | `DigitalOR.Tests` | EditMode tests (JSON parsing, validation, scale, registry). |

Rule: modules reference only `DigitalOR.Core` (plus external packages). Only the composition
layers (Editor, Tests) reference several modules.

## Milestones

- [x] **M1** Splat loads, fly camera works (Core, Splat, Navigation, placeholder scene, D3D12/Vulkan)
- [x] **M2** Scene scale and measurement (Measurement, annotations, point picking)
- [x] **M3** Registry + JSON command system + command console (Registry, Commands, UI)
- [x] **M4** ~~LLM provider~~ dropped by decision (2026-12-03): no assistant/LLM layer until the team knows how it will be integrated. Any future integration sends the same JSON commands (console, socket 127.0.0.1:5055, or code).
- [ ] **M5** Proxy mesh + clearance and other stubs
- [ ] **M6** Docs (ARCHITECTURE, HOW_TO_ADD_A_COMMAND, HOW_TO_ADD_A_MODULE, README) and EditMode tests

Each milestone: recompile, zero console errors, short note below.

## Milestone notes

- **M1 (2026-12-03):** real splats load (`or_scene.ply`, then `camera_v3.ply`); robust 2-98
  percentile bounds against floaters; adaptive clip planes. Orientation: Auto up/down flip along Y
  (2026-12-04, `SplatOrientation`); full levelling optional (`autoLevelAndAlignWalls`, off).
- **M2 (2026-12-03/04):** scale per reconstruction key (path|size|mtime); picking on the splat
  (`SplatPickCloud`); accuracy assessment with check lengths (`MeasurementAssessment`, K key,
  `add_check_length` / `assess_measurements` / `remove_check_length`, CSV export).
- **M3 (2026-12-03):** registry (JSON file + socket 127.0.0.1:5055), 15 commands, IMGUI command
  console with examples and schema view. Review pass 2026-12-04: thread safety (AppLog, socket),
  registry JSON type errors, viewpoints per reconstruction.
- **Viewer quality (2026-12-04):** start pose inside the room (`SplatStartPose`, origin + check +
  grid fallback); haze/floater cleaning is offline in `digital-or/tools/splat_cleanup/clean_cpu.py`.
- **Runtime cleaning (2026-12-04):** F2 panel / `set_min_opacity`: opacity threshold per file,
  filtered copy rendered, saved per key. Room barriers (P + click, RANSAC along the click ray, cut on/outside,
  surfaces, F2 on/off safe spot) done 2026-12-04.
- **Next:** measure the real door (height = calibration, width = check), assess; then M5, M6.
