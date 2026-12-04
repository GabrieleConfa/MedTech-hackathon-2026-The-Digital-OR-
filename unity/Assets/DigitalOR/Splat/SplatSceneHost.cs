// -----------------------------------------------------------------------------------------------
// SplatSceneHost.cs  (module: Splat)
//
// What:  The scene component that owns the reconstruction: it loads the splat through an
//        ISplatBackend, applies the axis correction from SplatConfig, falls back to the
//        placeholder operating room, and exposes all of that through Core's ISplatScene.
// Why:   Other modules need "where is the scene, how big is it, is it loaded?" without knowing
//        which renderer is used. This is the module's single public entry point.
// How it connects:
//   * Registers itself as ISplatScene in Services (Awake).
//   * Publishes SplatSceneChanged when loading starts, succeeds or fails. For a .ply, "succeeds"
//     is announced only after the robust bounds are computed (PlyPositionStats, worker thread), so
//     listeners such as the camera frame the room once, with the right box.
//   * Also estimates a camera start pose inside the room (SplatStartPose) on the same worker
//     task and exposes it through ISplatScene.TryGetStartPose.
//   * Owns SplatCleaning (ISplatCleaning): the renderer may show a filtered copy of the source
//     (m_RenderPath) while everything else (SourcePath, SourceKey, analysis, picking) refers to
//     the source. SwapRenderPath reloads only the renderer and keeps all analysis results.
//   * Owns SplatHighlights (ISceneHighlights): painted segmented objects, in the same filtered copy.
//   * Owns SplatWalls (ISceneWalls): room barriers; their cut goes into the same filtered copy,
//     and TryPickSplat also hits their surfaces. The pick cloud is built from the file the
//     renderer shows, so cut Gaussians cannot be picked.
//   * Upserts placeholder objects into IObjectRegistry (if one is registered) and removes them
//     again when a real splat loads.
// Extend: a different renderer -> new ISplatBackend + change CreateBackend(). New placement
//        options -> SplatConfig + ApplyAxisCorrection().
//
// Hierarchy created at runtime:
//   SplatSceneHost (this)            world frame of the app
//    |- Reconstruction               axis correction (flip Y-down, mirror, extra rotation, offset)
//    |   '- GaussianSplat            renderer component (backend)
//    '- PlaceholderOperatingRoom     only when no splat is shown
// -----------------------------------------------------------------------------------------------
using System;
using System.IO;
using System.Threading.Tasks;
using DigitalOR.Core;
using UnityEngine;

namespace DigitalOR.Splat
{
    /// <summary>
    /// Owns the rendered reconstruction (splat or placeholder) and implements <see cref="ISplatScene"/>.
    /// </summary>
    [DefaultExecutionOrder(-500)]
    public sealed class SplatSceneHost : MonoBehaviour, ISplatScene
    {
        /// <summary>Which file to show and how to place it.</summary>
        [Tooltip("Splat configuration asset (path, axis correction, placeholder).")]
        [SerializeField] private SplatConfig config;

        private Transform m_Reconstruction;
        private ISplatBackend m_Backend;
        private GameObject m_Placeholder;
        private Bounds m_PlaceholderBounds;
        private bool m_PendingLoad;
        private string m_SourcePath = string.Empty;
        // What the renderer actually loads: m_SourcePath, or a filtered copy (SplatCleaning).
        private string m_RenderPath = string.Empty;
        private SplatCleaning m_Cleaning;
        private SplatWalls m_Walls;
        private SplatHighlights m_Highlights;
        // A renderer-only reload (SwapRenderPath) is running; m_SwapDone is told the outcome.
        private bool m_PendingSwap;
        private Action<bool> m_SwapDone;

        // Robust bounds (measured along m_BoxAxis*, see below) and the worker task computing them.
        // m_LoadGeneration increases with every Load call, so a task started for an older file is
        // ignored when it finishes late.
        private Bounds? m_RobustLocalBounds;
        // Axes (file coordinates) along which m_RobustLocalBounds was measured: the file axes, or
        // the upright room axes from the Auto orientation (right, up, forward).
        private Vector3 m_BoxAxisX = Vector3.right, m_BoxAxisY = Vector3.up, m_BoxAxisZ = Vector3.forward;
        private string m_SourceKey;
        private Task<AnalysisResult> m_BoundsTask;
        // Camera start pose inside the room (file coordinates), or null (see SplatStartPose).
        private StartPoseEstimate? m_StartPose;
        // Rotation from the file frame to an upright, levelled frame (Auto orientation), or null.
        private Quaternion? m_AutoRotation;
        private int m_BoundsGeneration, m_LoadGeneration;

        // Splat centres for picking, built on a worker thread after the load is announced (picking
        // is not needed to show the scene, so it does not delay SplatSceneChanged).
        private SplatPickCloud m_PickCloud;
        private Task<(SplatPickCloud cloud, string summary)> m_PickTask;
        private int m_PickGeneration;

        // Everything the analysis worker computes for one file (fields, so TryXxx can write to them).
        private sealed class AnalysisResult
        {
            public bool ok;
            public Bounds box;
            public string summary;
            public bool orientOk;
            public OrientationEstimate orient;
            public string orientSummary;
            public bool startOk;
            public StartPoseEstimate start;
            public string startSummary;
        }

        /// <summary>The configuration asset in use (may be null; defaults are then used).</summary>
        public SplatConfig Config => config;

        /// <inheritdoc />
        public Transform Root => transform;

        /// <inheritdoc />
        public Transform ReconstructionFrame => m_Reconstruction != null ? m_Reconstruction : transform;

        /// <inheritdoc />
        public bool HasSplat => m_Backend != null && !m_Backend.IsLoading && m_Backend.Count > 0;

        /// <inheritdoc />
        public bool IsLoading => (m_Backend != null && m_Backend.IsLoading) || m_BoundsTask != null;

        /// <inheritdoc />
        public string LoadError { get; private set; }

        /// <inheritdoc />
        public bool UsingPlaceholder => m_Placeholder != null;

        /// <inheritdoc />
        public string SourcePath => m_SourcePath;

        /// <inheritdoc />
        public string ResolvedLocalPath => ResolveLocalPath(m_SourcePath);

        /// <inheritdoc />
        public string SourceKey
        {
            get
            {
                if (IsLoading) return null;
                if (UsingPlaceholder) return "<placeholder>";
                return HasSplat ? m_SourceKey : null;
            }
        }

        /// <inheritdoc />
        public bool CanPickSplats => HasSplat && m_PickCloud != null;

        /// <inheritdoc />
        public bool TryPickSplat(Ray worldRay, float pixelAngleRadians, float tolerancePixels, out Vector3 worldPoint, out string message)
        {
            worldPoint = default;
            if (!HasSplat) { message = "no splat loaded"; return false; }
            if (m_PickCloud == null)
            {
                message = m_PickTask != null ? "splat picking data is still being read; try again in a moment"
                                             : "splat picking is unavailable (disabled, not a local .ply, or reading failed)";
                // The barrier surfaces can still be hit.
                var bt = m_Backend.Transform;
                var bo = bt.InverseTransformPoint(worldRay.origin);
                var bd = bt.InverseTransformDirection(worldRay.direction);
                if (!m_Walls.Raycast(bo, bd, out var tw)) return false;
                worldPoint = bt.TransformPoint(bo + bd * tw);
                message = "barrier surface";
                return true;
            }
            // Work in the .ply's own frame: the cloud stores file coordinates. InverseTransformPoint
            // and InverseTransformDirection undo the axis correction; with a uniform scale angles
            // are preserved, so the pixel angle is the same in both frames.
            var t = m_Backend.Transform;
            var origin = t.InverseTransformPoint(worldRay.origin);
            var dir = t.InverseTransformDirection(worldRay.direction);
            float pixelTan = Mathf.Tan(Mathf.Clamp(pixelAngleRadians, 1e-6f, 0.05f));
            // Retry rings at half and full tolerance (e.g. 3 px and 6 px).
            float[] rings = tolerancePixels > 0.5f ? new[] { tolerancePixels * 0.5f, tolerancePixels } : null;
            float stop = config != null ? config.pickStopOpacity : 0.5f;
            int k = config != null ? config.pickClusterSize : 4;
            float window = config != null ? config.pickDepthWindowFactor : 8f;
            bool hit = m_PickCloud.TryPick(origin, dir, pixelTan, stop, rings, k, window, out var local, out message);
            // A barrier surface in front of the splat hit (or where the splat has a hole) wins: it
            // is what the image shows there. Distances along the ray, in units of |dir|.
            float tSplat = hit ? Vector3.Dot(local - origin, dir) / dir.sqrMagnitude : float.PositiveInfinity;
            if (m_Walls.Raycast(origin, dir, out var tWall) && tWall < tSplat)
            {
                local = origin + dir * tWall;
                message = "barrier surface";
                hit = true;
            }
            if (!hit) return false;
            worldPoint = t.TransformPoint(local);
            return true;
        }

        /// <inheritdoc />
        public bool TryGetStartPose(out Vector3 worldPosition, out Vector3 worldLookTarget)
        {
            worldPosition = worldLookTarget = default;
            if (!HasSplat || !m_StartPose.HasValue) return false;
            // Converted on every call, so the pose follows any later change of the axis correction.
            var t = m_Backend.Transform;
            worldPosition = t.TransformPoint(m_StartPose.Value.position);
            worldLookTarget = t.TransformPoint(m_StartPose.Value.lookTarget);
            return true;
        }

        /// <inheritdoc />
        public int SplatCount => HasSplat ? m_Backend.Count : 0;

        /// <inheritdoc />
        public Bounds WorldBounds
        {
            get
            {
                if (HasSplat && m_RobustLocalBounds.HasValue) return TransformBoxAlongAxes(m_Backend.Transform, m_RobustLocalBounds.Value);
                return RawWorldBounds;
            }
        }

        /// <inheritdoc />
        public Bounds RawWorldBounds
        {
            get
            {
                if (HasSplat) return TransformBounds(m_Backend.Transform, m_Backend.LocalBounds);
                if (UsingPlaceholder) return m_PlaceholderBounds;
                return new Bounds(transform.position, Vector3.one);
            }
        }

        private void Awake()
        {
            if (config == null)
            {
                // Run with defaults rather than failing; the Inspector should still get a real asset.
                config = ScriptableObject.CreateInstance<SplatConfig>();
                AppLog.Warn("Splat", "No SplatConfig assigned; using defaults (placeholder scene).");
            }
            if (SceneLaunch.HasOverride)
            {
                // A run chosen in the start menu: work on a copy, so the config asset keeps its
                // paths (in the Editor a runtime change would be saved into the asset).
                config = Instantiate(config);
                config.sourcePath = SceneLaunch.PlyPath;
                config.highlightManifestPath = SceneLaunch.HighlightsPath ?? string.Empty;
                AppLog.Info("Splat", $"Run from the start menu: {SceneLaunch.PlyPath}" +
                                     (SceneLaunch.HighlightsPath != null ? $" (highlights {SceneLaunch.HighlightsPath})" : " (no highlights)"));
            }
            Services.Register<ISplatScene>(this);
            m_Walls = new SplatWalls(this, config);
            m_Highlights = new SplatHighlights(this, config);
            m_Cleaning = new SplatCleaning(this, config, m_Walls, m_Highlights);
            m_Walls.Changed += m_Cleaning.RequestApply; // a new barrier re-cuts the rendered copy
            m_Highlights.Changed += m_Cleaning.RequestApply; // painting lives in the same copy
            Services.Register<ISplatCleaning>(m_Cleaning);
            Services.Register<ISceneHighlights>(m_Highlights);
            // enableWalls off = threshold-only viewer: no barrier service, so no F2 barrier section and no P mode.
            if (config.enableWalls) Services.Register<ISceneWalls>(m_Walls);

            var recon = new GameObject("Reconstruction");
            recon.transform.SetParent(transform, false);
            m_Reconstruction = recon.transform;
            ApplyAxisCorrection();
        }

        private void Start()
        {
            // Start (not Awake): by now every module's Awake has run, so the object registry is
            // registered and placeholder objects can be added to it.
            Load(config.sourcePath);
        }

        private void OnDestroy()
        {
            Services.Unregister<ISplatScene>(this);
            Services.Unregister<ISplatCleaning>(m_Cleaning);
            Services.Unregister<ISceneHighlights>(m_Highlights);
            if (config.enableWalls) Services.Unregister<ISceneWalls>(m_Walls);
        }

        /// <inheritdoc />
        public void Load(string path)
        {
            m_SourcePath = path?.Trim() ?? string.Empty;
            LoadError = null;
            m_LoadGeneration++;
            m_RobustLocalBounds = null;
            m_BoxAxisX = Vector3.right; m_BoxAxisY = Vector3.up; m_BoxAxisZ = Vector3.forward;
            m_AutoRotation = null;
            m_StartPose = null;
            ApplyAxisCorrection(); // back to the manual flags until the new file's estimate is ready
            m_SourceKey = null;
            m_BoundsTask = null; // a running task is not cancelled, only ignored (see m_LoadGeneration)
            m_PickCloud = null;
            m_PickTask = null;
            m_PendingSwap = false; // a running renderer swap belongs to the previous file
            m_SwapDone = null;
            m_RenderPath = m_SourcePath;
            m_Walls.BeginSource(null, null);          // forget the previous file's barriers
            m_Cleaning.BeginSource(null, null, null); // and its cleaning state

            if (string.IsNullOrEmpty(m_SourcePath))
            {
                UnloadSplat();
                ShowPlaceholder("no splat path configured");
                return;
            }

            // Fail early with a clear message for local files that do not exist (URLs are left to
            // the backend, which downloads them).
            if (!IsUrl(m_SourcePath) && ResolveLocalPath(m_SourcePath) == null)
            {
                LoadError = $"File not found: '{m_SourcePath}' (checked absolute, StreamingAssets and working directory).";
                AppLog.Error("Splat", LoadError);
                UnloadSplat(); // otherwise a previously loaded splat would stay visible under the placeholder
                ShowPlaceholder("splat file missing");
                return;
            }

            if (m_Backend == null) m_Backend = CreateBackend();
            m_Backend.ApplyRenderSettings(config);
            // The renderer may load a cached filtered copy (saved opacity threshold for this file).
            // Barriers first: the cached copy's name depends on them.
            var key = BuildSourceKey(m_SourcePath);
            m_Walls.BeginSource(key, ResolvedLocalPath);
            m_Highlights.BeginSource(ResolvedLocalPath);
            m_RenderPath = m_Cleaning.BeginSource(m_SourcePath, key, ResolvedLocalPath);
            m_Backend.Load(m_RenderPath);
            m_PendingLoad = true;
            AppLog.Info("Splat", $"Loading splat '{m_SourcePath}'...");
            EventBus.Publish(new SplatSceneChanged { status = $"loading {m_SourcePath}" });
        }

        private void Update()
        {
            m_Cleaning.Update();
            m_Walls.Update();
            m_Highlights.Update();
            if (m_PendingSwap && m_Backend != null && !m_Backend.IsLoading) FinishSwap();
            if (m_PickTask != null && m_PickTask.IsCompleted) FinishPickCloud();
            if (m_BoundsTask != null)
            {
                if (m_BoundsTask.IsCompleted) FinishBoundsAnalysis();
                return;
            }
            if (!m_PendingLoad || m_Backend == null || m_Backend.IsLoading) return;

            // The backend finished (successfully or not) since the last frame.
            m_PendingLoad = false;
            if (!string.IsNullOrEmpty(m_Backend.Error) || m_Backend.Count == 0)
            {
                if (m_RenderPath != m_SourcePath)
                {
                    // A cached filtered copy failed (e.g. damaged): load the source instead; the
                    // saved threshold is re-applied (and the copy rewritten) once it is shown.
                    AppLog.Warn("Splat", $"The cached filtered copy could not be loaded ({m_Backend.Error}); loading the source file.");
                    m_Cleaning.ForgetCachedCopy();
                    m_RenderPath = m_SourcePath;
                    m_Backend.Load(m_RenderPath);
                    m_PendingLoad = true;
                    return;
                }
                LoadError = string.IsNullOrEmpty(m_Backend.Error) ? "File loaded but contains no splats." : m_Backend.Error;
                AppLog.Error("Splat", $"Splat load failed: {LoadError}");
                UnloadSplat();
                ShowPlaceholder("splat load failed");
                return;
            }

            HidePlaceholder();
            m_SourceKey = BuildSourceKey(m_SourcePath);
            if (!TryStartBoundsAnalysis()) AnnounceLoaded();
        }

        // Starts the robust-bounds computation on a worker thread for local .ply files.
        // Returns false when it does not apply (disabled, .spz, URL), so the load is announced now.
        private bool TryStartBoundsAnalysis()
        {
            var local = ResolvedLocalPath;
            bool autoOrient = config.orientationMode == SplatConfig.OrientationMode.Auto;
            if ((!config.useRobustBounds && !autoOrient && !config.computeStartPose) || local == null ||
                !local.EndsWith(".ply", StringComparison.OrdinalIgnoreCase)) return false;

            // Copy config values: the worker thread must not touch the ScriptableObject (Unity
            // objects are main-thread only).
            float lo = config.boundsLowerPercentile, hi = config.boundsUpperPercentile;
            int max = config.boundsMaxSamples;
            bool robust = config.useRobustBounds;
            bool auto = config.orientationMode == SplatConfig.OrientationMode.Auto;
            var hint = config.autoUpHint;
            bool level = config.autoLevelAndAlignWalls;
            int orientMax = config.orientationMaxSamples;
            bool start = config.computeStartPose;
            float startClear = config.startMinClearanceFraction, startOpacity = config.startMinOpacity;
            int startMax = config.startMaxSamples;
            m_BoundsGeneration = m_LoadGeneration;
            m_BoundsTask = Task.Run(() =>
            {
                var r = new AnalysisResult();
                // Orientation first, so the robust box can be measured along the upright room axes.
                r.orientSummary = "Manual mode";
                r.orientOk = auto && SplatOrientation.TryEstimate(local, hint, orientMax, out r.orient, out r.orientSummary);
                r.summary = "disabled";
                r.ok = robust && (r.orientOk && level
                    ? PlyPositionStats.TryComputePercentileBox(local, lo, hi, max, RightOf(r.orient), r.orient.up, r.orient.forward, out r.box, out r.summary)
                    : PlyPositionStats.TryComputePercentileBox(local, lo, hi, max, out r.box, out r.summary));
                // The start pose is in file coordinates, so it does not depend on the orientation.
                r.startSummary = "disabled";
                r.startOk = start && SplatStartPose.TryEstimate(local, startOpacity, startMax, lo, hi, startClear, out r.start, out r.startSummary);
                return r;
            });
            AppLog.Info("Splat", auto ? "Splats loaded; computing robust scene bounds and orientation..." : "Splats loaded; computing robust scene bounds (ignoring floaters)...");
            return true;
        }

        private void FinishBoundsAnalysis()
        {
            var task = m_BoundsTask;
            m_BoundsTask = null;
            if (m_BoundsGeneration != m_LoadGeneration || !HasSplat) return; // stale result for an older file

            var r = task.Result; // completed: Result does not block; workers catch their own exceptions
            var (ok, box, summary, orientOk, orient, orientSummary) = (r.ok, r.box, r.summary, r.orientOk, r.orient, r.orientSummary);
            if (r.startOk)
            {
                m_StartPose = r.start;
                AppLog.Info("Splat", "Start pose: " + r.startSummary + ".");
            }
            else if (config.computeStartPose) AppLog.Warn("Splat", $"Start pose unavailable ({r.startSummary}); the camera frames the whole scene instead.");
            if (ok && box.size.sqrMagnitude > 0f)
            {
                m_RobustLocalBounds = box;
                if (orientOk && config.autoLevelAndAlignWalls) { m_BoxAxisX = RightOf(orient); m_BoxAxisY = orient.up; m_BoxAxisZ = orient.forward; }
                AppLog.Info("Splat", "Robust bounds: " + summary);
            }
            else if (config.useRobustBounds) AppLog.Warn("Splat", $"Robust bounds unavailable ({summary}); using the raw bounds, which include floaters.");

            if (config.orientationMode == SplatConfig.OrientationMode.Auto)
            {
                if (orientOk)
                {
                    string action;
                    if (config.autoLevelAndAlignWalls)
                    {
                        // LookRotation(forward, up) maps world +Z to forward and +Y to up; its inverse
                        // therefore maps the room's up to world +Y and the wall direction to +Z.
                        // Built here on the main thread (Quaternion.LookRotation is a native Unity call).
                        m_AutoRotation = Quaternion.Inverse(Quaternion.LookRotation(orient.forward, orient.up));
                        action = $"levelled ({orient.tiltDegrees:0.#} deg) and walls aligned";
                    }
                    else
                    {
                        // Only the up/down decision: a fixed 90/180-degree turn that brings the
                        // detected side of the hint axis to world +Y. Tilt and yaw stay untouched.
                        bool plus = orient.up[(int)HintIndex(config.autoUpHint)] >= 0f;
                        m_AutoRotation = HintToUp(config.autoUpHint, plus);
                        action = plus ? $"+{config.autoUpHint} is up: no flip" : $"-{config.autoUpHint} is up: flipped 180 degrees";
                    }
                    ApplyAxisCorrection();
                    var msg = $"Auto orientation: {action}. Estimate: {orientSummary}. Set SplatConfig.orientationMode = Manual to override.";
                    if (orient.signFromHint) AppLog.Warn("Splat", msg);
                    else AppLog.Info("Splat", msg);
                }
                else AppLog.Warn("Splat", $"Auto orientation unavailable ({orientSummary}); using the manual axis settings (flipYDown, extraRotationEuler).");
            }
            AnnounceLoaded();
        }

        private void AnnounceLoaded()
        {
            var b = WorldBounds;
            var raw = RawWorldBounds;
            var status = $"loaded {m_Backend.Count:N0} splats, scene bounds centre {b.center}, size {b.size}" +
                         (m_RobustLocalBounds.HasValue ? $" (raw bounds incl. floaters: size {raw.size})" : "");
            AppLog.Info("Splat", status);
            EventBus.Publish(new SplatSceneChanged { status = status });
            TryStartPickCloud();
            m_Walls.OnLoaded();
            m_Cleaning.OnLoaded();
            m_Highlights.OnLoaded();
        }

        /// <summary>Transform of the rendered splat: its local space is the .ply's own frame (null before the first load).</summary>
        internal Transform BackendTransform => m_Backend?.Transform;

        /// <summary>
        /// Reloads only the renderer from <paramref name="renderPath"/> (e.g. a filtered copy of the
        /// source). Orientation, bounds, start pose and SourceKey stay as they are, so listeners
        /// keyed on SourceKey (camera, scale, check lengths) do not reset.
        /// </summary>
        /// <param name="renderPath">File for the renderer.</param>
        /// <param name="done">Called on the main thread with true when the renderer shows splats again.</param>
        internal void SwapRenderPath(string renderPath, Action<bool> done)
        {
            if (m_Backend == null || m_PendingLoad || m_BoundsTask != null) { done?.Invoke(false); return; }
            m_RenderPath = renderPath;
            m_PickCloud = null; // rebuilt after the swap (its opacity cut follows the threshold)
            m_PickTask = null;
            m_PendingSwap = true;
            m_SwapDone = done;
            m_Backend.Load(renderPath);
            EventBus.Publish(new SplatSceneChanged { status = "reloading the renderer (cleaning)" });
        }

        private void FinishSwap()
        {
            m_PendingSwap = false;
            var done = m_SwapDone;
            m_SwapDone = null; // cleared first: the callback may start another swap
            bool ok = string.IsNullOrEmpty(m_Backend.Error) && m_Backend.Count > 0;
            done?.Invoke(ok);
            if (!HasSplat) return; // the callback started another swap, or the renderer failed
            var status = $"showing {m_Backend.Count:N0} splats (opacity threshold {m_Cleaning.MinOpacity:0.000})";
            AppLog.Info("Splat", status);
            EventBus.Publish(new SplatSceneChanged { status = status });
            TryStartPickCloud();
        }

        // Reads the splat centres for picking on a worker thread (local .ply only).
        private void TryStartPickCloud()
        {
            // The file the renderer shows (a filtered copy, or the source): what was cut by the
            // opacity threshold or the barriers cannot be picked.
            var local = ResolveLocalPath(m_RenderPath) ?? ResolvedLocalPath;
            if (config == null || !config.enableSplatPicking || local == null ||
                !local.EndsWith(".ply", StringComparison.OrdinalIgnoreCase)) return;
            float minOpacity = config.pickMinOpacity; // copied: no ScriptableObject access off the main thread
            int max = config.pickMaxPoints;
            m_PickGeneration = m_LoadGeneration;
            m_PickTask = Task.Run(() =>
            {
                var cloud = SplatPickCloud.Build(local, minOpacity, max, out var summary);
                return (cloud, summary);
            });
        }

        private void FinishPickCloud()
        {
            var task = m_PickTask;
            m_PickTask = null;
            if (m_PickGeneration != m_LoadGeneration || !HasSplat) return; // stale: another file was loaded since
            var (cloud, summary) = task.Result; // completed; Build catches its own exceptions
            m_PickCloud = cloud;
            if (cloud != null) AppLog.Info("Splat", "Picking on the splat ready: " + summary + ".");
            else AppLog.Warn("Splat", "Picking on the splat unavailable: " + summary);
        }

        /// <summary>Re-applies the axis correction and renderer settings from the config (e.g. after editing it).</summary>
        public void ApplyConfig()
        {
            ApplyAxisCorrection();
            m_Backend?.ApplyRenderSettings(config);
        }

        // Replace this method to use a different renderer; nothing else needs to change.
        private ISplatBackend CreateBackend()
        {
            var go = new GameObject("GaussianSplat");
            go.transform.SetParent(m_Reconstruction, false);
            return new GaussianSplatBackend(go);
        }

        private void ApplyAxisCorrection()
        {
            if (m_Reconstruction == null) return;
            // Quaternion products apply right-to-left: the basis rotation happens first (in the
            // reconstruction's own frame), then the extra user rotation. The basis is the Auto
            // estimate when there is one (upright, levelled, walls along the axes); otherwise the
            // manual flip: a 180-degree turn around X maps (x, y, z) to (x, -y, -z), which turns
            // COLMAP's Y-down into Unity's Y-up.
            var basis = config.orientationMode == SplatConfig.OrientationMode.Auto && m_AutoRotation.HasValue
                ? m_AutoRotation.Value
                : (config.flipYDown ? Quaternion.Euler(180f, 0f, 0f) : Quaternion.identity);
            m_Reconstruction.localRotation = Quaternion.Euler(config.extraRotationEuler) * basis;
            m_Reconstruction.localPosition = config.positionOffset;
            // Mirroring is a scale of -1, never a rotation (rotations keep handedness). It turns the
            // right-handed .ply into left-handed Unity; the renderer handles it (verified on real data).
            m_Reconstruction.localScale = new Vector3(config.mirrorX ? -1f : 1f, 1f, 1f);
        }

        private void ShowPlaceholder(string reason)
        {
            if (!config.usePlaceholderWhenNoSplat) return;
            if (m_Placeholder == null)
            {
                m_Placeholder = PlaceholderOperatingRoom.Build(transform, config.placeholderUnitsPerMeter, out var objects);
                m_PlaceholderBounds = ComputeRendererBounds(m_Placeholder);
                if (config.registerPlaceholderObjects && Services.TryGet<IObjectRegistry>(out var registry))
                {
                    foreach (var o in objects) registry.Upsert(o);
                }
            }
            var status = $"placeholder scene ({reason}); {config.placeholderUnitsPerMeter} scene units per meter";
            AppLog.Info("Splat", status);
            EventBus.Publish(new SplatSceneChanged { status = status });
        }

        private void HidePlaceholder()
        {
            if (m_Placeholder == null) return;
            Destroy(m_Placeholder);
            m_Placeholder = null;
            // Placeholder objects would be wrong for the real room: drop them from the registry.
            if (Services.TryGet<IObjectRegistry>(out var registry))
            {
                foreach (var o in registry.All.ToArraySafe())
                    if (o.source == "placeholder") registry.Remove(o.id);
            }
        }

        private void UnloadSplat()
        {
            m_PendingLoad = false;
            m_Backend?.Load(string.Empty);
        }

        private static Bounds ComputeRendererBounds(GameObject root)
        {
            var renderers = root.GetComponentsInChildren<Renderer>();
            if (renderers.Length == 0) return new Bounds(root.transform.position, Vector3.one);
            var b = renderers[0].bounds;
            foreach (var r in renderers) b.Encapsulate(r.bounds);
            return b;
        }

        // Converts local-space bounds to a world-space axis-aligned box by transforming all 8
        // corners (exact for any rotation, including the 180-degree axis flip).
        private static Bounds TransformBounds(Transform t, Bounds local)
        {
            if (t == null) return local;
            var b = new Bounds(t.TransformPoint(local.center), Vector3.zero);
            var e = local.extents;
            for (int i = 0; i < 8; i++)
            {
                var corner = local.center + new Vector3(
                    (i & 1) == 0 ? -e.x : e.x,
                    (i & 2) == 0 ? -e.y : e.y,
                    (i & 4) == 0 ? -e.z : e.z);
                b.Encapsulate(t.TransformPoint(corner));
            }
            return b;
        }

        // Path + size + modification time: replacing the file (same name, new content) changes the key.
        private static string BuildSourceKey(string path)
        {
            var local = ResolveLocalPath(path);
            if (local == null) return path;
            try
            {
                var fi = new FileInfo(local);
                return $"{fi.FullName}|{fi.Length}|{fi.LastWriteTimeUtc.Ticks}";
            }
            catch (Exception)
            {
                return local;
            }
        }

        private static int HintIndex(UpAxisHint h) => h == UpAxisHint.X ? 0 : h == UpAxisHint.Y ? 1 : 2;

        // Fixed rotation that brings +axis (plus) or -axis to world +Y. Unity is left-handed:
        // Euler(90,0,0) turns +Y into +Z, so Euler(-90,0,0) turns +Z into +Y and Euler(90,0,0)
        // turns -Z into +Y; Euler(0,0,90) turns +X into +Y. Euler(180,0,0) maps (x,y,z) to (x,-y,-z).
        private static Quaternion HintToUp(UpAxisHint h, bool plus) => h switch
        {
            UpAxisHint.Y => plus ? Quaternion.identity : Quaternion.Euler(180f, 0f, 0f),
            UpAxisHint.Z => plus ? Quaternion.Euler(-90f, 0f, 0f) : Quaternion.Euler(90f, 0f, 0f),
            _ => plus ? Quaternion.Euler(0f, 0f, 90f) : Quaternion.Euler(0f, 0f, -90f),
        };

        // Third axis of the upright frame. Same convention as Quaternion.LookRotation(forward, up):
        // right = Cross(up, forward) (Unity is left-handed: Cross(Vector3.up, Vector3.forward) = right).
        private static Vector3 RightOf(OrientationEstimate o) => Vector3.Cross(o.up, o.forward).normalized;

        // World AABB of a box given along m_BoxAxis*: corner (cx, cy, cz) in the box frame is
        // cx * axisX + cy * axisY + cz * axisZ in file coordinates, then TransformPoint to world.
        private Bounds TransformBoxAlongAxes(Transform t, Bounds box)
        {
            Vector3 ToFile(Vector3 c) => c.x * m_BoxAxisX + c.y * m_BoxAxisY + c.z * m_BoxAxisZ;
            var b = new Bounds(t.TransformPoint(ToFile(box.center)), Vector3.zero);
            var e = box.extents;
            for (int i = 0; i < 8; i++)
            {
                var corner = box.center + new Vector3((i & 1) == 0 ? -e.x : e.x, (i & 2) == 0 ? -e.y : e.y, (i & 4) == 0 ? -e.z : e.z);
                b.Encapsulate(t.TransformPoint(ToFile(corner)));
            }
            return b;
        }

        private static bool IsUrl(string path) =>
            path.StartsWith("http://", StringComparison.OrdinalIgnoreCase) ||
            path.StartsWith("https://", StringComparison.OrdinalIgnoreCase);

        /// <summary>
        /// Resolves a configured path to an existing local file, using the same search order as
        /// the splat package: absolute path, then relative to StreamingAssets, then relative to
        /// the working directory (the project folder in the Editor).
        /// </summary>
        /// <param name="path">Configured path.</param>
        /// <returns>Absolute path of an existing file, or null.</returns>
        public static string ResolveLocalPath(string path)
        {
            if (string.IsNullOrWhiteSpace(path) || IsUrl(path)) return null;
            try
            {
                if (Path.IsPathRooted(path)) return File.Exists(path) ? Path.GetFullPath(path) : null;
                var inStreaming = Path.Combine(Application.streamingAssetsPath, path);
                if (File.Exists(inStreaming)) return Path.GetFullPath(inStreaming);
                if (File.Exists(path)) return Path.GetFullPath(path);
            }
            catch (Exception)
            {
                // Invalid characters in the path: treat as "not found".
            }
            return null;
        }
    }

    /// <summary>Small collection helpers used inside the Splat module.</summary>
    internal static class SplatCollectionExtensions
    {
        /// <summary>Copies a read-only list so it can be iterated while the source is modified.</summary>
        /// <typeparam name="T">Element type.</typeparam>
        /// <param name="list">Source list.</param>
        /// <returns>A new array with the same elements.</returns>
        public static T[] ToArraySafe<T>(this System.Collections.Generic.IReadOnlyList<T> list)
        {
            var arr = new T[list.Count];
            for (int i = 0; i < arr.Length; i++) arr[i] = list[i];
            return arr;
        }
    }
}
