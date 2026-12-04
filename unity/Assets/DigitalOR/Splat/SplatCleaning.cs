// -----------------------------------------------------------------------------------------------
// SplatCleaning.cs  (module: Splat)
//
// What:  Implements ISplatCleaning and applies every runtime cut of the reconstruction: the
//        opacity threshold per file (tuned live) and the room barriers (SplatWalls). The renderer
//        shows ONE filtered copy of the source .ply that has both cuts; the source is never changed.
//        The same copy also carries the painted highlights of segmented objects (SplatHighlights).
// Why:   A fixed threshold does not fit every file: 0.05 removed the haze on camera_v3 but left
//        holes in the walls. The right value depends on the .ply, so it is chosen while looking
//        at the scene and remembered per file. Barriers remove what lies on or outside the walls.
// How it connects:
//   * Owned by SplatSceneHost (same module), registered as ISplatCleaning in Services.
//   * Host.Load calls SplatWalls.BeginSource and then BeginSource here: if this file's saved
//     threshold + barriers have a filtered copy in the cache, the renderer loads it directly
//     (one load). Otherwise the source loads, and OnLoaded applies the saved cuts afterwards.
//   * Apply: worker thread writes the copy (PlyFilter), then SplatSceneHost.SwapRenderPath
//     reloads only the renderer. Orientation, robust bounds, start pose and SourceKey all come
//     from the source file, so the scene does not move and scale/viewpoints stay valid.
//   * Requests while an apply runs are queued: when it finishes, the latest settings are applied.
//   * UI (StatusHud, F2 panel) and the set_min_opacity command use the Core contract only.
// Files: filtered copies in Application.temporaryCachePath/CleanedSplats/<key hash>_<cut hash>.ply
//        (one per file; older ones are deleted after a successful swap). Saved thresholds in
//        Application.persistentDataPath/digital_or_cleaning.json, per SourceKey (barriers are
//        saved by SplatWalls).
// Extend: more filters (scale, box) -> PlyFilter + Signature().
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;
using DigitalOR.Core;
using UnityEngine;

namespace DigitalOR.Splat
{
    /// <summary>Opacity threshold + room barriers per reconstruction, applied by rendering a filtered copy.</summary>
    internal sealed class SplatCleaning : ISplatCleaning
    {
        private const string Unfiltered = "op0.000";

        private readonly SplatSceneHost m_Host;
        private readonly SplatConfig m_Config;
        private readonly SplatWalls m_Walls;
        private readonly SplatHighlights m_Highlights;
        private readonly string m_CacheDir;
        private readonly string m_SaveFile;

        private int m_Generation;          // increases with every BeginSource; stale tasks are ignored
        private string m_Key;              // SourceKey of the source file, or null
        private string m_Local;            // absolute path of the source .ply, or null
        private string m_ConfiguredPath;   // path as configured (what the renderer loads for "unfiltered")
        private float m_Desired;           // threshold to show (saved, or set by TryApply)
        private float m_Applied;           // threshold rendered now
        private string m_AppliedSig = Unfiltered; // cuts rendered now (see Signature)
        private bool m_Pending;            // settings changed while an apply was running
        private float[] m_Sorted;          // opacities of the source, ascending (for CountKept)

        private Task<(float[] sorted, string error)> m_StatsTask;
        private int m_StatsGeneration;
        private Task<(bool ok, long kept, long total, string error)> m_WriteTask;
        private int m_WriteGeneration;
        private (string path, string sig, float threshold) m_Write;
        private bool m_Swapping;

        public SplatCleaning(SplatSceneHost host, SplatConfig config, SplatWalls walls, SplatHighlights highlights)
        {
            m_Host = host;
            m_Config = config;
            m_Walls = walls;
            m_Highlights = highlights;
            // Unity paths are main-thread only: read them once here.
            m_CacheDir = Path.Combine(Application.temporaryCachePath, "CleanedSplats");
            m_SaveFile = Path.Combine(Application.persistentDataPath, "digital_or_cleaning.json");
        }

        // ------------------------------------------------------------------ ISplatCleaning ------

        /// <inheritdoc />
        public bool Available => m_Sorted != null && m_Host.HasSplat;

        /// <inheritdoc />
        public int TotalCount => m_Sorted?.Length ?? 0;

        /// <inheritdoc />
        public float MinOpacity => m_Applied;

        /// <inheritdoc />
        public bool IsApplying => m_WriteTask != null || m_Swapping;

        /// <inheritdoc />
        public int CountKept(float minOpacity)
        {
            if (m_Sorted == null) return 0;
            if (minOpacity <= 0f) return m_Sorted.Length;
            // Lower bound: first index with value >= minOpacity; everything from there is kept.
            int lo = 0, hi = m_Sorted.Length;
            while (lo < hi)
            {
                int mid = (lo + hi) >> 1;
                if (m_Sorted[mid] < minOpacity) lo = mid + 1; else hi = mid;
            }
            return m_Sorted.Length - lo;
        }

        /// <inheritdoc />
        public bool TryApply(float minOpacity, out string message)
        {
            if (!m_Config.enableRuntimeCleaning) { message = "runtime cleaning is disabled (SplatConfig.enableRuntimeCleaning)"; return false; }
            if (m_Local == null || (!m_Host.HasSplat && !m_Swapping)) { message = "needs a local .ply that has finished loading"; return false; }
            float t = Quantize(minOpacity);
            if (Mathf.Approximately(t, m_Desired) && Signature(t) == m_AppliedSig) { message = $"opacity threshold {t:0.000} is already applied"; return true; }
            m_Desired = t;
            if (m_Config.persistCleaningPerSource) WriteSaved(m_Key, t);
            RequestApply();
            message = IsApplying && m_Pending
                ? $"opacity threshold {t:0.000} queued (applied when the current reload finishes)"
                : $"applying opacity threshold {t:0.000} (reloading the renderer)";
            return true;
        }

        // ------------------------------------------------------------------ host hooks ----------

        /// <summary>
        /// Called by the host when a new source starts loading, after SplatWalls.BeginSource.
        /// Returns the path the renderer should load: a cached filtered copy for this file's saved
        /// cuts, or the configured path.
        /// </summary>
        public string BeginSource(string configuredPath, string key, string localPath)
        {
            m_Generation++;
            m_ConfiguredPath = configuredPath;
            m_Sorted = null;
            m_StatsTask = null;
            m_WriteTask = null;
            m_Swapping = false;
            m_Pending = false;
            m_Applied = 0f;
            m_Desired = 0f;
            m_AppliedSig = Unfiltered;
            bool isPly = localPath != null && localPath.EndsWith(".ply", StringComparison.OrdinalIgnoreCase);
            m_Key = isPly ? key : null;
            m_Local = isPly ? localPath : null;
            if (m_Local == null || !m_Config.enableRuntimeCleaning) return configuredPath;

            m_Desired = m_Config.persistCleaningPerSource ? ReadSaved(m_Key) : 0f;
            var sig = Signature(m_Desired);
            if (sig != Unfiltered)
            {
                var cached = CachePath(sig);
                if (File.Exists(cached))
                {
                    m_Applied = m_Desired;
                    m_AppliedSig = sig;
                    AppLog.Info("Cleaning", $"Using the saved cuts for this file (opacity {m_Desired:0.000}, {m_Walls.Count} barrier(s); cached filtered copy).");
                    return cached;
                }
            }
            return configuredPath;
        }

        /// <summary>Called by the host once the source is shown: reads the opacities and restores saved cuts.</summary>
        public void OnLoaded()
        {
            if (m_Local == null || !m_Config.enableRuntimeCleaning) return;
            var src = m_Local;
            m_StatsGeneration = m_Generation;
            m_StatsTask = Task.Run(() =>
            {
                if (!PlyPositionStats.ReadProperties(src, new[] { "opacity" }, int.MaxValue, out var cols, out _, out var err))
                    return ((float[])null, err);
                var v = cols[0];
                for (int i = 0; i < v.Length; i++) v[i] = 1f / (1f + MathF.Exp(-v[i])); // logit -> 0..1
                Array.Sort(v);
                return (v, (string)null);
            });

            if (Signature(m_Desired) != m_AppliedSig)
            {
                AppLog.Info("Cleaning", $"Restoring the saved cuts for this file (opacity {m_Desired:0.000}, {m_Walls.Count} barrier(s)).");
                RequestApply();
            }
        }

        /// <summary>Called by the host when the cached copy failed to load and the source is loaded instead.</summary>
        public void ForgetCachedCopy()
        {
            // m_Desired stays: OnLoaded re-applies it and rewrites the copy.
            if (m_Key != null)
                try { File.Delete(CachePath(m_AppliedSig)); } catch (Exception) { /* best effort */ }
            m_Applied = 0f;
            m_AppliedSig = Unfiltered;
        }

        /// <summary>Applies the current threshold + barriers (now, or after the running apply).</summary>
        public void RequestApply()
        {
            if (m_Local == null || !m_Config.enableRuntimeCleaning) return;
            if (IsApplying) { m_Pending = true; return; }
            m_Pending = false;
            float t = m_Desired;
            var sig = Signature(t);
            if (sig == m_AppliedSig) return;

            if (sig == Unfiltered) { Swap(m_ConfiguredPath, Unfiltered, 0f); return; } // nothing to cut: the source itself

            var path = CachePath(sig);
            if (File.Exists(path)) { Swap(path, sig, t); return; }

            var src = m_Local;
            var planes = m_Walls.Planes(out float margin);
            var recolor = m_Highlights.Recolor();
            m_WriteGeneration = m_Generation;
            m_Write = (path, sig, t);
            m_WriteTask = Task.Run(() =>
            {
                bool ok = PlyFilter.TryWriteFiltered(src, path, t, planes, margin, recolor, out var kept, out var total, out var err);
                return (ok, kept, total, err);
            });
            AppLog.Info("Cleaning", $"Writing a filtered copy (opacity {t:0.000}, {planes.Count} barrier(s){(recolor != null ? ", highlights" : "")})...");
        }

        /// <summary>Called every frame by the host (main thread): finishes worker tasks.</summary>
        public void Update()
        {
            if (m_StatsTask != null && m_StatsTask.IsCompleted)
            {
                var (sorted, error) = m_StatsTask.Result; // completed; the worker catches its own errors
                m_StatsTask = null;
                if (m_StatsGeneration == m_Generation)
                {
                    m_Sorted = sorted;
                    if (sorted == null) AppLog.Warn("Cleaning", "Could not read the opacities: " + error);
                }
            }

            if (m_WriteTask != null && m_WriteTask.IsCompleted)
            {
                var (ok, kept, total, error) = m_WriteTask.Result;
                m_WriteTask = null;
                if (m_WriteGeneration != m_Generation) return; // another file was loaded meanwhile
                if (!ok)
                {
                    AppLog.Error("Cleaning", "Cuts not applied: " + error);
                    if (m_Pending) RequestApply();
                    return;
                }
                AppLog.Info("Cleaning", $"Filtered copy written: {kept:N0} of {total:N0} Gaussians kept ({100.0 * kept / Math.Max(1, total):0.0} %).");
                Swap(m_Write.path, m_Write.sig, m_Write.threshold);
            }
        }

        // ------------------------------------------------------------------ helpers -------------

        private void Swap(string renderPath, string sig, float threshold)
        {
            int gen = m_Generation;
            m_Swapping = true;
            m_Host.SwapRenderPath(renderPath, ok =>
            {
                if (gen != m_Generation) return;
                m_Swapping = false;
                if (ok)
                {
                    m_Applied = threshold;
                    m_AppliedSig = sig;
                    if (sig != Unfiltered) DeleteOtherCopies(renderPath);
                    AppLog.Info("Cleaning", sig == Unfiltered ? "Showing the unfiltered file." : $"Cuts applied (opacity {threshold:0.000}, {m_Walls.Count} barrier(s)).");
                    if (m_Pending) RequestApply();
                }
                else
                {
                    // The renderer failed on the copy: go back to the source so the scene is not empty.
                    AppLog.Error("Cleaning", $"The renderer could not load '{renderPath}'; going back to the unfiltered file.");
                    m_Applied = 0f;
                    m_AppliedSig = Unfiltered;
                    if (sig != Unfiltered) Swap(m_ConfiguredPath, Unfiltered, 0f);
                }
            });
        }

        // What the renderer must show: threshold + barriers + painted highlights. Unfiltered = nothing to do.
        private string Signature(float t)
        {
            var walls = m_Walls.Signature();
            var paint = m_Highlights.Signature();
            var sig = "op" + t.ToString("0.000", System.Globalization.CultureInfo.InvariantCulture);
            if (walls.Length > 0) sig += "|w" + walls;
            if (paint.Length > 0) sig += "|h" + paint;
            return sig;
        }

        // Thresholds are kept to 3 decimals so equal values give equal cache names.
        private static float Quantize(float t) => Mathf.Round(Mathf.Clamp01(t) * 1000f) / 1000f;

        private string CachePath(string sig) => Path.Combine(m_CacheDir, $"{Hash(m_Key)}_{Hash(sig)}.ply");

        private void DeleteOtherCopies(string keep)
        {
            try
            {
                if (!Directory.Exists(m_CacheDir)) return;
                foreach (var f in Directory.GetFiles(m_CacheDir, Hash(m_Key) + "_*.ply"))
                    if (!string.Equals(Path.GetFullPath(f), Path.GetFullPath(keep), StringComparison.OrdinalIgnoreCase)) File.Delete(f);
            }
            catch (Exception e)
            {
                AppLog.Warn("Cleaning", "Could not delete old filtered copies: " + e.Message);
            }
        }

        // FNV-1a 64-bit: a short, stable file-name-safe id (string.GetHashCode is randomized per
        // process in .NET, so it cannot be used for file names).
        private static string Hash(string s)
        {
            ulong h = 14695981039346656037UL;
            foreach (char c in s ?? string.Empty) { h ^= c; h *= 1099511628211UL; }
            return h.ToString("x16");
        }

        [Serializable] private sealed class SavedEntry { public string source; public float minOpacity; }
        [Serializable] private sealed class SavedFile { public int version = 1; public List<SavedEntry> sets = new(); }

        private float ReadSaved(string key)
        {
            var e = Read().sets.Find(x => x != null && x.source == key);
            return e != null ? Quantize(e.minOpacity) : 0f;
        }

        private void WriteSaved(string key, float t)
        {
            try
            {
                var data = Read();
                data.sets.RemoveAll(x => x == null || x.source == key);
                if (t > 0f) data.sets.Add(new SavedEntry { source = key, minOpacity = t });
                File.WriteAllText(m_SaveFile, JsonUtility.ToJson(data, true));
            }
            catch (Exception e)
            {
                AppLog.Warn("Cleaning", "Could not save the opacity threshold: " + e.Message);
            }
        }

        private SavedFile Read()
        {
            try
            {
                if (File.Exists(m_SaveFile))
                {
                    var d = JsonUtility.FromJson<SavedFile>(File.ReadAllText(m_SaveFile));
                    if (d != null) { d.sets ??= new List<SavedEntry>(); return d; }
                }
            }
            catch (Exception e)
            {
                AppLog.Warn("Cleaning", "Could not read saved opacity thresholds: " + e.Message);
            }
            return new SavedFile();
        }
    }
}
