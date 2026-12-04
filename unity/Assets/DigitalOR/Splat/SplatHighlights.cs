// -----------------------------------------------------------------------------------------------
// SplatHighlights.cs  (module: Splat)
//
// What:  Implements ISceneHighlights: reads a highlight set written by the Python segmentation
//        (digital-or/src/segmentation/export_highlights.py: highlights.json + one byte per
//        Gaussian per object), paints the enabled objects in their colour, and registers every
//        object (with its box) in the object registry.
// Why:   SAM 3 finds objects ("robotic arm", "white box") in the training frames and the
//        labelling step marks their Gaussians. Showing them in the viewer, switchable, makes the
//        result visible; registering them makes the existing commands work on them
//        (highlight_object robot_arm, clearance and measurement by name).
// How it connects:
//   * Owned by SplatSceneHost, registered as ISceneHighlights. Host.Load -> BeginSource (reads
//     and checks the set on a worker), AnnounceLoaded -> OnLoaded (registers the objects once
//     the splat's transform is final), Update -> finishes the worker.
//   * Painting happens in the filtered copy SplatCleaning renders (same copy as the opacity
//     threshold): Changed -> SplatCleaning.RequestApply, which asks Signature() (cache name) and
//     Recolor() (row colours for PlyFilter). The source .ply is never changed.
//   * UI: StatusHud F2 panel; command: set_highlight. Both use the Core contract only.
// Safety: the set names the SHA-256 and Gaussian count of the .ply it was made for. Any other
//        file (or a changed one) gets no highlight: labels are row indices, so on another file
//        they would paint arbitrary Gaussians.
// Extend: per-object colour editing, saving which objects are on per SourceKey.
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Threading.Tasks;
using DigitalOR.Core;
using UnityEngine;

namespace DigitalOR.Splat
{
    /// <summary>Segmented objects painted in the rendered copy and registered as scene objects.</summary>
    internal sealed class SplatHighlights : ISceneHighlights
    {
        /// <summary>Raised when the set of painted objects changes (wired to SplatCleaning.RequestApply).</summary>
        public event Action Changed;

        private const float ShC0 = 0.28209479177387814f; // degree-0 spherical harmonic: rgb = 0.5 + C0 * f_dc

        private readonly SplatSceneHost m_Host;
        private readonly SplatConfig m_Config;
        private int m_Generation;
        private Task<LoadedSet> m_Task;
        private int m_TaskGeneration;
        private LoadedSet m_Set;
        private bool[] m_On;
        private bool m_SourceShown;
        private string m_Status;
        private readonly List<string> m_RegisteredIds = new();
        // Gaussian centres/radii per object in .ply coordinates (worker), and their world copies (main thread).
        private string m_LocalPath;
        private Task<PointSet> m_PointsTask;
        private PointSet m_Points;
        private Vector3[][] m_WorldCentres;
        private float[][] m_WorldRadii;
        private const float PointMinOpacity = 0.1f;

        public SplatHighlights(SplatSceneHost host, SplatConfig config)
        {
            m_Host = host;
            m_Config = config;
        }

        // ------------------------------------------------------------------ ISceneHighlights ----

        /// <inheritdoc />
        public bool Available => m_Set != null;

        /// <inheritdoc />
        public string Status => m_Status;

        /// <inheritdoc />
        public IReadOnlyList<HighlightInfo> Objects
        {
            get
            {
                var list = new List<HighlightInfo>();
                if (m_Set == null) return list;
                for (int i = 0; i < m_Set.Objects.Length; i++)
                {
                    var o = m_Set.Objects[i];
                    list.Add(new HighlightInfo(o.id, o.display_name, o.prompt, ColorOf(o), o.count, m_On[i]));
                }
                return list;
            }
        }

        /// <inheritdoc />
        public bool SetEnabled(string idOrName, bool enabled, out string message)
        {
            if (m_Set == null) { message = m_Status ?? "no highlight set loaded (SplatConfig.highlightManifestPath)"; return false; }
            bool all = string.Equals(idOrName?.Trim(), "all", StringComparison.OrdinalIgnoreCase);
            int changed = 0, matched = 0;
            for (int i = 0; i < m_Set.Objects.Length; i++)
            {
                var o = m_Set.Objects[i];
                if (!all && !Matches(o, idOrName)) continue;
                matched++;
                if (m_On[i] != enabled) { m_On[i] = enabled; changed++; }
            }
            if (matched == 0) { message = $"unknown object '{idOrName}' (known: {string.Join(", ", Array.ConvertAll(m_Set.Objects, o => o.id))})"; return false; }
            message = changed == 0
                ? $"highlight already {(enabled ? "on" : "off")}"
                : $"highlight {(enabled ? "on" : "off")}: {(all ? "all objects" : idOrName)} (reloading the renderer)";
            if (changed > 0)
            {
                AppLog.Info("Highlights", message);
                Changed?.Invoke();
            }
            return true;
        }

        /// <inheritdoc />
        public bool SetEnabled(IReadOnlyList<string> idsOrNames, bool enabled, out string message)
        {
            if (m_Set == null) { message = m_Status ?? "no highlight set loaded (SplatConfig.highlightManifestPath)"; return false; }
            var unknown = new List<string>();
            int changed = 0, matched = 0;
            foreach (var name in idsOrNames)
            {
                bool found = false;
                for (int i = 0; i < m_Set.Objects.Length; i++)
                {
                    if (!Matches(m_Set.Objects[i], name)) continue;
                    found = true;
                    if (m_On[i] != enabled) { m_On[i] = enabled; changed++; }
                }
                if (found) matched++; else unknown.Add(name);
            }
            var missing = unknown.Count > 0 ? $"; unknown: {string.Join(", ", unknown)} (known: {string.Join(", ", Array.ConvertAll(m_Set.Objects, o => o.id))})" : "";
            if (matched == 0) { message = "no matching highlight object" + missing; return false; }
            message = (changed == 0
                ? $"highlight already {(enabled ? "on" : "off")}"
                : $"highlight {(enabled ? "on" : "off")}: {string.Join(", ", idsOrNames)} (reloading the renderer)") + missing;
            // One Changed event = one SplatCleaning.RequestApply = one reload for the whole group.
            if (changed > 0)
            {
                AppLog.Info("Highlights", message);
                Changed?.Invoke();
            }
            return true;
        }

        /// <inheritdoc />
        public bool TryGetObjectPoints(string idOrName, out Vector3[] centres, out float[] radii, out Color color, out string message)
        {
            centres = null; radii = null; color = Color.red;
            if (m_Set == null) { message = m_Status ?? "no highlight set loaded (SplatConfig.highlightManifestPath)"; return false; }
            int k = Array.FindIndex(m_Set.Objects, o => Matches(o, idOrName));
            if (k < 0) { message = $"unknown object '{idOrName}' (known: {string.Join(", ", Array.ConvertAll(m_Set.Objects, o => o.id))})"; return false; }
            color = ColorOf(m_Set.Objects[k]);
            if (m_Points == null) { message = m_PointsTask != null ? "still reading the object's Gaussians" : "object points not available"; return false; }
            if (m_Points.Error != null) { message = m_Points.Error; return false; }
            var t = m_Host.BackendTransform;
            if (t == null || !m_SourceShown) { message = "the splat is not shown yet"; return false; }
            m_WorldCentres ??= new Vector3[m_Set.Objects.Length][];
            m_WorldRadii ??= new float[m_Set.Objects.Length][];
            if (m_WorldCentres[k] == null)
            {
                // Built on first use: the transform (axis correction, mirror) is final once the splat is shown.
                var local = m_Points.Centres[k];
                var lr = m_Points.Radii[k];
                var s = t.lossyScale;
                float scale = Mathf.Max(Mathf.Abs(s.x), Mathf.Abs(s.y), Mathf.Abs(s.z));
                var wc = new Vector3[local.Length];
                var wr = new float[local.Length];
                for (int i = 0; i < local.Length; i++) { wc[i] = t.TransformPoint(local[i]); wr[i] = lr[i] * scale; }
                m_WorldCentres[k] = wc;
                m_WorldRadii[k] = wr;
            }
            centres = m_WorldCentres[k];
            radii = m_WorldRadii[k];
            message = null;
            return true;
        }

        // ------------------------------------------------------------------ host hooks ----------

        /// <summary>Called by the host when a new source starts loading: forgets the old set, reads the configured one.</summary>
        public void BeginSource(string localPath)
        {
            m_Generation++;
            m_Set = null;
            m_On = null;
            m_Task = null;
            m_SourceShown = false;
            m_Status = null;
            m_LocalPath = localPath;
            m_PointsTask = null;
            m_Points = null;
            m_WorldCentres = null;
            m_WorldRadii = null;
            Unregister();

            var manifest = ResolveManifest(m_Config.highlightManifestPath);
            if (manifest == null) return; // none configured
            if (localPath == null || !localPath.EndsWith(".ply", StringComparison.OrdinalIgnoreCase))
            {
                m_Status = "highlights need a local .ply";
                return;
            }
            m_Status = "reading the highlight set...";
            m_TaskGeneration = m_Generation;
            m_Task = Task.Run(() => LoadedSet.Read(manifest, localPath));
        }

        /// <summary>Called by the host once the splat is shown (its transform is final): registers the objects.</summary>
        public void OnLoaded()
        {
            m_SourceShown = true;
            Register();
        }

        /// <summary>Called every frame by the host (main thread): finishes the worker.</summary>
        public void Update()
        {
            if (m_PointsTask != null && m_PointsTask.IsCompleted)
            {
                var pts = m_PointsTask.Result; // the worker catches its own errors
                m_PointsTask = null;
                if (pts.Generation == m_Generation)
                {
                    m_Points = pts;
                    if (pts.Error != null) AppLog.Warn("Highlights", "Object points not read: " + pts.Error);
                }
            }
            if (m_Task == null || !m_Task.IsCompleted) return;
            var set = m_Task.Result; // the worker catches its own errors
            m_Task = null;
            if (m_TaskGeneration != m_Generation) return; // another file was loaded meanwhile
            if (set.Error != null)
            {
                m_Status = set.Error;
                AppLog.Warn("Highlights", "No highlights: " + set.Error);
                return;
            }
            m_Set = set;
            m_On = new bool[set.Objects.Length];
            m_Status = null;
            AppLog.Info("Highlights", $"Highlight set loaded: {string.Join(", ", Array.ConvertAll(set.Objects, o => $"{o.id} ({o.count:N0})"))}. Switch them on in F2 or with set_highlight.");
            Register();
            // Second worker: the labelled Gaussians' centres and sizes (overlays, measurements).
            int gen = m_Generation, objects = set.Objects.Length;
            string path = m_LocalPath;
            byte[] index = set.Index;
            m_PointsTask = Task.Run(() => PointSet.Read(path, index, objects, gen));
        }

        /// <summary>Text that changes whenever the painting changes (part of the cache name); empty when nothing is painted.</summary>
        internal string Signature()
        {
            if (m_Set == null) return string.Empty;
            var sb = new StringBuilder();
            for (int i = 0; i < m_Set.Objects.Length; i++)
                if (m_On[i]) sb.Append(m_Set.Objects[i].id).Append('#').Append(ColorUtility.ToHtmlStringRGB(ColorOf(m_Set.Objects[i]))).Append(';');
            return sb.Length == 0 ? string.Empty : m_Set.Hash.Substring(0, 12) + ":" + sb;
        }

        /// <summary>Row colours for PlyFilter, or null when nothing is painted.</summary>
        internal PlyFilter.Recolor Recolor()
        {
            if (m_Set == null || Array.TrueForAll(m_On, on => !on)) return null;
            var dc = new float[m_Set.Objects.Length + 1][];
            for (int i = 0; i < m_Set.Objects.Length; i++)
            {
                if (!m_On[i]) continue;
                var c = ColorOf(m_Set.Objects[i]);
                dc[i + 1] = new[] { (c.r - 0.5f) / ShC0, (c.g - 0.5f) / ShC0, (c.b - 0.5f) / ShC0 };
            }
            return new PlyFilter.Recolor(m_Set.Index, dc);
        }

        // ------------------------------------------------------------------ registry -------------

        // Adds every object as a scene object with its 2-98 % box. The box is in .ply coordinates;
        // the splat's transform (axis correction, mirror) maps it into world space.
        private void Register()
        {
            if (m_Set == null || !m_SourceShown || m_RegisteredIds.Count > 0 || !m_Config.registerHighlightObjects) return;
            var t = m_Host.BackendTransform;
            if (t == null || !Services.TryGet<IObjectRegistry>(out var registry)) return;
            foreach (var o in m_Set.Objects)
            {
                if (o.box_min == null || o.box_max == null || o.box_min.Length != 3 || o.box_max.Length != 3) continue;
                var min = new Vector3(o.box_min[0], o.box_min[1], o.box_min[2]);
                var max = new Vector3(o.box_max[0], o.box_max[1], o.box_max[2]);
                var size = max - min;
                // World edges of the box; their directions give the rotation, their lengths the size.
                // LookRotation's X axis may point opposite to the mirrored X edge; a box is
                // symmetric, so the oriented box is the same.
                var ex = t.TransformVector(new Vector3(size.x, 0f, 0f));
                var ey = t.TransformVector(new Vector3(0f, size.y, 0f));
                var ez = t.TransformVector(new Vector3(0f, 0f, size.z));
                var info = new SceneObjectInfo
                {
                    id = o.id,
                    displayName = string.IsNullOrEmpty(o.display_name) ? o.id : o.display_name,
                    aliases = string.IsNullOrEmpty(o.prompt) ? new List<string>() : new List<string> { o.prompt },
                    tags = new List<string> { "segmented" },
                    center = t.TransformPoint((min + max) * 0.5f),
                    size = new Vector3(ex.magnitude, ey.magnitude, ez.magnitude),
                    rotation = Quaternion.LookRotation(ez, ey),
                    source = "segmentation",
                    notes = $"SAM 3 prompt '{o.prompt}', {o.count} Gaussians; box = 2-98 % of their centres (approximate).",
                };
                registry.Upsert(info);
                m_RegisteredIds.Add(o.id);
            }
            if (m_RegisteredIds.Count > 0)
                AppLog.Info("Highlights", $"Registered as scene objects: {string.Join(", ", m_RegisteredIds)}.");
        }

        private void Unregister()
        {
            if (m_RegisteredIds.Count == 0) return;
            if (Services.TryGet<IObjectRegistry>(out var registry))
                foreach (var id in m_RegisteredIds)
                    if (registry.TryResolve(id, out var info) && info.source == "segmentation") registry.Remove(id);
            m_RegisteredIds.Clear();
        }

        // ------------------------------------------------------------------ helpers -------------

        private static bool Matches(ObjectDto o, string query)
        {
            var q = SceneObjectInfo.Normalize(query);
            return q.Length > 0 && (SceneObjectInfo.Normalize(o.id) == q || SceneObjectInfo.Normalize(o.display_name) == q ||
                                    SceneObjectInfo.Normalize(o.prompt) == q);
        }

        private static Color ColorOf(ObjectDto o) =>
            o.color != null && o.color.Length >= 3 ? new Color(o.color[0], o.color[1], o.color[2]) : Color.red;

        // Folder (containing highlights.json) or the json itself; absolute or under StreamingAssets.
        private static string ResolveManifest(string configured)
        {
            if (string.IsNullOrWhiteSpace(configured)) return null;
            var p = configured.Trim();
            if (!Path.IsPathRooted(p)) p = Path.Combine(Application.streamingAssetsPath, p);
            if (Directory.Exists(p)) p = Path.Combine(p, "highlights.json");
            return p;
        }

        [Serializable] private sealed class ManifestDto { public int version; public string ply_sha256; public long gaussian_count; public ObjectDto[] objects; }

        [Serializable]
        private sealed class ObjectDto
        {
            public string id, display_name, prompt, labels;
            public float[] color, box_min, box_max, median;
            public int count;
        }

        // Centres (.ply coordinates) and radii of each object's visible Gaussians. Worker thread only.
        private sealed class PointSet
        {
            public Vector3[][] Centres;
            public float[][] Radii;
            public string Error;
            public int Generation;

            public static PointSet Read(string plyPath, byte[] index, int objects, int generation)
            {
                var result = new PointSet { Generation = generation };
                try
                {
                    var names = new[] { "x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2" };
                    if (!PlyPositionStats.ReadSelectedRows(plyPath, names, index, out var c, out var rows, out var err)) { result.Error = err; return result; }
                    var cl = new List<Vector3>[objects];
                    var rl = new List<float>[objects];
                    for (int k = 0; k < objects; k++) { cl[k] = new List<Vector3>(); rl[k] = new List<float>(); }
                    // opacity is a logit: sigmoid(o) >= 0.1  <=>  o >= logit(0.1)
                    float minLogit = Mathf.Log(PointMinOpacity / (1f - PointMinOpacity));
                    for (int i = 0; i < rows.Length; i++)
                    {
                        if (c[3][i] < minLogit) continue;
                        int k = index[rows[i]] - 1;
                        if (k < 0 || k >= objects) continue;
                        cl[k].Add(new Vector3(c[0][i], c[1][i], c[2][i]));
                        rl[k].Add(Mathf.Exp(Mathf.Max(c[4][i], Mathf.Max(c[5][i], c[6][i])))); // scales are logs
                    }
                    result.Centres = Array.ConvertAll(cl, l => l.ToArray());
                    result.Radii = Array.ConvertAll(rl, l => l.ToArray());
                }
                catch (Exception e) { result.Error = "object points: " + e.Message; }
                return result;
            }
        }

        // The checked set: objects + per-row object number (0 = none, k = objects[k - 1]).
        private sealed class LoadedSet
        {
            public ObjectDto[] Objects;
            public byte[] Index;
            public string Hash;
            public string Error;

            // Worker thread: plain file IO and hashing, no Unity objects.
            public static LoadedSet Read(string manifestPath, string plyPath)
            {
                try
                {
                    if (!File.Exists(manifestPath)) return Fail($"highlight manifest not found: {manifestPath}");
                    var m = JsonUtility.FromJson<ManifestDto>(File.ReadAllText(manifestPath));
                    if (m == null || m.objects == null || m.objects.Length == 0) return Fail("highlight manifest has no objects");
                    if (m.objects.Length > 255) return Fail("at most 255 highlight objects are supported");
                    string hash;
                    using (var s = new FileStream(plyPath, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20))
                    using (var sha = SHA256.Create())
                        hash = BitConverter.ToString(sha.ComputeHash(s)).Replace("-", "").ToLowerInvariant();
                    if (!string.Equals(hash, m.ply_sha256, StringComparison.OrdinalIgnoreCase))
                        return Fail("the highlight set belongs to another .ply (SHA-256 differs); load the original file it was made for");

                    var dir = Path.GetDirectoryName(manifestPath);
                    byte[] index = null;
                    for (int k = 0; k < m.objects.Length; k++)
                    {
                        var o = m.objects[k];
                        if (string.IsNullOrEmpty(o.id) || string.IsNullOrEmpty(o.labels)) return Fail($"object {k} has no id or labels file");
                        var labels = File.ReadAllBytes(Path.Combine(dir, o.labels));
                        if (labels.LongLength != m.gaussian_count) return Fail($"{o.labels}: {labels.Length} labels for {m.gaussian_count} Gaussians");
                        index ??= new byte[labels.Length];
                        // Later objects win where labels overlap (manifest order).
                        for (int i = 0; i < labels.Length; i++) if (labels[i] != 0) index[i] = (byte)(k + 1);
                    }
                    return new LoadedSet { Objects = m.objects, Index = index, Hash = hash };
                }
                catch (Exception e)
                {
                    return Fail("could not read the highlight set: " + e.Message);
                }
            }

            private static LoadedSet Fail(string error) => new LoadedSet { Error = error };
        }
    }
}
