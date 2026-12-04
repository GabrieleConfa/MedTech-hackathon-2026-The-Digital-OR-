// -----------------------------------------------------------------------------------------------
// SplatWalls.cs  (module: Splat)
//
// What:  Implements ISceneWalls: room barriers (walls, floor, ceiling) fitted by clicking, with
//        RANSAC on the Gaussians around the clicked point. Gaussians on or outside a barrier are
//        cut from what is rendered (through SplatCleaning's filtered copy); everything inside the
//        room stays. Each barrier is drawn as a flat surface that fills the holes.
// Why:   Plain walls reconstruct badly: holes where the haze was removed, clouds behind the wall,
//        reflections below a shiny floor (camera_v3: about 13 % of the visible Gaussians lie
//        below the floor). Automatic fitting was tried and rejected (duplicate wall layers, one
//        side without a clear wall); a click is always right.
// How it connects:
//   * Owned by SplatSceneHost; registered as ISceneWalls. PointPicker (P mode) calls
//     TryAddWallAt; the F2 panel in StatusHud uses the rest of the contract.
//   * Changed -> SplatCleaning.RequestApply: writes a copy without the cut Gaussians and swaps
//     the renderer. Planes are in FILE coordinates (the .ply's own frame), so they stay valid
//     whatever the axis correction, and the surfaces are children of the splat's transform.
//   * SplatSceneHost.TryPickSplat also ray-casts the surfaces, so clicks through a hole land on
//     the wall.
// How a fit works:
//   1. Neighbourhood: Gaussians (opacity >= wallMinOpacity) of the SOURCE file in a cylinder
//      around the click ray: within wallFitRadiusFraction x room diagonal of the ray, from 1 radius
//      before the picked point to 2 radii behind it. Why a cylinder along the ray: the picker
//      stops where the haze in front of a plain wall reaches half opacity, measured on camera_v3
//      1.4 units (6 % of the diagonal) in front of the wall and 0.65 above the floor; a sphere
//      around the picked point barely touches the surface. The source (not the rendered copy) is
//      used, so an already cut wall can still be refitted. Faint Gaussians are included because
//      plain walls consist mostly of them.
//   2. RANSAC: 400 random triples -> plane; inliers = |distance| < wallInlierFraction x diagonal;
//      keep the plane with most inliers. Then refit: centroid + smallest-eigenvalue eigenvector
//      of the inliers' covariance (least-squares plane), and recount.
//   3. Grow: all Gaussians within the inlier distance of that plane and within 2.5 radii of the
//      picked point, refit, twice. A patch of ~1 unit cannot fix the tilt of a ~0.1 unit thick
//      floor layer well; the grown region can (camera_v3 wall: 87.7 -> 89.8 deg from vertical).
//      Note: camera_v3's floor really is ~9.5 deg off file +Y (the reconstruction is not levelled).
//   4. Inside = the camera's side (the user stands in the room when clicking).
//   5. A near-identical existing barrier (angle < 10 deg, offset < 3 x inlier distance) is replaced.
//   6. Colour = mean colour of the grown inliers (spherical-harmonics DC term: rgb = 0.5 + 0.2821 x f_dc).
// Surfaces: a large square on the plane clipped by the other barriers and by the room box (1-99
//   percentile, +5 %): convex polygons that meet at the room's corners. Shader DigitalOR/WallSurface:
//   drawn in the opaque queue with depth write, i.e. before the splats (CameraEvent
//   .BeforeForwardAlpha), which depth-test against it, so nothing behind a surface shows.
// Limitation: barriers are infinite planes; in an L-shaped room one wall's plane would cut the
//   other wing. Fine for box-like rooms.
// Master switch (Enabled): off = "safe spot" with only the opacity threshold; no cut, no surfaces,
//   no barrier picking, P mode refuses. Barriers stay saved. The switch is stored globally in the
//   same file, so it survives restarts.
// Files: per SourceKey in Application.persistentDataPath/digital_or_walls.json (planes, colours,
//   barrier thickness in file units) plus the global "enabled" flag.
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using DigitalOR.Core;
using UnityEngine;

namespace DigitalOR.Splat
{
    /// <summary>Room barriers fitted by clicking; see file header.</summary>
    internal sealed class SplatWalls : ISceneWalls
    {
        private const float SHC0 = 0.2820948f; // spherical-harmonics band-0 constant
        private const int RansacIterations = 400;

        private struct Wall
        {
            public Vector3 n;   // unit normal, pointing into the room (file coordinates)
            public float d;     // plane: dot(n, p) + d = 0
            public Color color;
        }

        private readonly SplatSceneHost m_Host;
        private readonly SplatConfig m_Config;
        private readonly string m_SaveFile;
        private readonly List<Wall> m_Walls = new();

        private int m_Generation;
        private string m_Key;
        private string m_Local;
        private float m_Barrier = -1f;      // file units; -1 = not known yet (set from the sample)
        private bool m_Visible;
        private bool m_Enabled;
        // Effective switch: the config flag (feature off for the project) AND the runtime safe-spot switch.
        private bool On => m_Config.enableWalls && m_Enabled;
        private float m_Alpha;

        // Visible Gaussians of the source, for fitting (file coordinates) and wall colours.
        private Vector3[] m_Pts;
        private Color[] m_Cols;
        private Vector3 m_BoxMin, m_BoxMax;
        private float m_Diag;
        private Task<(Vector3[] pts, Color[] cols, Vector3 min, Vector3 max, string error)> m_SampleTask;
        private int m_SampleGeneration;

        private GameObject m_Root;
        private Material m_Material;

        /// <summary>Raised when the cut changes (barriers or thickness); SplatCleaning re-applies.</summary>
        public event Action Changed;

        public SplatWalls(SplatSceneHost host, SplatConfig config)
        {
            m_Host = host;
            m_Config = config;
            m_Visible = config.wallSurfacesVisible;
            m_Alpha = config.wallSurfaceAlpha;
            m_SaveFile = Path.Combine(Application.persistentDataPath, "digital_or_walls.json");
            m_Enabled = Read().enabled;
        }

        // ------------------------------------------------------------------ ISceneWalls ---------

        /// <inheritdoc />
        public bool Ready => m_Pts != null && m_Host.HasSplat;

        /// <inheritdoc />
        public bool Enabled
        {
            get => m_Enabled;
            set
            {
                if (value == m_Enabled) return;
                m_Enabled = value;
                try
                {
                    var data = Read();
                    data.enabled = value;
                    File.WriteAllText(m_SaveFile, JsonUtility.ToJson(data, true));
                }
                catch (Exception e)
                {
                    AppLog.Warn("Walls", "Could not save the barrier switch: " + e.Message);
                }
                if (m_Root != null) m_Root.SetActive(m_Visible && On);
                AppLog.Info("Walls", value ? $"Barriers ON ({m_Walls.Count} barrier(s) cut and drawn)."
                                           : "Barriers OFF: safe spot, only the opacity threshold applies (barriers stay saved).");
                if (m_Walls.Count > 0) Changed?.Invoke(); // re-cut with / without the barriers
            }
        }

        /// <inheritdoc />
        public int Count => m_Walls.Count;

        /// <inheritdoc />
        public float BarrierFraction => m_Diag > 0f && m_Barrier >= 0f ? m_Barrier / m_Diag : m_Config.wallBarrierFraction;

        /// <inheritdoc />
        public bool SurfacesVisible
        {
            get => m_Visible;
            set { m_Visible = value; if (m_Root != null) m_Root.SetActive(value && On); }
        }

        /// <inheritdoc />
        public float SurfaceAlpha
        {
            get => m_Alpha;
            set
            {
                m_Alpha = Mathf.Clamp01(value);
                if (m_Root == null) return;
                // Recolour only (the slider changes it every frame while dragging).
                foreach (var mr in m_Root.GetComponentsInChildren<MeshRenderer>(true))
                {
                    var c = mr.sharedMaterial.color;
                    mr.sharedMaterial.color = new Color(c.r, c.g, c.b, m_Alpha);
                }
            }
        }

        /// <inheritdoc />
        public bool TryAddWallAt(Vector3 worldPoint, Vector3 worldViewer, out string message)
        {
            if (!m_Config.enableWalls) { message = "walls are disabled (SplatConfig.enableWalls)"; return false; }
            if (!m_Enabled) { message = "barriers are switched off (safe spot); switch them on in the F2 panel"; return false; }
            if (!Ready) { message = m_SampleTask != null ? "still reading the Gaussians for fitting; try again in a moment" : "needs a loaded local .ply"; return false; }
            var t = m_Host.BackendTransform;
            var p = t.InverseTransformPoint(worldPoint);
            var viewer = t.InverseTransformPoint(worldViewer);

            float radius = m_Config.wallFitRadiusFraction * m_Diag, thr = m_Config.wallInlierFraction * m_Diag;
            var ray = p - viewer;
            float tPick = ray.magnitude;
            if (tPick < 1e-6f) { message = "the clicked point is at the camera"; return false; }
            ray /= tPick;
            float tMin = tPick - radius, tMax = tPick + 2f * radius, r2 = radius * radius;
            var near = new List<Vector3>();
            for (int i = 0; i < m_Pts.Length; i++)
            {
                var q = m_Pts[i] - viewer;
                float along = Vector3.Dot(q, ray);
                if (along < tMin || along > tMax) continue;
                if ((q - ray * along).sqrMagnitude <= r2) near.Add(m_Pts[i]);
            }
            if (near.Count < 30) { message = $"only {near.Count} Gaussians along the click; click directly on the wall surface"; return false; }

            if (!FitPlane(near, thr, out var n, out var d, out var inliers))
            { message = "no plane found around the click"; return false; }
            float share = (float)inliers.Count / near.Count;
            var grown = GrowPlane(ref n, ref d, p, 2.5f * radius, thr);
            if (n.x * viewer.x + n.y * viewer.y + n.z * viewer.z + d < 0f) { n = -n; d = -d; } // inside = camera side

            var col = Color.black;
            foreach (int i in grown) col += m_Cols[i];
            col /= Mathf.Max(1, grown.Count);
            var wall = new Wall { n = n, d = d, color = new Color(col.r, col.g, col.b, 1f) };

            string action = "added";
            int replace = m_Walls.FindIndex(w => Vector3.Dot(w.n, n) > Mathf.Cos(10f * Mathf.Deg2Rad) && Mathf.Abs(w.d - d) < 3f * thr);
            if (replace >= 0) { m_Walls.RemoveAt(replace); action = "replaced the matching barrier"; }
            m_Walls.Add(wall);
            if (m_Barrier < 0f) m_Barrier = m_Config.wallBarrierFraction * m_Diag;

            Save();
            RebuildSurfaces();
            Changed?.Invoke();
            // n points inside (to the camera): a positive distance means the picked point is on the
            // inside, i.e. the plane lies behind it, as expected when the click hit the haze.
            float behind = Vector3.Dot(n, p) + d;
            message = $"Barrier {action}: {inliers.Count:N0} of {near.Count:N0} Gaussians along the click fit the plane ({100f * share:0} %), " +
                      $"{Mathf.Abs(behind):0.##} units {(behind >= 0f ? "behind" : "in front of")} the picked point, {Vector3.Angle(n, Vector3.up):0} deg from file +Y" +
                      (share < 0.3f ? " - the area does not look flat; check the result" : "") + $". {m_Walls.Count} barrier(s); cutting...";
            return true;
        }

        /// <inheritdoc />
        public bool RemoveLast(out string message)
        {
            if (m_Walls.Count == 0) { message = "no barrier to remove"; return false; }
            m_Walls.RemoveAt(m_Walls.Count - 1);
            Save();
            RebuildSurfaces();
            Changed?.Invoke();
            message = $"Removed the last barrier; {m_Walls.Count} left.";
            return true;
        }

        /// <inheritdoc />
        public void Clear()
        {
            if (m_Walls.Count == 0) return;
            m_Walls.Clear();
            Save();
            RebuildSurfaces();
            Changed?.Invoke();
        }

        /// <inheritdoc />
        public bool SetBarrierFraction(float fraction, out string message)
        {
            if (!Ready) { message = "needs a loaded local .ply"; return false; }
            m_Barrier = Mathf.Clamp(fraction, 0f, 0.1f) * m_Diag;
            Save();
            if (m_Walls.Count > 0) Changed?.Invoke();
            message = $"Barrier thickness {m_Barrier:0.###} units ({100f * BarrierFraction:0.0} % of the room diagonal).";
            return true;
        }

        // ------------------------------------------------------------------ for the module -------

        /// <summary>Barriers for the cut (file coordinates, normal inside) and the thickness; empty when none.</summary>
        internal List<Vector4> Planes(out float margin)
        {
            margin = Mathf.Max(0f, m_Barrier);
            var list = new List<Vector4>(m_Walls.Count);
            if (!On) return list; // feature off or safe spot: no barrier cut
            foreach (var w in m_Walls) list.Add(new Vector4(w.n.x, w.n.y, w.n.z, w.d));
            return list;
        }

        /// <summary>Text that changes whenever the cut changes (for the cache file name); empty without barriers.</summary>
        internal string Signature()
        {
            if (m_Walls.Count == 0 || !On) return string.Empty; // off: same copy as "threshold only"
            // Invariant culture: a German locale would write decimal commas into the file name key.
            static string F(float f) => f.ToString("R", System.Globalization.CultureInfo.InvariantCulture);
            var sb = new StringBuilder(F(m_Barrier));
            foreach (var w in m_Walls) sb.Append('|').Append(F(w.n.x)).Append(';').Append(F(w.n.y)).Append(';').Append(F(w.n.z)).Append(';').Append(F(w.d));
            return sb.ToString();
        }

        /// <summary>
        /// Nearest barrier surface along a ray in file coordinates (only where the surface exists:
        /// inside the other barriers and the room box).
        /// </summary>
        internal bool Raycast(Vector3 origin, Vector3 dir, out float t)
        {
            t = float.PositiveInfinity;
            if (m_Walls.Count == 0 || m_Diag <= 0f || !On) return false;
            for (int i = 0; i < m_Walls.Count; i++)
            {
                var w = m_Walls[i];
                float denom = Vector3.Dot(w.n, dir);
                if (Mathf.Abs(denom) < 1e-8f) continue;
                float ti = -(Vector3.Dot(w.n, origin) + w.d) / denom;
                if (ti <= 0f || ti >= t) continue;
                if (OnSurface(origin + dir * ti, i)) t = ti;
            }
            return !float.IsPositiveInfinity(t);
        }

        /// <summary>Called by the host when a new source starts loading: loads its saved barriers.</summary>
        public void BeginSource(string key, string localPath)
        {
            m_Generation++;
            m_Walls.Clear();
            m_Pts = null; m_Cols = null; m_Diag = 0f;
            m_SampleTask = null;
            m_Barrier = -1f;
            DestroySurfaces();
            bool isPly = localPath != null && localPath.EndsWith(".ply", StringComparison.OrdinalIgnoreCase);
            m_Key = isPly ? key : null;
            m_Local = isPly ? localPath : null;
            if (m_Key == null || !m_Config.enableWalls || !m_Config.persistWallsPerSource) return;
            var set = Read().sets.Find(x => x != null && x.source == m_Key);
            if (set?.walls == null) return;
            m_Barrier = set.barrier;
            foreach (var w in set.walls) m_Walls.Add(new Wall { n = w.normal.normalized, d = w.d, color = w.color });
            if (m_Walls.Count > 0) AppLog.Info("Walls", $"Restored {m_Walls.Count} barrier(s) for this file.");
        }

        /// <summary>Called by the host once the source is shown: reads the Gaussians for fitting.</summary>
        public void OnLoaded()
        {
            if (m_Local == null || !m_Config.enableWalls) return;
            var src = m_Local;
            int max = m_Config.wallSampleMax;
            float minOp = m_Config.wallMinOpacity;
            m_SampleGeneration = m_Generation;
            m_SampleTask = Task.Run(() => ReadSample(src, max, minOp));
        }

        /// <summary>Called every frame by the host (main thread).</summary>
        public void Update()
        {
            if (m_SampleTask == null || !m_SampleTask.IsCompleted) return;
            var (pts, cols, min, max, error) = m_SampleTask.Result; // completed; ReadSample catches its own errors
            m_SampleTask = null;
            if (m_SampleGeneration != m_Generation) return;
            if (pts == null) { AppLog.Warn("Walls", "Wall fitting unavailable: " + error); return; }
            m_Pts = pts; m_Cols = cols; m_BoxMin = min; m_BoxMax = max;
            m_Diag = (max - min).magnitude;
            RebuildSurfaces();
        }

        // ------------------------------------------------------------------ fitting --------------

        private static bool FitPlane(List<Vector3> pts, float thr, out Vector3 n, out float d, out List<int> inliers)
        {
            n = default; d = 0f; inliers = null;
            var rng = new System.Random(12345); // fixed seed: the same click gives the same plane
            int bestCount = 0;
            for (int it = 0; it < RansacIterations; it++)
            {
                int a = rng.Next(pts.Count), b = rng.Next(pts.Count), c = rng.Next(pts.Count);
                if (a == b || b == c || a == c) continue;
                var nn = Vector3.Cross(pts[b] - pts[a], pts[c] - pts[a]);
                float len = nn.magnitude;
                if (len < 1e-9f) continue;
                nn /= len;
                float dd = -Vector3.Dot(nn, pts[a]);
                int count = 0;
                for (int i = 0; i < pts.Count; i++) if (Mathf.Abs(Vector3.Dot(nn, pts[i]) + dd) < thr) count++;
                if (count > bestCount) { bestCount = count; n = nn; d = dd; }
            }
            if (bestCount < 3) return false;

            // Least-squares refit on the inliers, then recount.
            for (int pass = 0; pass < 2; pass++)
            {
                inliers = new List<int>();
                for (int i = 0; i < pts.Count; i++) if (Mathf.Abs(Vector3.Dot(n, pts[i]) + d) < thr) inliers.Add(i);
                if (inliers.Count < 3) return false;
                var c = Vector3.zero;
                foreach (int i in inliers) c += pts[i];
                c /= inliers.Count;
                var cov = new double[3, 3];
                foreach (int i in inliers)
                {
                    var q = pts[i] - c;
                    cov[0, 0] += q.x * q.x; cov[0, 1] += q.x * q.y; cov[0, 2] += q.x * q.z;
                    cov[1, 1] += q.y * q.y; cov[1, 2] += q.y * q.z; cov[2, 2] += q.z * q.z;
                }
                cov[1, 0] = cov[0, 1]; cov[2, 0] = cov[0, 2]; cov[2, 1] = cov[1, 2];
                SplatOrientation.JacobiEigen(cov, out var evals, out var evecs);
                int smallest = 0;
                for (int k = 1; k < 3; k++) if (evals[k] < evals[smallest]) smallest = k;
                n = SplatOrientation.Column(evecs, smallest);
                d = -Vector3.Dot(n, c);
            }
            return true;
        }

        // Region growing: refit on every sample point near the plane within growRadius of the click.
        // Returns the indices (into m_Pts) of the last inlier set.
        private List<int> GrowPlane(ref Vector3 n, ref float d, Vector3 centre, float growRadius, float thr)
        {
            var idx = new List<int>();
            float r2 = growRadius * growRadius;
            for (int pass = 0; pass < 2; pass++)
            {
                idx.Clear();
                var c = Vector3.zero;
                for (int i = 0; i < m_Pts.Length; i++)
                {
                    var q = m_Pts[i];
                    if (Mathf.Abs(Vector3.Dot(n, q) + d) >= thr || (q - centre).sqrMagnitude > r2) continue;
                    idx.Add(i);
                    c += q;
                }
                if (idx.Count < 3) break;
                c /= idx.Count;
                var cov = new double[3, 3];
                foreach (int i in idx)
                {
                    var q = m_Pts[i] - c;
                    cov[0, 0] += q.x * q.x; cov[0, 1] += q.x * q.y; cov[0, 2] += q.x * q.z;
                    cov[1, 1] += q.y * q.y; cov[1, 2] += q.y * q.z; cov[2, 2] += q.z * q.z;
                }
                cov[1, 0] = cov[0, 1]; cov[2, 0] = cov[0, 2]; cov[2, 1] = cov[1, 2];
                SplatOrientation.JacobiEigen(cov, out var evals, out var evecs);
                int smallest = 0;
                for (int k = 1; k < 3; k++) if (evals[k] < evals[smallest]) smallest = k;
                var n2 = SplatOrientation.Column(evecs, smallest);
                if (Vector3.Dot(n2, n) < 0f) n2 = -n2; // keep the side
                n = n2;
                d = -Vector3.Dot(n, c);
            }
            return idx;
        }

        private static (Vector3[] pts, Color[] cols, Vector3 min, Vector3 max, string error) ReadSample(string src, int max, float minOpacity)
        {
            try
            {
                var names = new[] { "x", "y", "z", "opacity", "f_dc_0", "f_dc_1", "f_dc_2" };
                bool hasColour = PlyPositionStats.ReadProperties(src, names, max, out var c, out _, out var err);
                if (!hasColour && !PlyPositionStats.ReadProperties(src, new[] { "x", "y", "z", "opacity" }, max, out c, out _, out err))
                    return (null, null, default, default, err);
                int n = c[0].Length;
                var pts = new List<Vector3>(n / 4);
                var cols = new List<Color>(n / 4);
                for (int i = 0; i < n; i++)
                {
                    float op = 1f / (1f + MathF.Exp(-c[3][i]));
                    if (op < minOpacity) continue; // the faintest haze does not define surfaces
                    pts.Add(new Vector3(c[0][i], c[1][i], c[2][i]));
                    cols.Add(hasColour
                        ? new Color(Mathf.Clamp01(0.5f + SHC0 * c[4][i]), Mathf.Clamp01(0.5f + SHC0 * c[5][i]), Mathf.Clamp01(0.5f + SHC0 * c[6][i]), 1f)
                        : new Color(0.75f, 0.75f, 0.75f, 1f));
                }
                if (pts.Count < 100) return (null, null, default, default, $"too few Gaussians ({pts.Count})");
                // Room box from the clearly visible Gaussians only (the faint ones spread wider).
                var solid = new List<Vector3>(pts.Count);
                for (int i = 0; i < n; i++)
                    if (1f / (1f + MathF.Exp(-c[3][i])) >= 0.05f) solid.Add(new Vector3(c[0][i], c[1][i], c[2][i]));
                if (solid.Count < 100) solid = pts;
                var min = new Vector3(Pct(solid, 0, 1f), Pct(solid, 1, 1f), Pct(solid, 2, 1f));
                var mx = new Vector3(Pct(solid, 0, 99f), Pct(solid, 1, 99f), Pct(solid, 2, 99f));
                return (pts.ToArray(), cols.ToArray(), min, mx, null);
            }
            catch (Exception e)
            {
                return (null, null, default, default, e.Message);
            }
        }

        private static float Pct(List<Vector3> pts, int axis, float p)
        {
            var v = new float[pts.Count];
            for (int i = 0; i < v.Length; i++) v[i] = pts[i][axis];
            Array.Sort(v);
            return v[Mathf.Clamp((int)Math.Round(p / 100.0 * (v.Length - 1)), 0, v.Length - 1)];
        }

        // ------------------------------------------------------------------ surfaces -------------

        // True when a point of wall i's plane lies on its drawn surface: inside the other barriers
        // and inside the enlarged room box (the same half-spaces that clip the polygon).
        private bool OnSurface(Vector3 q, int i)
        {
            float eps = 1e-4f * m_Diag;
            for (int j = 0; j < m_Walls.Count; j++)
                if (j != i && Vector3.Dot(m_Walls[j].n, q) + m_Walls[j].d < -eps) return false;
            BoxPlanes(out var mn, out var mx);
            return q.x >= mn.x - eps && q.y >= mn.y - eps && q.z >= mn.z - eps && q.x <= mx.x + eps && q.y <= mx.y + eps && q.z <= mx.z + eps;
        }

        private void BoxPlanes(out Vector3 min, out Vector3 max)
        {
            var pad = (m_BoxMax - m_BoxMin) * 0.05f;
            min = m_BoxMin - pad;
            max = m_BoxMax + pad;
        }

        private void RebuildSurfaces()
        {
            DestroySurfaces();
            // Not HasSplat: the renderer may be swapping to a filtered copy right now; the
            // transform (and so the file frame) exists throughout.
            if (m_Walls.Count == 0 || m_Diag <= 0f) return;
            var parent = m_Host.BackendTransform;
            if (parent == null) return;

            if (m_Material == null)
            {
                // Shader.Find works in the Editor; a player build must include the shader
                // (Project Settings > Graphics > Always Included Shaders) or it falls back.
                var shader = Shader.Find("DigitalOR/WallSurface");
                if (shader == null) { AppLog.Warn("Walls", "Shader DigitalOR/WallSurface not found; using Unlit/Color (opaque)."); shader = Shader.Find("Unlit/Color"); }
                m_Material = new Material(shader);
            }

            m_Root = new GameObject("RoomBarriers");
            // Child of the splat: its local space is the file frame, the planes' own frame.
            m_Root.transform.SetParent(parent, false);
            m_Root.SetActive(m_Visible && On);
            BoxPlanes(out var bmin, out var bmax);
            for (int i = 0; i < m_Walls.Count; i++)
            {
                var poly = SurfacePolygon(i, bmin, bmax);
                if (poly.Count < 3) continue;
                var mesh = new Mesh { name = $"barrier_{i}" };
                mesh.SetVertices(poly);
                var tris = new List<int>();
                for (int k = 1; k + 1 < poly.Count; k++) { tris.Add(0); tris.Add(k); tris.Add(k + 1); }
                mesh.SetTriangles(tris, 0);
                mesh.RecalculateBounds();
                var go = new GameObject($"Barrier {i + 1}");
                go.transform.SetParent(m_Root.transform, false);
                go.AddComponent<MeshFilter>().sharedMesh = mesh;
                var mr = go.AddComponent<MeshRenderer>();
                var mat = new Material(m_Material);
                var c = m_Walls[i].color;
                mat.color = new Color(c.r, c.g, c.b, m_Alpha);
                mr.sharedMaterial = mat;
                mr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                mr.receiveShadows = false;
            }
        }

        // A large square on the plane, clipped (Sutherland-Hodgman) by the other barriers and the box.
        private List<Vector3> SurfacePolygon(int i, Vector3 bmin, Vector3 bmax)
        {
            var w = m_Walls[i];
            var centre = (bmin + bmax) * 0.5f;
            centre -= w.n * (Vector3.Dot(w.n, centre) + w.d); // project onto the plane
            var u = Vector3.Cross(w.n, Mathf.Abs(w.n.y) < 0.9f ? Vector3.up : Vector3.right).normalized;
            var v = Vector3.Cross(w.n, u);
            float h = 2f * m_Diag;
            var poly = new List<Vector3> { centre + (-u - v) * h, centre + (u - v) * h, centre + (u + v) * h, centre + (-u + v) * h };
            for (int j = 0; j < m_Walls.Count && poly.Count >= 3; j++)
                if (j != i) poly = Clip(poly, m_Walls[j].n, m_Walls[j].d);
            // Box: keep x >= min.x  <=>  dot(+X, p) - min.x >= 0, and x <= max.x  <=>  dot(-X, p) + max.x >= 0.
            poly = Clip(poly, Vector3.right, -bmin.x); poly = Clip(poly, Vector3.left, bmax.x);
            poly = Clip(poly, Vector3.up, -bmin.y); poly = Clip(poly, Vector3.down, bmax.y);
            poly = Clip(poly, Vector3.forward, -bmin.z); poly = Clip(poly, Vector3.back, bmax.z);
            return poly;
        }

        // Keeps the part of a convex polygon where dot(n, p) + d >= 0.
        private static List<Vector3> Clip(List<Vector3> poly, Vector3 n, float d)
        {
            var output = new List<Vector3>(poly.Count + 2);
            for (int k = 0; k < poly.Count; k++)
            {
                var a = poly[k];
                var b = poly[(k + 1) % poly.Count];
                float da = Vector3.Dot(n, a) + d, db = Vector3.Dot(n, b) + d;
                if (da >= 0f) output.Add(a);
                if ((da >= 0f) != (db >= 0f)) output.Add(a + (b - a) * (da / (da - db)));
            }
            return output;
        }

        private void DestroySurfaces()
        {
            if (m_Root == null) return;
            foreach (var mf in m_Root.GetComponentsInChildren<MeshFilter>()) UnityEngine.Object.Destroy(mf.sharedMesh);
            foreach (var mr in m_Root.GetComponentsInChildren<MeshRenderer>()) UnityEngine.Object.Destroy(mr.sharedMaterial);
            UnityEngine.Object.Destroy(m_Root);
            m_Root = null;
        }

        // ------------------------------------------------------------------ persistence ----------

        [Serializable] private sealed class SavedWall { public Vector3 normal; public float d; public Color color; }
        [Serializable] private sealed class SavedSet { public string source; public float barrier; public List<SavedWall> walls = new(); }
        // enabled: global master switch (missing in older files -> the initializer's true).
        [Serializable] private sealed class SavedFile { public int version = 1; public bool enabled = true; public List<SavedSet> sets = new(); }

        private void Save()
        {
            if (m_Key == null || !m_Config.persistWallsPerSource) return;
            try
            {
                var data = Read();
                data.sets.RemoveAll(x => x == null || x.source == m_Key);
                if (m_Walls.Count > 0)
                {
                    var set = new SavedSet { source = m_Key, barrier = m_Barrier };
                    foreach (var w in m_Walls) set.walls.Add(new SavedWall { normal = w.n, d = w.d, color = w.color });
                    data.sets.Add(set);
                }
                File.WriteAllText(m_SaveFile, JsonUtility.ToJson(data, true));
            }
            catch (Exception e)
            {
                AppLog.Warn("Walls", "Could not save the barriers: " + e.Message);
            }
        }

        private SavedFile Read()
        {
            try
            {
                if (File.Exists(m_SaveFile))
                {
                    var d = JsonUtility.FromJson<SavedFile>(File.ReadAllText(m_SaveFile));
                    if (d != null) { d.sets ??= new List<SavedSet>(); return d; }
                }
            }
            catch (Exception e)
            {
                AppLog.Warn("Walls", "Could not read saved barriers: " + e.Message);
            }
            return new SavedFile();
        }
    }
}
