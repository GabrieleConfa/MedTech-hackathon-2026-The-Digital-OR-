// -----------------------------------------------------------------------------------------------
// TableGapSequence.cs  (module: Measurement)
//
// What:  One key (T) plays a 5-second sequence: the central table lights up (red sweep), then the
//        blue table (blue sweep), then a line grows from the side of the central table to the
//        facing side of the blue table, with a running length, ending in "length ± error".
//        Pressing T again hides everything.
// Why:   A short, repeatable demo of "find two objects, measure the gap between them, and say how
//        sure we are". The splat package can only recolour by rewriting and reloading the .ply
//        (seconds), so the highlights here are an overlay (shader DigitalOR/HighlightPoints) drawn
//        over the labelled Gaussians; that is what makes a 5-second animation possible.
// How it connects (Core contracts only):
//   * ISceneHighlights.TryGetObjectPoints: world centres + radii of each object's visible
//     Gaussians (from the SAM 3 highlight set, digital-or/src/segmentation/export_highlights.py).
//   * ISceneScale: meters per unit (the metric splats load calibrated).
//   * IMeasurementAssessment: if check lengths were measured, their mean relative error is the
//     scale part of the error; otherwise assumedScaleRelativeError is used and the label says so.
//   * InputGate: typing in the console does not trigger the key.
// The gap (worker thread): both point sets thinned on a voxel grid; for every blue-table point
//   the nearest central-table point; the 2 % closest pairs give the line ends (mean of their
//   points) and the length. Error = sqrt(edge^2 + (scale error x length)^2), where edge combines
//   the spread of the 5 % closest distances (how sharp the facing sides are) and the Gaussians'
//   own size there. Distances use Gaussian centres: approximate, demo only.
//        If the loaded set has no fromObject/toObject (other prompts), the first two objects are used.
// Extend: other object pairs (fromObject / toObject), a JSON command that plays the sequence.
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using DigitalOR.Core;
using UnityEngine;
using UnityEngine.Rendering;

namespace DigitalOR.Measurement
{
    /// <summary>Key-triggered animation: two highlighted objects and the measured gap between them.</summary>
    public sealed class TableGapSequence : MonoBehaviour
    {
        /// <summary>Key that plays (or hides) the sequence. H is the overview.</summary>
        public KeyCode key = KeyCode.T;

        /// <summary>Highlight object shown first; the line starts at its side.</summary>
        public string fromObject = "table_central";

        /// <summary>Highlight object shown second; the line ends at its side.</summary>
        public string toObject = "table_blue";

        /// <summary>Overlay colour of fromObject (red, as requested).</summary>
        public Color fromColor = new Color(1f, 0.1f, 0.05f);

        /// <summary>Overlay colour of toObject (blue, as requested).</summary>
        public Color toColor = new Color(0.1f, 0.35f, 1f);

        /// <summary>Whole sequence, from the first highlight to the final label (seconds).</summary>
        [Min(1f)] public float totalSeconds = 5f;

        /// <summary>Line colour.</summary>
        public Color lineColor = new Color(1f, 0.85f, 0.2f);

        /// <summary>Line width in world units (the metric splats: meters).</summary>
        [Min(0.001f)] public float lineWidth = 0.012f;

        /// <summary>
        /// Relative scale error used when no check lengths were measured (IMeasurementAssessment).
        /// An assumption, not a measurement: the label marks it "assumed".
        /// </summary>
        [Range(0f, 0.2f)] public float assumedScaleRelativeError = 0.01f;

        /// <summary>Overlay disc radius = Gaussian radius x this, clamped to [pointRadiusMin, pointRadiusMax] (world units).</summary>
        [Min(0.1f)] public float pointRadiusScale = 2f;

        /// <summary>Smallest overlay disc radius (world units): fills the gaps between sparse centres.</summary>
        [Min(0f)] public float pointRadiusMin = 0.009f;

        /// <summary>Largest overlay disc radius (world units).</summary>
        [Min(0.001f)] public float pointRadiusMax = 0.025f;

        /// <summary>Opacity of one overlay disc (overlapping discs add up).</summary>
        [Range(0.05f, 1f)] public float pointAlpha = 0.35f;

        /// <summary>Overlay shader (DigitalOR/HighlightPoints); found by name when empty.</summary>
        public Shader overlayShader;

        // Share of the timeline per phase: first object, second object, line growth; the rest = label.
        private const float FromEnd = 0.24f, ToEnd = 0.48f, LineEnd = 0.88f;

        private enum State { Idle, Playing, Shown }

        private State m_State;
        private float m_Time;
        private Mesh m_FromMesh, m_ToMesh;
        private Material m_FromMat, m_ToMat, m_LineMat;
        private LineRenderer m_Line;
        private GameObject m_CapA, m_CapB;
        private Task<GapResult> m_GapTask;
        private GapResult m_Gap;
        private Vector3[] m_GapFor; // the "from" centres array the result belongs to (cached per load)
        private string m_Label;
        private float m_LabelAlpha;
        private Vector3 m_LabelWorld;
        private GUIStyle m_Style;
        private string m_FromId, m_ToId; // objects actually shown (fromObject/toObject or the first two)

        private void Update()
        {
            if (!InputGate.KeyboardCapturedByUI && Input.GetKeyDown(key))
            {
                if (m_State == State.Idle) Play(); else Hide();
            }
            if (m_State == State.Playing) Advance(Time.unscaledDeltaTime);
            if (m_State != State.Idle) DrawOverlays();
        }

        private void OnDisable() => Hide();

        private void OnDestroy()
        {
            Hide();
            foreach (var o in new UnityEngine.Object[] { m_FromMesh, m_ToMesh, m_FromMat, m_ToMat, m_LineMat })
                if (o != null) Destroy(o);
        }

        // ------------------------------------------------------------------ sequence --------------

        private void Play()
        {
            if (!Services.TryGet<ISceneHighlights>(out var hl) || !hl.Available)
            {
                AppLog.Warn("TableGap", "No highlight set for this file (SplatConfig.highlightManifestPath).");
                return;
            }
            // A set made from other prompts (start menu) has other ids: then the first two objects are used.
            string from = fromObject, to = toObject;
            var ids = new List<string>();
            foreach (var o in hl.Objects) ids.Add(o.Id);
            if ((!ids.Contains(from) || !ids.Contains(to)) && ids.Count >= 2) { from = ids[0]; to = ids[1]; }
            m_FromId = from; m_ToId = to;
            bool okFrom = hl.TryGetObjectPoints(from, out var fromPts, out var fromRad, out var fromSetColor, out var m1);
            bool okTo = hl.TryGetObjectPoints(to, out var toPts, out var toRad, out var toSetColor, out var m2);
            if (!okFrom || !okTo)
            {
                AppLog.Warn("TableGap", $"Objects not ready: {m1 ?? ""} {m2 ?? ""}".Trim());
                return;
            }
            if (fromPts.Length == 0 || toPts.Length == 0) { AppLog.Warn("TableGap", "An object has no visible Gaussians."); return; }

            if (!EnsureMaterials()) return;
            foreach (var mat in new[] { m_FromMat, m_ToMat })
            {
                mat.SetFloat("_RadiusScale", pointRadiusScale);
                mat.SetFloat("_RadiusMin", pointRadiusMin);
                mat.SetFloat("_RadiusMax", Mathf.Max(pointRadiusMin, pointRadiusMax));
                mat.SetFloat("_Alpha", pointAlpha);
            }
            // Configured pair: the requested red/blue; fallback pair: the colours of the highlight set.
            BuildMesh(ref m_FromMesh, fromPts, fromRad, from == fromObject ? fromColor : fromSetColor);
            BuildMesh(ref m_ToMesh, toPts, toRad, to == toObject ? toColor : toSetColor);

            // The gap is computed once per loaded file (the arrays are cached by the highlight service).
            if (!ReferenceEquals(m_GapFor, fromPts))
            {
                m_Gap = null;
                m_GapFor = fromPts;
                m_GapTask = Task.Run(() => GapResult.Compute(fromPts, fromRad, toPts, toRad));
            }
            m_Time = 0f;
            m_Label = null;
            m_LabelAlpha = 0f;
            m_State = State.Playing;
        }

        private void Hide()
        {
            m_State = State.Idle;
            if (m_Line != null) m_Line.enabled = false;
            if (m_CapA != null) m_CapA.SetActive(false);
            if (m_CapB != null) m_CapB.SetActive(false);
            m_Label = null;
        }

        private void Advance(float dt)
        {
            if (m_GapTask != null && m_GapTask.IsCompleted)
            {
                m_Gap = m_GapTask.Result; // Compute catches its own errors
                m_GapTask = null;
                if (m_Gap.Error != null) AppLog.Warn("TableGap", m_Gap.Error);
                else Log(m_Gap);
            }
            float lineStart = ToEnd * totalSeconds;
            // Hold just before the line phase if the worker is still busy (normally well under a second).
            if (m_Gap == null && m_Time + dt >= lineStart) { m_Time = lineStart; return; }
            m_Time = Mathf.Min(m_Time + dt, totalSeconds);

            float u = m_Time / totalSeconds;
            m_FromMat.SetFloat("_Reveal", Mathf.InverseLerp(0f, FromEnd, u) * 1.1f);
            m_ToMat.SetFloat("_Reveal", Mathf.InverseLerp(FromEnd, ToEnd, u) * 1.1f);

            if (m_Gap != null && m_Gap.Error == null && u > ToEnd)
            {
                float g = Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(ToEnd, LineEnd, u));
                var tip = Vector3.Lerp(m_Gap.A, m_Gap.B, g);
                ShowLine(m_Gap.A, tip, g >= 1f);
                m_LabelWorld = (m_Gap.A + tip) * 0.5f;
                bool done = u >= LineEnd;
                m_Label = done ? FinalLabel(m_Gap) : FormatLength(m_Gap.Length * g);
                m_LabelAlpha = done ? Mathf.Lerp(0.6f, 1f, Mathf.InverseLerp(LineEnd, 1f, u)) : 0.85f;
            }
            if (m_Time >= totalSeconds) m_State = State.Shown;
        }

        // ------------------------------------------------------------------ drawing ---------------

        private void DrawOverlays()
        {
            Graphics.DrawMesh(m_FromMesh, Matrix4x4.identity, m_FromMat, 0, null, 0, null, ShadowCastingMode.Off, false);
            Graphics.DrawMesh(m_ToMesh, Matrix4x4.identity, m_ToMat, 0, null, 0, null, ShadowCastingMode.Off, false);
        }

        private bool EnsureMaterials()
        {
            if (m_FromMat != null) return true;
            var shader = overlayShader != null ? overlayShader : Shader.Find("DigitalOR/HighlightPoints");
            if (shader == null) { AppLog.Warn("TableGap", "Shader DigitalOR/HighlightPoints not found."); return false; }
            m_FromMat = new Material(shader) { hideFlags = HideFlags.DontSave };
            m_ToMat = new Material(shader) { hideFlags = HideFlags.DontSave };

            // Built-in line material: vertex colours, drawn on top of everything (the splats write no depth).
            m_LineMat = new Material(Shader.Find("Hidden/Internal-Colored")) { hideFlags = HideFlags.DontSave };
            m_LineMat.SetInt("_ZTest", (int)CompareFunction.Always);
            m_LineMat.SetInt("_ZWrite", 0);
            m_LineMat.SetInt("_Cull", (int)CullMode.Off);
            m_LineMat.renderQueue = 3200;

            var go = new GameObject("TableGapLine");
            go.transform.SetParent(transform, false);
            m_Line = go.AddComponent<LineRenderer>();
            m_Line.sharedMaterial = m_LineMat;
            m_Line.useWorldSpace = true;
            m_Line.positionCount = 2;
            m_Line.numCapVertices = 4;
            m_Line.shadowCastingMode = ShadowCastingMode.Off;
            m_Line.receiveShadows = false;
            m_Line.enabled = false;
            m_CapA = Cap("TableGapEndA");
            m_CapB = Cap("TableGapEndB");
            return true;
        }

        private GameObject Cap(string name)
        {
            var go = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            go.name = name;
            // No collider: picking must not hit the markers (PointPicker tries colliders first).
            Destroy(go.GetComponent<Collider>());
            go.transform.SetParent(transform, false);
            go.GetComponent<MeshRenderer>().sharedMaterial = m_LineMat;
            go.GetComponent<MeshRenderer>().shadowCastingMode = ShadowCastingMode.Off;
            go.SetActive(false);
            return go;
        }

        private void ShowLine(Vector3 a, Vector3 tip, bool reached)
        {
            m_Line.enabled = true;
            m_Line.startWidth = m_Line.endWidth = lineWidth;
            m_Line.startColor = m_Line.endColor = lineColor;
            m_Line.SetPosition(0, a);
            m_Line.SetPosition(1, tip);
            float d = lineWidth * 3f;
            m_CapA.SetActive(true);
            m_CapA.transform.position = a;
            m_CapA.transform.localScale = Vector3.one * d;
            m_CapB.SetActive(reached);
            m_CapB.transform.position = tip;
            m_CapB.transform.localScale = Vector3.one * d;
        }

        // Quads (4 vertices per point) expanded in the shader; uv1 = (radius, progress along the long axis).
        private static void BuildMesh(ref Mesh mesh, Vector3[] pts, float[] radii, Color color)
        {
            if (mesh == null) mesh = new Mesh { name = "HighlightPoints", indexFormat = IndexFormat.UInt32, hideFlags = HideFlags.DontSave };
            mesh.Clear();
            var min = pts[0]; var max = pts[0];
            foreach (var p in pts) { min = Vector3.Min(min, p); max = Vector3.Max(max, p); }
            // Sweep along the longer horizontal axis (world Y is up after the splat transform).
            bool alongX = max.x - min.x >= max.z - min.z;
            float lo = alongX ? min.x : min.z, span = Mathf.Max(1e-6f, alongX ? max.x - min.x : max.z - min.z);

            int n = pts.Length;
            var v = new Vector3[n * 4];
            var c = new Color[n * 4];
            var uv0 = new Vector2[n * 4];
            var uv1 = new Vector2[n * 4];
            var idx = new int[n * 4];
            var corners = new[] { new Vector2(-1, -1), new Vector2(1, -1), new Vector2(1, 1), new Vector2(-1, 1) };
            for (int i = 0; i < n; i++)
            {
                float prog = ((alongX ? pts[i].x : pts[i].z) - lo) / span;
                for (int k = 0; k < 4; k++)
                {
                    int j = i * 4 + k;
                    v[j] = pts[i]; c[j] = color; uv0[j] = corners[k]; uv1[j] = new Vector2(radii[i], prog); idx[j] = j;
                }
            }
            mesh.vertices = v;
            mesh.colors = c;
            mesh.uv = uv0;
            mesh.uv2 = uv1;
            mesh.SetIndices(idx, MeshTopology.Quads, 0);
            var b = new Bounds((min + max) * 0.5f, max - min);
            b.Expand(0.1f); // billboards extend past the centres
            mesh.bounds = b;
        }

        private void OnGUI()
        {
            if (m_State == State.Idle || string.IsNullOrEmpty(m_Label)) return;
            var cam = Camera.main;
            if (cam == null) return;
            var sp = cam.WorldToScreenPoint(m_LabelWorld);
            if (sp.z <= 0f) return; // behind the camera
            m_Style ??= new GUIStyle(GUI.skin.box) { richText = true, fontSize = 15, alignment = TextAnchor.MiddleCenter, wordWrap = false };
            var content = new GUIContent(m_Label);
            var size = m_Style.CalcSize(content) + new Vector2(16f, 8f);
            var r = new Rect(sp.x - size.x * 0.5f, Screen.height - sp.y - size.y - 14f, size.x, size.y);
            var old = GUI.color;
            GUI.color = new Color(1f, 1f, 1f, m_LabelAlpha);
            GUI.Box(r, content, m_Style);
            GUI.color = old;
        }

        // ------------------------------------------------------------------ numbers ---------------

        private static float MetersPerUnit(out bool calibrated)
        {
            calibrated = Services.TryGet<ISceneScale>(out var s) && s.IsCalibrated;
            return calibrated ? s.MetersPerUnit : 1f;
        }

        private string FormatLength(float units)
        {
            float mpu = MetersPerUnit(out bool cal);
            return cal ? $"<b>{units * mpu:0.00} m</b>" : $"<b>{units:0.000} units</b>";
        }

        // Error parts: edge sharpness (from the points) and scale (check lengths, or the assumption).
        private void ErrorParts(GapResult g, out float edgeM, out float rel, out string relSource, out float totalM, out bool cal)
        {
            float mpu = MetersPerUnit(out cal);
            edgeM = g.EdgeSigma * mpu;
            rel = assumedScaleRelativeError;
            relSource = "assumed";
            if (Services.TryGet<IMeasurementAssessment>(out var a))
            {
                var s = a.Summarize();
                if (s.count > 0 && s.calibrated) { rel = Mathf.Abs(s.meanAbsRelativeError); relSource = $"{s.count} check length{(s.count == 1 ? "" : "s")}"; }
            }
            float lenM = g.Length * mpu;
            totalM = Mathf.Sqrt(edgeM * edgeM + rel * lenM * rel * lenM);
        }

        private string FinalLabel(GapResult g)
        {
            ErrorParts(g, out float edgeM, out float rel, out string src, out float totalM, out bool cal);
            string unit = cal ? "m" : "units";
            string len = cal ? $"{g.Length * MetersPerUnit(out _):0.00}" : $"{g.Length:0.000}";
            string err = cal ? $"{totalM:0.00}" : $"{totalM:0.000}";
            return $"<b>{len} {unit} ± {err} {unit}</b>\n<size=11>edges ±{edgeM:0.000} {unit}, scale ±{rel * 100f:0.0} % ({src}) · approximate</size>";
        }

        private void Log(GapResult g)
        {
            ErrorParts(g, out float edgeM, out float rel, out string src, out float totalM, out bool cal);
            float mpu = MetersPerUnit(out _);
            AppLog.Info("TableGap", $"{m_FromId} -> {m_ToId}: {g.Length * mpu:0.000} {(cal ? "m" : "units")} ± {totalM:0.000} " +
                                    $"(edges ±{edgeM:0.000}: spread {g.Spread * mpu:0.000}, Gaussian size {g.Size * mpu:0.000}; scale ±{rel * 100f:0.0} % {src}); " +
                                    $"ends {g.A} / {g.B}; {g.Pairs} closest pairs of {g.Points} thinned points. Gaussian centres: approximate.");
        }

        /// <summary>Result of the gap search (world units). Computed on a worker thread.</summary>
        private sealed class GapResult
        {
            public Vector3 A, B;           // line ends: side of "from", side of "to"
            public float Length;           // |B - A|
            public float Spread, Size;     // edge parts
            public float EdgeSigma;        // sqrt(Spread^2 + Size^2)
            public int Pairs, Points;
            public string Error;

            public static GapResult Compute(Vector3[] a, float[] ra, Vector3[] b, float[] rb)
            {
                var r = new GapResult();
                try
                {
                    // Voxel thinning (0.5 % of the pair's extent, ~1.5 cm here) keeps the brute force small.
                    var min = a[0]; var max = a[0];
                    foreach (var p in a) { min = Vector3.Min(min, p); max = Vector3.Max(max, p); }
                    foreach (var p in b) { min = Vector3.Min(min, p); max = Vector3.Max(max, p); }
                    float voxel = Mathf.Max(1e-4f, (max - min).magnitude * 0.005f);
                    Thin(a, ra, voxel, min, out var ta, out var tra);
                    Thin(b, rb, voxel, min, out var tb, out var trb);
                    r.Points = ta.Count + tb.Count;

                    // For every "to" point, the nearest "from" point.
                    int n = tb.Count;
                    var dist = new float[n];
                    var near = new int[n];
                    for (int i = 0; i < n; i++)
                    {
                        float best = float.MaxValue; int bi = 0;
                        var q = tb[i];
                        for (int j = 0; j < ta.Count; j++)
                        {
                            float d = (ta[j] - q).sqrMagnitude;
                            if (d < best) { best = d; bi = j; }
                        }
                        dist[i] = Mathf.Sqrt(best);
                        near[i] = bi;
                    }
                    var order = new int[n];
                    for (int i = 0; i < n; i++) order[i] = i;
                    Array.Sort((float[])dist.Clone(), order);

                    int k2 = Mathf.Clamp(Mathf.CeilToInt(n * 0.02f), Mathf.Min(20, n), n);
                    int k5 = Mathf.Clamp(Mathf.CeilToInt(n * 0.05f), Mathf.Min(50, n), n);
                    Vector3 sa = Vector3.zero, sb = Vector3.zero;
                    float size = 0f;
                    for (int t = 0; t < k2; t++)
                    {
                        int i = order[t];
                        sb += tb[i]; sa += ta[near[i]];
                        size += 0.5f * (trb[i] + tra[near[i]]);
                    }
                    r.A = sa / k2; r.B = sb / k2;
                    r.Length = (r.B - r.A).magnitude;
                    r.Size = size / k2;
                    double mean = 0, sq = 0;
                    for (int t = 0; t < k5; t++) mean += dist[order[t]];
                    mean /= k5;
                    for (int t = 0; t < k5; t++) { double d = dist[order[t]] - mean; sq += d * d; }
                    r.Spread = (float)Math.Sqrt(sq / k5);
                    r.EdgeSigma = Mathf.Sqrt(r.Spread * r.Spread + r.Size * r.Size);
                    r.Pairs = k2;
                }
                catch (Exception e) { r.Error = "gap computation failed: " + e.Message; }
                return r;
            }

            private static void Thin(Vector3[] p, float[] rad, float voxel, Vector3 origin, out List<Vector3> pts, out List<float> radii)
            {
                var seen = new HashSet<long>();
                pts = new List<Vector3>();
                radii = new List<float>();
                for (int i = 0; i < p.Length; i++)
                {
                    var c = (p[i] - origin) / voxel;
                    long key = ((long)Mathf.FloorToInt(c.x) & 0x1FFFFF) | (((long)Mathf.FloorToInt(c.y) & 0x1FFFFF) << 21) | (((long)Mathf.FloorToInt(c.z) & 0x1FFFFF) << 42);
                    if (!seen.Add(key)) continue;
                    pts.Add(p[i]);
                    radii.Add(rad[i]);
                }
            }
        }
    }
}
