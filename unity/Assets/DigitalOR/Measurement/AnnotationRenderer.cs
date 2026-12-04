// -----------------------------------------------------------------------------------------------
// AnnotationRenderer.cs  (module: Measurement)
//
// What:  Draws overlay annotations: wire boxes (highlights), line segments (measurements) and
//        cross markers (picked points), each with an optional text label. Implements Core's
//        IAnnotationService.
// Why:   Commands like highlight_object / measure_distance / show_clearance need visible output
//        on top of a splat, which has no meshes to recolor. Keyed annotations make updates easy:
//        drawing the same key again replaces it, and prefixes ("clearance/...") group them.
// How it connects: registered as IAnnotationService. Any module draws through the interface.
//
// Unity specifics:
//   * Lines use GL immediate mode in OnRenderObject, which Unity calls after a camera has
//     rendered the scene, so the lines appear on top of the splat (the built-in splat renderer
//     draws at CameraEvent.BeforeForwardAlpha). OnRenderObject also runs for the Scene view
//     camera, so annotations are visible there too.
//   * The material uses the built-in "Hidden/Internal-Colored" shader with ZTest Always, so
//     annotations stay visible through placeholder geometry. GL lines are 1 pixel wide on
//     D3D12; for a thicker look each line is drawn three times with a small screen-space offset.
//   * Labels are drawn with IMGUI (OnGUI): world point -> Camera.WorldToScreenPoint. IMGUI's
//     y axis points DOWN while screen space y points UP, hence y = Screen.height - screen.y.
// Extend: new shapes -> add an AnnotationKind, a draw branch in DrawLines and an anchor in
//        LabelAnchor. Keep everything keyed.
// -----------------------------------------------------------------------------------------------
using System.Collections.Generic;
using DigitalOR.Core;
using UnityEngine;
using UnityEngine.Rendering;

namespace DigitalOR.Measurement
{
    /// <summary>Keyed overlay annotations (boxes, lines, markers, labels); implements <see cref="IAnnotationService"/>.</summary>
    [DefaultExecutionOrder(-430)]
    public sealed class AnnotationRenderer : MonoBehaviour, IAnnotationService
    {
        /// <summary>Marker size settings.</summary>
        [SerializeField] private MeasurementConfig config;

        private enum AnnotationKind { Box, Line, Marker }

        private sealed class Annotation
        {
            public AnnotationKind kind;
            public Vector3 a, b, size;
            public Quaternion rotation = Quaternion.identity;
            public Color color;
            public string label;
        }

        // Insertion-ordered so labels drawn later appear on top of earlier ones.
        private readonly Dictionary<string, Annotation> m_Items = new();
        private readonly List<string> m_Order = new();
        private Material m_Material;
        private GUIStyle m_LabelStyle;

        /// <summary>Number of annotations currently shown.</summary>
        public int Count => m_Items.Count;

        private void Awake()
        {
            if (config == null) config = ScriptableObject.CreateInstance<MeasurementConfig>();
            Services.Register<IAnnotationService>(this);
        }

        private void OnDestroy()
        {
            Services.Unregister<IAnnotationService>(this);
            if (m_Material != null) Destroy(m_Material);
        }

        /// <inheritdoc />
        public void DrawBox(string key, Vector3 center, Vector3 size, Quaternion rotation, Color color, string label) =>
            Put(key, new Annotation { kind = AnnotationKind.Box, a = center, size = size, rotation = rotation, color = color, label = label });

        /// <inheritdoc />
        public void DrawLine(string key, Vector3 a, Vector3 b, Color color, string label) =>
            Put(key, new Annotation { kind = AnnotationKind.Line, a = a, b = b, color = color, label = label });

        /// <inheritdoc />
        public void DrawMarker(string key, Vector3 point, Color color, string label) =>
            Put(key, new Annotation { kind = AnnotationKind.Marker, a = point, color = color, label = label });

        /// <inheritdoc />
        public void Remove(string key)
        {
            if (key != null && m_Items.Remove(key)) m_Order.Remove(key);
        }

        /// <inheritdoc />
        public void RemoveByPrefix(string prefix)
        {
            if (string.IsNullOrEmpty(prefix)) return;
            foreach (var k in m_Order.ToArray())
                if (k.StartsWith(prefix)) Remove(k);
        }

        /// <inheritdoc />
        public void ClearAll()
        {
            m_Items.Clear();
            m_Order.Clear();
            EventBus.Publish(new AnnotationsCleared());
        }

        private void Put(string key, Annotation a)
        {
            if (string.IsNullOrEmpty(key)) return;
            if (!m_Items.ContainsKey(key)) m_Order.Add(key);
            m_Items[key] = a;
        }

        // ------------------------------------------------------------------ drawing -------------

        private void EnsureMaterial()
        {
            if (m_Material != null) return;
            var shader = Shader.Find("Hidden/Internal-Colored");
            m_Material = new Material(shader) { hideFlags = HideFlags.HideAndDontSave };
            m_Material.SetInt("_SrcBlend", (int)BlendMode.SrcAlpha);
            m_Material.SetInt("_DstBlend", (int)BlendMode.OneMinusSrcAlpha);
            m_Material.SetInt("_Cull", (int)CullMode.Off);
            m_Material.SetInt("_ZWrite", 0);
            m_Material.SetInt("_ZTest", (int)CompareFunction.Always);
        }

        private void OnRenderObject()
        {
            var cam = Camera.current;
            if (m_Items.Count == 0 || cam == null) return;
            EnsureMaterial();
            m_Material.SetPass(0);

            GL.PushMatrix();
            GL.MultMatrix(Matrix4x4.identity); // vertices below are in world space
            GL.Begin(GL.LINES);
            foreach (var key in m_Order)
            {
                var item = m_Items[key];
                GL.Color(item.color);
                DrawItem(item, cam);
            }
            GL.End();
            GL.PopMatrix();
        }

        private void DrawItem(Annotation item, Camera cam)
        {
            switch (item.kind)
            {
                case AnnotationKind.Box:
                {
                    // 8 corners: centre + R * (+-half per axis). Corner index bits select the sign
                    // per axis (bit0 = x, bit1 = y, bit2 = z); an edge joins corners differing in one bit.
                    var half = item.size * 0.5f;
                    var c = new Vector3[8];
                    for (int i = 0; i < 8; i++)
                        c[i] = item.a + item.rotation * new Vector3((i & 1) == 0 ? -half.x : half.x, (i & 2) == 0 ? -half.y : half.y, (i & 4) == 0 ? -half.z : half.z);
                    for (int i = 0; i < 8; i++)
                        for (int bit = 1; bit <= 4; bit <<= 1)
                            if ((i & bit) == 0) ThickLine(c[i], c[i | bit], cam);
                    break;
                }
                case AnnotationKind.Line:
                    ThickLine(item.a, item.b, cam);
                    // Small end ticks make the measured points easy to see.
                    Cross(item.a, cam, 0.5f);
                    Cross(item.b, cam, 0.5f);
                    break;
                case AnnotationKind.Marker:
                    Cross(item.a, cam, 1f);
                    break;
            }
        }

        // Draws a cross whose size is a fixed fraction of the camera distance, so it looks the
        // same size on screen regardless of zoom (and regardless of the arbitrary scene units).
        private void Cross(Vector3 p, Camera cam, float factor)
        {
            float s = Vector3.Distance(cam.transform.position, p) * config.markerScreenFraction * factor;
            ThickLine(p - Vector3.right * s, p + Vector3.right * s, cam);
            ThickLine(p - Vector3.up * s, p + Vector3.up * s, cam);
            ThickLine(p - Vector3.forward * s, p + Vector3.forward * s, cam);
        }

        // Fakes a ~2-3 px line: the segment plus two copies shifted by a tiny amount along the
        // camera's up axis, scaled with distance so the shift stays about one pixel wide.
        private static void ThickLine(Vector3 a, Vector3 b, Camera cam)
        {
            GL.Vertex(a); GL.Vertex(b);
            float pixelWorld = 2f * Mathf.Tan(cam.fieldOfView * 0.5f * Mathf.Deg2Rad) / Mathf.Max(1, cam.pixelHeight);
            var off = cam.transform.up * pixelWorld;
            float da = Vector3.Distance(cam.transform.position, a), db = Vector3.Distance(cam.transform.position, b);
            GL.Vertex(a + off * da); GL.Vertex(b + off * db);
            GL.Vertex(a - off * da); GL.Vertex(b - off * db);
        }

        // ------------------------------------------------------------------ labels --------------

        private void OnGUI()
        {
            var cam = Camera.main;
            if (cam == null || m_Items.Count == 0) return;
            m_LabelStyle ??= new GUIStyle(GUI.skin.box)
            {
                fontSize = 13,
                alignment = TextAnchor.MiddleCenter,
                normal = { textColor = Color.white },
                wordWrap = false,
            };

            foreach (var key in m_Order)
            {
                var item = m_Items[key];
                if (string.IsNullOrEmpty(item.label)) continue;
                var sp = cam.WorldToScreenPoint(LabelAnchor(item));
                if (sp.z <= 0f) continue; // behind the camera
                var content = new GUIContent(item.label);
                var size = m_LabelStyle.CalcSize(content);
                var rect = new Rect(sp.x - size.x * 0.5f, Screen.height - sp.y - size.y - 6f, size.x + 8f, size.y + 4f);
                var prev = GUI.color;
                GUI.color = new Color(item.color.r, item.color.g, item.color.b, 1f);
                GUI.Box(rect, content, m_LabelStyle);
                GUI.color = prev;
            }
        }

        private static Vector3 LabelAnchor(Annotation item) => item.kind switch
        {
            AnnotationKind.Box => item.a + item.rotation * new Vector3(0, item.size.y * 0.5f, 0), // top centre
            AnnotationKind.Line => (item.a + item.b) * 0.5f,                                      // midpoint
            _ => item.a,
        };
    }
}
