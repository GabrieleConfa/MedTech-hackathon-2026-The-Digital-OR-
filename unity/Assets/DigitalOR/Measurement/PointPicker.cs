// -----------------------------------------------------------------------------------------------
// PointPicker.cs  (module: Measurement)
//
// What:  Mouse interaction for measuring: select an object with a click, measure the distance
//        between two clicked points, calibrate the scene scale from two clicked points plus a
//        typed real distance, or add a "check length" (two points plus the true distance) for the
//        accuracy assessment, or fit a room barrier (wall, floor, ceiling) at the clicked point.
// Why:   The scale must come from a known real length in the room (e.g. the door height), and its
//        accuracy from OTHER known lengths (e.g. the door width). Clicking both ends is the
//        quickest way to give either.
// How it connects:
//   * Picks, in this order: IProxyGeometry colliders (M5); the splat itself
//     (ISplatScene.TryPickSplat: the visible surface under the cursor, with a few pixels of
//     tolerance);
//     the registry boxes (works on the placeholder room). A splat point gets the id of the
//     smallest registry box containing it, if any.
//   * Publishes PointPicked; sets SessionContext.LastReferencedObjectId when an object is clicked;
//     draws through IAnnotationService; calibrates through ISceneScale; measures through
//     IMeasurementService; adds check lengths through IMeasurementAssessment; fits barriers
//     through ISceneWalls (Splat module).
//   * In a mode, a small white cross follows the cursor and shows where a click would land
//     (picked about 10 times per second, only when the mouse moves).
//   * Measure mode shows a readout box with the last distance; Backspace/Delete removes the
//     last measurement line.
// Extend: more modes (e.g. "angle", "area") -> add to Mode, handle clicks in OnPicked.
//
// Controls:  left click = select object (in normal mode) / pick point (in a mode)
//            M = measure   C = calibrate   K = check length   P = room barrier   Esc = cancel
//            Backspace / Delete = remove the last measurement (measure mode) / barrier (P mode)
// -----------------------------------------------------------------------------------------------
using System.Globalization;
using DigitalOR.Core;
using UnityEngine;

namespace DigitalOR.Measurement
{
    /// <summary>Click-based selection, measurement, calibration and check lengths.</summary>
    public sealed class PointPicker : MonoBehaviour
    {
        [SerializeField] private MeasurementConfig config;

        /// <summary>What a left click does.</summary>
        public enum Mode
        {
            /// <summary>Select the clicked object.</summary>
            Select,
            /// <summary>Two clicks measure a distance.</summary>
            Measure,
            /// <summary>Two clicks plus a typed length set the scale.</summary>
            Calibrate,
            /// <summary>Two clicks plus a name and the true length add a check length.</summary>
            Check,
            /// <summary>Each click fits a room barrier (wall, floor, ceiling) at the clicked point.</summary>
            Wall,
        }

        private const string InputOwner = "measurement.pick_dialog";

        private Mode m_Mode = Mode.Select;
        private Vector3? m_First;
        private Vector3 m_Second;
        private bool m_AwaitingDistance;
        private string m_DistanceText = "2.0";
        private string m_NameText;
        private int m_MeasureCount;
        // Measurement lines drawn in measure mode (annotation key, distance text), newest last.
        private readonly System.Collections.Generic.List<(string key, string display)> m_Measures = new();
        private string LastReadout => m_Measures.Count > 0 ? m_Measures[m_Measures.Count - 1].display : null;
        private Camera m_Camera;
        private GUIStyle m_HintStyle, m_ReadoutStyle;
        private Vector3 m_LastHoverMouse = new(-1f, -1f, 0f);
        private float m_NextHoverTime;
        private const float HoverInterval = 0.1f; // seconds between hover picks

        /// <summary>The current mode.</summary>
        public Mode CurrentMode => m_Mode;

        private void Awake()
        {
            if (config == null) config = ScriptableObject.CreateInstance<MeasurementConfig>();
            m_NameText = config.defaultCheckName;
        }

        private void OnDisable()
        {
            InputGate.SetKeyboardCapture(InputOwner, false);
            InputGate.SetPointerOver(InputOwner, false);
        }

        private void Update()
        {
            // Esc works while our own dialog has the keyboard, but not while another text box
            // (e.g. the command console) does: there Esc only leaves the text box.
            if (!InputGate.KeyboardCapturedByUI || m_AwaitingDistance)
            {
                if (Input.GetKeyDown(KeyCode.Escape)) CancelDialogAndSelect();
            }
            if (!InputGate.KeyboardCapturedByUI)
            {
                if (Input.GetKeyDown(KeyCode.M)) SetMode(m_Mode == Mode.Measure ? Mode.Select : Mode.Measure);
                if (Input.GetKeyDown(KeyCode.C)) SetMode(m_Mode == Mode.Calibrate ? Mode.Select : Mode.Calibrate);
                if (Input.GetKeyDown(KeyCode.K)) SetMode(m_Mode == Mode.Check ? Mode.Select : Mode.Check);
                if (Input.GetKeyDown(KeyCode.P) && Services.TryGet<ISceneWalls>(out _)) SetMode(m_Mode == Mode.Wall ? Mode.Select : Mode.Wall);
            }

            if (m_Mode == Mode.Wall && !InputGate.KeyboardCapturedByUI &&
                (Input.GetKeyDown(KeyCode.Backspace) || Input.GetKeyDown(KeyCode.Delete)) &&
                Services.TryGet<ISceneWalls>(out var walls))
            {
                walls.RemoveLast(out var msg);
                AppLog.Info("Walls", msg);
            }

            if (m_Mode == Mode.Measure && !InputGate.KeyboardCapturedByUI &&
                (Input.GetKeyDown(KeyCode.Backspace) || Input.GetKeyDown(KeyCode.Delete)))
                RemoveLastMeasurement();

            m_Camera = Camera.main;
            if (m_Camera == null) return;
            UpdateHover();

            if (m_AwaitingDistance || InputGate.PointerOverUI || !Input.GetMouseButtonDown(0)) return;
            var ray = m_Camera.ScreenPointToRay(Input.mousePosition);
            if (TryPick(ray, PixelAngle(m_Camera), config.splatPickRadiusPixels, out var point, out var objectId, out var why)) OnPicked(point, objectId);
            else if (m_Mode != Mode.Select) AppLog.Info("Measure", "Nothing picked: " + why);
        }

        // Hover marker: shows where a click would land. Re-picked only when the mouse moved and at
        // most every HoverInterval seconds (one pick costs a few milliseconds).
        private void UpdateHover()
        {
            bool active = m_Mode != Mode.Select && !m_AwaitingDistance && !InputGate.PointerOverUI;
            Services.TryGet<IAnnotationService>(out var ann);
            if (!active)
            {
                ann?.Remove("pick/hover");
                m_LastHoverMouse = new Vector3(-1f, -1f, 0f);
                return;
            }
            var mouse = Input.mousePosition;
            if ((mouse - m_LastHoverMouse).sqrMagnitude < 1f || Time.unscaledTime < m_NextHoverTime) return;
            m_LastHoverMouse = mouse;
            m_NextHoverTime = Time.unscaledTime + HoverInterval;
            var ray = m_Camera.ScreenPointToRay(mouse);
            if (TryPick(ray, PixelAngle(m_Camera), config.splatPickRadiusPixels, out var p, out _, out _))
                ann?.DrawMarker("pick/hover", p, new Color(1f, 1f, 1f, 0.8f), null);
            else
                ann?.Remove("pick/hover");
        }

        private void RemoveLastMeasurement()
        {
            if (m_Measures.Count == 0) { AppLog.Info("Measure", "No measurement to remove."); return; }
            var (key, display) = m_Measures[m_Measures.Count - 1];
            m_Measures.RemoveAt(m_Measures.Count - 1);
            if (Services.TryGet<IAnnotationService>(out var ann)) ann.Remove(key);
            AppLog.Info("Measure", $"Removed the last measurement ({display}).");
        }

        /// <summary>Switches mode and discards a half-finished pick.</summary>
        public void SetMode(Mode mode)
        {
            m_Mode = mode;
            m_First = null;
            m_AwaitingDistance = false;
            InputGate.SetKeyboardCapture(InputOwner, false);
            InputGate.SetPointerOver(InputOwner, false);
            if (Services.TryGet<IAnnotationService>(out var ann)) { ann.Remove("pick/first"); ann.Remove("pick/hover"); }
            m_LastHoverMouse = new Vector3(-1f, -1f, 0f); // re-pick the hover marker right away
            switch (mode)
            {
                case Mode.Measure: AppLog.Info("Measure", "Measure mode: click two points."); break;
                case Mode.Calibrate: AppLog.Info("Measure", "Calibrate mode: click both ends of a known length."); break;
                case Mode.Check: AppLog.Info("Measure", "Check mode: click both ends of a length you measured with a tape (not the calibration reference)."); break;
                case Mode.Wall: AppLog.Info("Walls", "Barrier mode: click on a wall, the floor or the ceiling (from inside the room). Backspace removes the last barrier."); break;
            }
        }

        // Esc / Cancel: also remove the half-drawn line of an open dialog.
        private void CancelDialogAndSelect()
        {
            if (m_AwaitingDistance && Services.TryGet<IAnnotationService>(out var ann)) ann.Remove("pick/pending");
            SetMode(Mode.Select);
        }

        /// <summary>
        /// Angle covered by one screen pixel: the vertical field of view spans pixelHeight pixels,
        /// so one pixel subtends about 2 * tan(fov/2) / pixelHeight radians near the screen centre.
        /// </summary>
        public static float PixelAngle(Camera cam) =>
            Mathf.Atan(2f * Mathf.Tan(cam.fieldOfView * 0.5f * Mathf.Deg2Rad) / Mathf.Max(1, cam.pixelHeight));

        /// <summary>Finds the point and object under a ray (proxy colliders, then splat, then registry boxes).</summary>
        /// <param name="ray">World-space ray.</param>
        /// <param name="pixelAngle">Angle of one screen pixel, radians (see <see cref="PixelAngle"/>).</param>
        /// <param name="tolerancePixels">On the splat, also try rays up to this many pixels around the cursor.</param>
        /// <param name="point">Hit point, world space.</param>
        /// <param name="objectId">Registry id of the hit object, or null.</param>
        /// <param name="whyNot">Why nothing was hit (when false).</param>
        /// <returns>True when something was hit.</returns>
        public static bool TryPick(Ray ray, float pixelAngle, float tolerancePixels, out Vector3 point, out string objectId, out string whyNot)
        {
            whyNot = null;
            if (Services.TryGet<IProxyGeometry>(out var proxy) && proxy.ColliderCount > 0 && proxy.Raycast(ray, 1e5f, out point, out objectId))
                return true;

            Services.TryGet<IObjectRegistry>(out var reg);
            if (Services.TryGet<ISplatScene>(out var scene) && scene.HasSplat)
            {
                if (scene.TryPickSplat(ray, pixelAngle, tolerancePixels, out point, out var msg))
                {
                    objectId = SmallestBoxContaining(reg, point);
                    return true;
                }
                whyNot = msg;
            }

            if (TryPickRegistryBox(reg, ray, out point, out objectId)) return true;
            whyNot ??= "no proxy geometry, splat or labeled object under the cursor";
            return false;
        }

        // Nearest registry box along the ray, skipping "structure" (floor, walls) unless nothing
        // else is hit, so clicks on the floor still give a point.
        private static bool TryPickRegistryBox(IObjectRegistry reg, Ray ray, out Vector3 point, out string objectId)
        {
            point = default;
            objectId = null;
            if (reg == null) return false;
            float best = float.PositiveInfinity, bestStructure = float.PositiveInfinity;
            string bestId = null, bestStructureId = null;
            foreach (var o in reg.All)
            {
                if (!BoxMath.RayIntersect(ray, o.center, o.size, o.rotation, out var t)) continue;
                bool structure = o.tags != null && o.tags.Contains("structure");
                if (structure) { if (t < bestStructure) { bestStructure = t; bestStructureId = o.id; } }
                else if (t < best) { best = t; bestId = o.id; }
            }
            if (bestId == null && bestStructureId == null) return false;
            bool useObj = bestId != null;
            objectId = useObj ? bestId : bestStructureId;
            point = ray.origin + ray.direction.normalized * (useObj ? best : bestStructure);
            return true;
        }

        // Registry box containing the point (closest point == the point itself), smallest volume
        // first, so a point on the robot on the table resolves to the robot.
        private static string SmallestBoxContaining(IObjectRegistry reg, Vector3 p)
        {
            if (reg == null) return null;
            string best = null;
            float bestVolume = float.PositiveInfinity;
            foreach (var o in reg.All)
            {
                if ((BoxMath.ClosestPoint(o, p) - p).sqrMagnitude > 1e-10f) continue;
                float v = o.size.x * o.size.y * o.size.z;
                if (v < bestVolume) { bestVolume = v; best = o.id; }
            }
            return best;
        }

        private void OnPicked(Vector3 point, string objectId)
        {
            EventBus.Publish(new PointPicked { point = point, objectId = objectId });
            Services.TryGet<IAnnotationService>(out var ann);

            if (m_Mode == Mode.Select)
            {
                if (objectId == null || !Services.TryGet<IObjectRegistry>(out var reg) || !reg.TryResolve(objectId, out var info)) return;
                SessionContext.LastReferencedObjectId = info.id;
                ann?.RemoveByPrefix("select/");
                ann?.DrawBox("select/" + info.id, info.center, info.size, info.rotation, config.highlightColor, info.displayName);
                AppLog.Info("Measure", $"Selected '{info.displayName}' ({info.id}).");
                return;
            }

            if (m_Mode == Mode.Wall)
            {
                // One click per barrier; the camera position tells which side is inside.
                if (!Services.TryGet<ISceneWalls>(out var walls)) { AppLog.Warn("Walls", "No barrier service (Splat module) available."); return; }
                if (walls.TryAddWallAt(point, m_Camera.transform.position, out var msg)) AppLog.Info("Walls", msg);
                else AppLog.Warn("Walls", "Barrier not added: " + msg);
                return;
            }

            var color = ModeColor();
            if (m_First == null)
            {
                m_First = point;
                ann?.DrawMarker("pick/first", point, color, "A");
                return;
            }

            var a = m_First.Value;
            ann?.Remove("pick/first");
            if (m_Mode == Mode.Measure)
            {
                m_First = null;
                if (!Services.TryGet<IMeasurementService>(out var ms)) return;
                var r = ms.MeasurePoints(a, point);
                m_MeasureCount++;
                var key = $"measure/pick{m_MeasureCount}";
                ann?.DrawLine(key, a, point, config.measureColor, r.display);
                m_Measures.Add((key, r.display));
                SessionContext.LastMeasurementSummary = $"picked points: {r.display}";
                AppLog.Info("Measure", $"Distance: {r.display}");
                return;
            }

            // Calibrate / Check: keep both points (m_First stays set) and ask for the real length.
            m_Second = point;
            m_AwaitingDistance = true;
            InputGate.SetKeyboardCapture(InputOwner, true);
            ann?.DrawLine("pick/pending", a, point, color, m_Mode == Mode.Calibrate ? "reference" : "check length");
        }

        private Color ModeColor() => m_Mode switch
        {
            Mode.Calibrate => config.calibrationColor,
            Mode.Check => config.checkColor,
            _ => config.measureColor,
        };

        private void OnGUI()
        {
            m_HintStyle ??= new GUIStyle(GUI.skin.box) { fontSize = 13, alignment = TextAnchor.MiddleCenter };
            if (m_Mode != Mode.Select && !m_AwaitingDistance)
            {
                string hint = m_Mode switch
                {
                    Mode.Measure => m_First == null ? "MEASURE: click the first point (Esc to cancel)" : "MEASURE: click the second point",
                    Mode.Calibrate => m_First == null ? "CALIBRATE: click one end of a known length (Esc to cancel)" : "CALIBRATE: click the other end",
                    Mode.Wall => "BARRIER: click a wall, the floor or the ceiling (Backspace removes the last, Esc ends)",
                    _ => m_First == null ? "CHECK: click one end of a tape-measured length (Esc to cancel)" : "CHECK: click the other end",
                };
                GUI.Box(new Rect(Screen.width * 0.5f - 250, Screen.height - 46, 500, 30), hint, m_HintStyle);
            }
            if (m_Mode == Mode.Measure && !string.IsNullOrEmpty(LastReadout))
            {
                m_ReadoutStyle ??= new GUIStyle(GUI.skin.box) { fontSize = 20, alignment = TextAnchor.MiddleCenter, richText = true };
                GUI.Box(new Rect(Screen.width * 0.5f - 250, Screen.height - 96, 500, 44),
                        $"Last distance: <b>{LastReadout}</b>   (Backspace removes)", m_ReadoutStyle);
            }
            if (m_AwaitingDistance) DrawLengthDialog();
        }

        // Small modal dialog asking for the real distance (and, for a check, a name).
        private void DrawLengthDialog()
        {
            bool check = m_Mode == Mode.Check;
            var rect = new Rect(Screen.width * 0.5f - 180, Screen.height * 0.5f - 70, 360, check ? 150 : 120);
            InputGate.SetPointerOver(InputOwner, rect.Contains(new Vector2(Input.mousePosition.x, Screen.height - Input.mousePosition.y)));
            GUI.Box(rect, check ? "Check length: true distance measured with a tape" : "Known real distance between the two points");

            float y = rect.y + 35;
            if (check)
            {
                GUI.Label(new Rect(rect.x + 15, y, 70, 22), "Name:");
                GUI.SetNextControlName("pick_name");
                m_NameText = GUI.TextField(new Rect(rect.x + 90, y, 250, 22), m_NameText ?? "");
                y += 30;
            }
            GUI.Label(new Rect(rect.x + 15, y, 70, 22), "Meters:");
            GUI.SetNextControlName("pick_meters");
            m_DistanceText = GUI.TextField(new Rect(rect.x + 90, y, 120, 22), m_DistanceText ?? "");
            // Focus the meters field when the dialog opens; afterwards leave focus where the user put it.
            var focused = GUI.GetNameOfFocusedControl();
            if (focused != "pick_meters" && focused != "pick_name") GUI.FocusControl("pick_meters");
            y += 40;

            bool enter = Event.current.type == EventType.KeyDown && (Event.current.keyCode == KeyCode.Return || Event.current.keyCode == KeyCode.KeypadEnter);
            if (GUI.Button(new Rect(rect.x + 15, y, 160, 30), check ? "Add check" : "Set scale") || enter)
            {
                Confirm();
                return;
            }
            if (GUI.Button(new Rect(rect.x + 185, y, 160, 30), "Cancel")) CancelDialogAndSelect();
        }

        private void Confirm()
        {
            Services.TryGet<IAnnotationService>(out var ann);
            ann?.Remove("pick/pending");
            var a = m_First ?? m_Second;
            var b = m_Second;
            var mode = m_Mode;

            // InvariantCulture: "2.05" must parse the same on a German-locale machine (where the
            // decimal separator is a comma). A comma typed by the user is accepted too.
            var txt = (m_DistanceText ?? "").Trim().Replace(',', '.');
            if (!float.TryParse(txt, NumberStyles.Float, CultureInfo.InvariantCulture, out var meters))
            {
                AppLog.Warn("Measure", $"'{m_DistanceText}' is not a number of meters; pick the two points again.");
                SetMode(mode);
                return;
            }

            if (mode == Mode.Calibrate)
            {
                if (Services.TryGet<ISceneScale>(out var scale))
                {
                    if (scale.TryCalibrate(a, b, meters, $"picked reference of {meters:0.###} m", out var err))
                        ann?.DrawLine("calibration/reference", a, b, config.calibrationColor, $"reference {meters:0.###} m");
                    else AppLog.Warn("Scale", err);
                }
                SetMode(Mode.Select);
                return;
            }

            // Check: stay in check mode so several lengths (or repeated picks) can be added in a row.
            if (Services.TryGet<IMeasurementAssessment>(out var assess))
            {
                if (!assess.TryAdd(m_NameText, a, b, meters, out _, out var err)) AppLog.Warn("Assess", err);
                else AppLog.Info("Assess", assess.Summarize().text);
            }
            else AppLog.Warn("Assess", "No MeasurementAssessment component in the scene.");
            SetMode(Mode.Check);
        }
    }
}
