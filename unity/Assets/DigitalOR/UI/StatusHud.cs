// -----------------------------------------------------------------------------------------------
// StatusHud.cs  (module: UI)
//
// What:  A small status box (top left), the F1 help overlay with all controls, and the F2
//        cleaning panel (opacity threshold of the loaded file, with a live kept-count preview,
//        and the room barriers: thickness, surfaces, remove). F3 hides the whole HUD (this box,
//        help, panels and the command console) for clean screenshots and demo videos.
// Why:   People at the demo need to see at a glance what is loaded, whether the scale is set
//        (meters only after calibration), and which keys do what.
// How it connects: only Core services (ISplatScene, ISceneScale, ICameraNavigator,
//        IObjectRegistry, IProxyGeometry, IMeasurementAssessment, ISplatCleaning, ISceneWalls), all optional.
// Extend: add a line in DrawStatus; keep the help text in sync with CameraNavigator/PointPicker.
// -----------------------------------------------------------------------------------------------
using DigitalOR.Core;
using UnityEngine;

namespace DigitalOR.UI
{
    /// <summary>Status box and help overlay.</summary>
    public sealed class StatusHud : MonoBehaviour
    {
        private const string PointerOwner = "ui.status_hud";

        private const string HelpText =
@"<b>Camera</b>
Right mouse drag   look (fly) / orbit (orbit mode)
W A S D            move        Q / E   down / up
Shift / Ctrl       faster / slower
Scroll             speed (fly) / zoom (orbit)
Middle drag        pan (orbit mode)
O                  toggle fly / orbit
F                  focus the last referenced object
H                  overview of the whole scene
T                  table gap: central table (red), blue table (blue),
                   then the gap line with length ± error (T again hides)
1..9               go to viewpoint 1..9
Alt + 1..9         save the current view as 1..9

<b>Picking and measuring</b>
Left click         select an object
M                  measure mode: click two points (repeat for more)
Backspace          remove the last measurement (measure mode)
                   white cross = where a click will land
C                  calibrate: click two points, type the real length
K                  check length (accuracy): click two points, type
                   the tape-measured length; not the calibration one
P                  room barrier: click a wall / floor / ceiling;
                   Gaussians on or outside it are cut (Backspace
                   removes the last barrier)
Esc                back to select mode

<b>Command console</b>
`                  show / hide the console
Ctrl + Enter       run the JSON        Esc  leave the text box
F1                 this help
F3                 hide / show the whole HUD (status, help, panels, console)
F10                back to the start menu (when opened from it)
F2                 cleaning panel: opacity threshold for this file
                   (hides haze; lower it if walls get holes) and
                   room barriers (thickness, surfaces) and
                   highlights of segmented objects (robot arm...)

Demo only, not a validated safety system.";

        /// <summary>Extra scale for high-resolution screens.</summary>
        [Range(0.75f, 2.5f)] public float uiScale = 1f;

        /// <summary>Show the help overlay at start.</summary>
        public bool showHelp;

        /// <summary>Show the cleaning panel (F2).</summary>
        public bool showCleaning;

        /// <summary>Upper end of the cleaning slider (opacity 0..this).</summary>
        [Range(0.05f, 1f)] public float cleaningSliderMax = 0.3f;

        /// <summary>Key that hides/shows the whole HUD (status box, help, F2 panel, command console).</summary>
        public KeyCode hideHudKey = KeyCode.F3;

        /// <summary>True while the HUD is hidden (read by CommandConsole). Reset when Play starts.</summary>
        public static bool HudHidden { get; private set; }

        // Statics survive between Play sessions when domain reload is off: start visible every time.
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
        private static void ResetStatics() => HudHidden = false;

        private static readonly Rect CleaningRect = new Rect(450, 10, 340, 440);

        private GUIStyle m_Style;
        private Rect m_HelpRect;
        // Slider value of the cleaning panel; -1 = take it from what is applied.
        private float m_CleanSlider = -1f;
        // Barrier thickness slider (fraction of the room diagonal); -1 = take it from the service.
        private float m_BarrierSlider = -1f;
        private float m_FpsSmoothed = 60f;

        private void Update()
        {
            // An F key is never typed text, so no InputGate check (works while the console has focus;
            // the console then releases its keyboard capture in its OnGUI).
            if (Input.GetKeyDown(hideHudKey)) HudHidden = !HudHidden;
            // F10: back to the start menu, only when the viewer was opened from it.
            if (Input.GetKeyDown(KeyCode.F10) && !string.IsNullOrEmpty(SceneLaunch.MenuScene) &&
                Application.CanStreamedLevelBeLoaded(SceneLaunch.MenuScene))
                UnityEngine.SceneManagement.SceneManager.LoadScene(SceneLaunch.MenuScene);
            if (HudHidden) { InputGate.SetPointerOver(PointerOwner, false); return; }
            if (Input.GetKeyDown(KeyCode.F1)) showHelp = !showHelp;
            if (Input.GetKeyDown(KeyCode.F2)) { showCleaning = !showCleaning; m_CleanSlider = -1f; m_BarrierSlider = -1f; }
            if (Time.unscaledDeltaTime > 0) m_FpsSmoothed = Mathf.Lerp(m_FpsSmoothed, 1f / Time.unscaledDeltaTime, 0.05f);

            var m = Input.mousePosition;
            var r = new Rect(m_HelpRect.x * uiScale, m_HelpRect.y * uiScale, m_HelpRect.width * uiScale, m_HelpRect.height * uiScale);
            var c = new Rect(CleaningRect.x * uiScale, CleaningRect.y * uiScale, CleaningRect.width * uiScale, CleaningRect.height * uiScale);
            var mp = new Vector2(m.x, Screen.height - m.y);
            InputGate.SetPointerOver(PointerOwner, (showHelp && r.Contains(mp)) || (showCleaning && c.Contains(mp)));
        }

        private void OnDisable() => InputGate.SetPointerOver(PointerOwner, false);

        private void OnGUI()
        {
            if (HudHidden) return;
            m_Style ??= new GUIStyle(GUI.skin.label) { richText = true, fontSize = 12, wordWrap = false };
            GUI.matrix = Matrix4x4.Scale(new Vector3(uiScale, uiScale, 1f));

            GUILayout.BeginArea(new Rect(10, 10, 360, 190), GUI.skin.box);
            DrawStatus();
            GUILayout.EndArea();

            if (showCleaning)
            {
                GUILayout.BeginArea(CleaningRect, GUI.skin.box);
                DrawCleaning();
                GUILayout.EndArea();
            }

            if (showHelp)
            {
                m_HelpRect = new Rect(10, 210, 430, 590);
                GUILayout.BeginArea(m_HelpRect, GUI.skin.box);
                GUILayout.Label(HelpText, m_Style);
                GUILayout.EndArea();
            }
        }

        // Slider + preview of how many Gaussians a threshold keeps; Apply reloads the renderer with a
        // filtered copy (ISplatCleaning). The source file is never changed.
        private void DrawCleaning()
        {
            GUILayout.Label("<b>Cleaning</b>  hide Gaussians below an opacity (F2 closes)", m_Style);
            if (!Services.TryGet<ISplatCleaning>(out var clean) || !clean.Available)
            {
                GUILayout.Label("<color=#ffd166>Not available yet: needs a loaded local .ply (opacities are read after loading).</color>", m_Style);
                return;
            }
            if (m_CleanSlider < 0f) m_CleanSlider = clean.MinOpacity;

            GUILayout.BeginHorizontal();
            if (GUILayout.Button("-", GUILayout.Width(24))) m_CleanSlider = Mathf.Max(0f, m_CleanSlider - 0.005f);
            m_CleanSlider = GUILayout.HorizontalSlider(m_CleanSlider, 0f, cleaningSliderMax, GUILayout.Width(200));
            if (GUILayout.Button("+", GUILayout.Width(24))) m_CleanSlider = Mathf.Min(cleaningSliderMax, m_CleanSlider + 0.005f);
            GUILayout.Label($"{m_CleanSlider:0.000}", m_Style);
            GUILayout.EndHorizontal();
            m_CleanSlider = Mathf.Round(m_CleanSlider * 1000f) / 1000f; // same precision as applied

            int total = clean.TotalCount, kept = clean.CountKept(m_CleanSlider);
            GUILayout.Label($"keeps {kept:N0} of {total:N0} ({100f * kept / Mathf.Max(1, total):0.0} %)", m_Style);
            int keptNow = clean.CountKept(clean.MinOpacity);
            GUILayout.Label($"shown now: {(clean.MinOpacity > 0f ? clean.MinOpacity.ToString("0.000") : "off")} ({keptNow:N0})", m_Style);

            GUILayout.BeginHorizontal();
            GUI.enabled = !clean.IsApplying && !Mathf.Approximately(m_CleanSlider, clean.MinOpacity);
            if (GUILayout.Button("Apply")) Apply(clean, m_CleanSlider);
            GUI.enabled = !clean.IsApplying && clean.MinOpacity > 0f;
            if (GUILayout.Button("Show all")) { m_CleanSlider = 0f; Apply(clean, 0f); }
            GUI.enabled = true;
            GUILayout.EndHorizontal();
            if (clean.IsApplying) GUILayout.Label("<color=#ffd166>applying (writing the copy, reloading)...</color>", m_Style);

            DrawHighlights(clean);
            DrawBarriers(clean);
        }

        // Segmented objects (ISceneHighlights): one switch per object; painting reloads the renderer.
        private void DrawHighlights(ISplatCleaning clean)
        {
            if (!Services.TryGet<ISceneHighlights>(out var hl)) return;
            if (!hl.Available)
            {
                if (hl.Status != null) { GUILayout.Space(6); GUILayout.Label($"<b>Highlights</b>  <color=#ffd166>{hl.Status}</color>", m_Style); }
                return;
            }
            GUILayout.Space(6);
            GUILayout.Label("<b>Highlights</b>  segmented objects (SAM 3)", m_Style);
            GUI.enabled = !clean.IsApplying;
            foreach (var o in hl.Objects)
            {
                GUILayout.BeginHorizontal();
                bool on = GUILayout.Toggle(o.Enabled, "", GUILayout.Width(18));
                GUILayout.Label($"<color=#{ColorUtility.ToHtmlStringRGB(o.Color)}>■</color> {o.DisplayName}  ({o.Count:N0} Gaussians, \"{o.Prompt}\")", m_Style);
                GUILayout.EndHorizontal();
                if (on != o.Enabled && !hl.SetEnabled(o.Id, on, out var msg)) AppLog.Warn("Highlights", msg);
            }
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("All on") && !hl.SetEnabled("all", true, out var m1)) AppLog.Warn("Highlights", m1);
            if (GUILayout.Button("All off") && !hl.SetEnabled("all", false, out var m2)) AppLog.Warn("Highlights", m2);
            GUILayout.EndHorizontal();
            GUI.enabled = true;
        }

        // Room barriers: count, thickness (re-cuts on Apply), surface visibility/opacity (live).
        private void DrawBarriers(ISplatCleaning clean)
        {
            if (!Services.TryGet<ISceneWalls>(out var walls)) return;
            GUILayout.Space(6);
            GUILayout.Label($"<b>Room barriers</b>  {walls.Count} (P + click a wall/floor/ceiling)", m_Style);
            // Master switch: off = safe spot with only the opacity threshold (barriers stay saved).
            GUI.enabled = !clean.IsApplying;
            bool on = GUILayout.Toggle(walls.Enabled, walls.Enabled ? " barriers ON  (untick = safe spot: threshold only)" : " barriers OFF (safe spot: threshold only)");
            GUI.enabled = true;
            if (on != walls.Enabled) walls.Enabled = on;
            if (!walls.Enabled) return;
            if (!walls.Ready) { GUILayout.Label("<color=#ffd166>reading the Gaussians for fitting...</color>", m_Style); return; }
            if (m_BarrierSlider < 0f) m_BarrierSlider = walls.BarrierFraction;

            GUILayout.BeginHorizontal();
            GUILayout.Label("thickness", m_Style, GUILayout.Width(62));
            m_BarrierSlider = GUILayout.HorizontalSlider(m_BarrierSlider, 0f, 0.03f, GUILayout.Width(150));
            m_BarrierSlider = Mathf.Round(m_BarrierSlider * 10000f) / 10000f;
            GUILayout.Label($"{100f * m_BarrierSlider:0.00} %", m_Style, GUILayout.Width(52));
            GUI.enabled = !clean.IsApplying && !Mathf.Approximately(m_BarrierSlider, walls.BarrierFraction);
            if (GUILayout.Button("Apply") && !walls.SetBarrierFraction(m_BarrierSlider, out var msg)) AppLog.Warn("Walls", msg);
            GUI.enabled = true;
            GUILayout.EndHorizontal();
            GUILayout.Label("(% of the room diagonal: Gaussians this close to a barrier, or beyond it, are cut)", m_Style);

            GUILayout.BeginHorizontal();
            walls.SurfacesVisible = GUILayout.Toggle(walls.SurfacesVisible, " surfaces", GUILayout.Width(80));
            GUILayout.Label("opacity", m_Style, GUILayout.Width(48));
            walls.SurfaceAlpha = GUILayout.HorizontalSlider(walls.SurfaceAlpha, 0f, 1f, GUILayout.Width(120));
            GUILayout.EndHorizontal();

            GUILayout.BeginHorizontal();
            GUI.enabled = walls.Count > 0 && !clean.IsApplying;
            if (GUILayout.Button("Remove last")) { walls.RemoveLast(out var m); AppLog.Info("Walls", m); }
            if (GUILayout.Button("Clear all")) { walls.Clear(); AppLog.Info("Walls", "All barriers removed."); }
            GUI.enabled = true;
            GUILayout.EndHorizontal();
        }

        private static void Apply(ISplatCleaning clean, float t)
        {
            if (!clean.TryApply(t, out var msg)) AppLog.Warn("Cleaning", msg);
        }

        private void DrawStatus()
        {
            string splat = "no splat host";
            if (Services.TryGet<ISplatScene>(out var scene))
            {
                if (scene.IsLoading) splat = "loading " + scene.SourcePath + " ...";
                else if (scene.UsingPlaceholder) splat = "placeholder room" + (string.IsNullOrEmpty(scene.LoadError) ? "" : " <color=#ffd166>(load failed)</color>");
                else splat = $"{scene.SplatCount:N0} splats" + (scene.CanPickSplats ? "" : " <color=#ffd166>(picking not ready)</color>");
            }
            GUILayout.Label("<b>Scene:</b> " + splat, m_Style);

            string scale = "<color=#ffd166>not set (scene units)</color>";
            if (Services.TryGet<ISceneScale>(out var s) && s.IsCalibrated)
                scale = $"1 unit = {s.MetersPerUnit:0.####} m";
            GUILayout.Label("<b>Scale:</b> " + scale, m_Style);

            int objects = Services.TryGet<IObjectRegistry>(out var reg) ? reg.All.Count : 0;
            int proxies = Services.TryGet<IProxyGeometry>(out var proxy) ? proxy.ColliderCount : 0;
            GUILayout.Label($"<b>Objects:</b> {objects}    <b>Proxy colliders:</b> {proxies}", m_Style);

            if (Services.TryGet<IMeasurementAssessment>(out var assess))
            {
                var sum = assess.Summarize();
                string acc = sum.count == 0 ? "none (K adds one)"
                    : sum.calibrated ? $"{sum.count}, mean error {sum.meanAbsErrorMeters * 100f:0.0} cm, worst {sum.maxAbsErrorMeters * 100f:0.0} cm"
                    : $"{sum.count} <color=#ffd166>(scale not set)</color>";
                GUILayout.Label("<b>Check lengths:</b> " + acc, m_Style);
            }

            if (Services.TryGet<ISplatCleaning>(out var clean) && clean.Available)
            {
                string c = clean.IsApplying ? "<color=#ffd166>applying...</color>"
                    : clean.MinOpacity > 0f ? $"opacity >= {clean.MinOpacity:0.000}" : "off";
                string b = Services.TryGet<ISceneWalls>(out var w) && w.Count > 0 ? (w.Enabled ? $", {w.Count} barrier(s)" : ", barriers off") : "";
                string h = "";
                if (Services.TryGet<ISceneHighlights>(out var hl) && hl.Available)
                {
                    int on = 0;
                    foreach (var o in hl.Objects) if (o.Enabled) on++;
                    h = $", highlights {on}/{hl.Objects.Count}";
                }
                GUILayout.Label($"<b>Cleaning:</b> {c}{b}{h}    F2 tune", m_Style);
            }

            string mode = Services.TryGet<ICameraNavigator>(out var nav) ? nav.Mode.ToString() : "-";
            GUILayout.Label($"<b>Camera:</b> {mode}", m_Style);
            GUILayout.Label($"{m_FpsSmoothed:0} fps    F1 help", m_Style);
        }
    }
}
