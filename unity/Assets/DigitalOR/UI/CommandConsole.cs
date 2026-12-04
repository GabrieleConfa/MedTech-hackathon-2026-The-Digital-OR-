// -----------------------------------------------------------------------------------------------
// CommandConsole.cs  (module: UI)
//
// What:  In-game command console (right side): a text box for command JSON, example commands, the
//        structured results, the log and the exported command schema.
// Why:   Every feature is reachable through the versioned JSON command interface. The console
//        lets people run and test those commands during the demo, with exactly the JSON that the
//        socket or any future integration would send.
// How it connects: only Core. It calls ICommandExecutor.ExecuteJson and listens to LogMessage and
//        CommandsExecuted on the event bus (so commands from the socket show up here too). It
//        claims keyboard focus in InputGate while the text box is focused, so typing "w" does not
//        move the camera.
// Extend: add an entry to s_Examples (label + JSON).
//
// Uses IMGUI (OnGUI) on purpose: the project does not include uGUI or UI Toolkit runtime panels,
// and IMGUI needs no prefabs, canvases or event systems. Toggle the console with BackQuote (`).
// GOTCHA: IMGUI's y axis points down, Input.mousePosition's y axis points up; see IsMouseOver.
// -----------------------------------------------------------------------------------------------
using System.Collections.Generic;
using DigitalOR.Core;
using UnityEngine;

namespace DigitalOR.UI
{
    /// <summary>IMGUI console that runs command JSON and shows the results and the log.</summary>
    public sealed class CommandConsole : MonoBehaviour
    {
        private const string FieldName = "ui.command_json";
        private const string Owner = "ui.command_console";

        // (button label, command JSON). Every example is a valid schema-version-1 envelope.
        private static readonly (string label, string json)[] s_Examples =
        {
            ("list objects",          "{\"version\":1,\"command\":\"list_objects\"}"),
            ("where is the robot",    "{\"version\":1,\"commands\":[{\"command\":\"highlight_object\",\"args\":{\"target\":\"robot\"}},{\"command\":\"fly_to\",\"args\":{\"target\":\"robot\"}}]}"),
            ("robot info",            "{\"version\":1,\"command\":\"get_object_info\",\"args\":{\"target\":\"robot\"}}"),
            ("robot to table",        "{\"version\":1,\"command\":\"measure_distance\",\"args\":{\"from\":\"robot\",\"to\":\"patient_table\"}}"),
            ("robot to nearest",      "{\"version\":1,\"command\":\"measure_distance\",\"args\":{\"from\":\"robot\",\"to_nearest_surface\":true}}"),
            ("robot clearance",       "{\"version\":1,\"command\":\"show_clearance\",\"args\":{\"from\":\"robot\"}}"),
            ("scale: table 2.0 m",    "{\"version\":1,\"command\":\"set_scale\",\"args\":{\"object\":\"patient_table\",\"dimension\":\"length\",\"meters\":2.0}}"),
            ("save view 'overview'",  "{\"version\":1,\"command\":\"save_viewpoint\",\"args\":{\"name\":\"overview\"}}"),
            ("box proxies",           "{\"version\":1,\"command\":\"create_proxy_mesh\",\"args\":{\"mode\":\"boxes\"}}"),
            ("assess measurements",   "{\"version\":1,\"command\":\"assess_measurements\"}"),
            ("assess + export CSV",   "{\"version\":1,\"command\":\"assess_measurements\",\"args\":{\"export_csv\":true}}"),
            ("clear annotations",     "{\"version\":1,\"command\":\"clear_annotations\"}"),
        };

        /// <summary>Console width in pixels (before UI scale).</summary>
        public float width = 450f;

        /// <summary>Extra scale for high-resolution screens.</summary>
        [Range(0.75f, 2.5f)] public float uiScale = 1f;

        /// <summary>Maximum number of log lines kept.</summary>
        public int maxLogLines = 300;

        /// <summary>Whether the console is shown.</summary>
        public bool visible = true;

        private readonly List<(LogLevel level, string text)> m_Log = new();
        private string m_Input = "{\"version\":1,\"command\":\"list_objects\"}";
        private string m_Schema = "";
        private bool m_ShowSchema;
        private Vector2 m_LogScroll, m_SchemaScroll;
        private bool m_ScrollToEnd;
        private Rect m_PanelRect, m_SchemaRect;
        private GUIStyle m_LabelStyle, m_MonoStyle;

        private void OnEnable()
        {
            EventBus.Subscribe<LogMessage>(OnLog);
            EventBus.Subscribe<CommandsExecuted>(OnExecuted);
        }

        private void OnDisable()
        {
            EventBus.Unsubscribe<LogMessage>(OnLog);
            EventBus.Unsubscribe<CommandsExecuted>(OnExecuted);
            InputGate.SetKeyboardCapture(Owner, false);
            InputGate.SetPointerOver(Owner, false);
        }

        private void Update()
        {
            // Toggle only when no text field has focus (otherwise ` is a typed character).
            if (Input.GetKeyDown(KeyCode.BackQuote) && !InputGate.KeyboardCapturedByUI) visible = !visible;
            bool over = visible && !StatusHud.HudHidden && (IsMouseOver(m_PanelRect) || (m_ShowSchema && IsMouseOver(m_SchemaRect)));
            InputGate.SetPointerOver(Owner, over);
        }

        private void OnLog(LogMessage m)
        {
            m_Log.Add((m.level, $"[{m.source}] {m.text}"));
            if (m_Log.Count > maxLogLines) m_Log.RemoveRange(0, m_Log.Count - maxLogLines);
            m_ScrollToEnd = true;
        }

        // Command results are already logged by CommandHost (AppLog); only the optional "reply"
        // text of an envelope needs to be added here.
        private void OnExecuted(CommandsExecuted e)
        {
            if (!string.IsNullOrWhiteSpace(e.reply))
                OnLog(new LogMessage { level = LogLevel.Info, source = "Reply", text = e.reply });
        }

        private bool IsMouseOver(Rect guiRect)
        {
            // Convert the scaled GUI rect to screen pixels, then flip y (GUI y-down vs mouse y-up).
            var r = new Rect(guiRect.x * uiScale, guiRect.y * uiScale, guiRect.width * uiScale, guiRect.height * uiScale);
            var m = Input.mousePosition;
            return r.Contains(new Vector2(m.x, Screen.height - m.y));
        }

        private void OnGUI()
        {
            if (!visible || StatusHud.HudHidden) // F3 (StatusHud) hides the console too
            {
                InputGate.SetKeyboardCapture(Owner, false);
                return;
            }
            m_LabelStyle ??= new GUIStyle(GUI.skin.label) { wordWrap = true, richText = true, fontSize = 12 };
            m_MonoStyle ??= new GUIStyle(GUI.skin.textArea) { wordWrap = true, fontSize = 11 };

            GUI.matrix = Matrix4x4.Scale(new Vector3(uiScale, uiScale, 1f));
            float sw = Screen.width / uiScale, sh = Screen.height / uiScale;
            m_PanelRect = new Rect(sw - width - 10, 10, width, sh - 20);

            GUILayout.BeginArea(m_PanelRect, GUI.skin.box);
            DrawPanel();
            GUILayout.EndArea();

            if (m_ShowSchema)
            {
                m_SchemaRect = new Rect(10, 10, Mathf.Min(760, sw - width - 40), sh - 20);
                DrawSchemaWindow();
            }

            InputGate.SetKeyboardCapture(Owner, GUI.GetNameOfFocusedControl() == FieldName);
        }

        private void DrawPanel()
        {
            Services.TryGet<ICommandExecutor>(out var exec);
            GUILayout.Label($"<b>Command console</b>  (JSON schema v{(exec != null ? exec.SchemaVersion : 1)}; ` hides, F1 help)", m_LabelStyle);

            // Ctrl+Enter runs (plain Enter inserts a newline in the multi-line box); Escape drops
            // focus and gives the keyboard back to the camera.
            var e = Event.current;
            bool focused = GUI.GetNameOfFocusedControl() == FieldName;
            bool run = false;
            if (focused && e.type == EventType.KeyDown)
            {
                if ((e.keyCode == KeyCode.Return || e.keyCode == KeyCode.KeypadEnter) && (e.control || e.command)) { run = true; e.Use(); }
                else if (e.keyCode == KeyCode.Escape) { GUI.FocusControl(null); e.Use(); }
            }
            GUI.SetNextControlName(FieldName);
            m_Input = GUILayout.TextArea(m_Input ?? "", 4000, m_MonoStyle, GUILayout.Height(70));

            GUILayout.BeginHorizontal();
            GUI.enabled = exec != null;
            if (GUILayout.Button("Run (Ctrl+Enter)")) run = true;
            GUI.enabled = true;
            bool showSchema = GUILayout.Toggle(m_ShowSchema, "Schema", GUI.skin.button, GUILayout.Width(70));
            if (showSchema && !m_ShowSchema && exec != null) m_Schema = exec.GetSchemaJson();
            m_ShowSchema = showSchema;
            if (GUILayout.Button("Clear log", GUILayout.Width(80))) m_Log.Clear();
            GUILayout.EndHorizontal();

            if (exec == null) GUILayout.Label("<color=#ff6b6b>No command executor in the scene (CommandHost missing).</color>", m_LabelStyle);
            if (run && exec != null && !string.IsNullOrWhiteSpace(m_Input)) exec.ExecuteJson(m_Input, "console");

            // Examples: a click loads the JSON into the box and runs it.
            GUILayout.Label("Examples (click to load and run):");
            for (int i = 0; i < s_Examples.Length; i += 2)
            {
                GUILayout.BeginHorizontal();
                for (int j = i; j < Mathf.Min(i + 2, s_Examples.Length); j++)
                {
                    if (!GUILayout.Button(s_Examples[j].label)) continue;
                    m_Input = s_Examples[j].json;
                    exec?.ExecuteJson(m_Input, "console");
                }
                GUILayout.EndHorizontal();
            }

            // Log
            if (m_ScrollToEnd && e.type == EventType.Layout) { m_LogScroll.y = float.MaxValue; m_ScrollToEnd = false; }
            m_LogScroll = GUILayout.BeginScrollView(m_LogScroll, GUILayout.ExpandHeight(true));
            foreach (var (level, text) in m_Log)
            {
                string color = level == LogLevel.Error ? "#ff6b6b" : level == LogLevel.Warning ? "#ffd166" : "#e0e0e0";
                GUILayout.Label($"<color={color}>{Escape(text)}</color>", m_LabelStyle);
            }
            GUILayout.EndScrollView();
            GUILayout.Label("<i>Demo only, not a validated safety system. Distances are approximate.</i>", m_LabelStyle);
        }

        private void DrawSchemaWindow()
        {
            GUILayout.BeginArea(m_SchemaRect, GUI.skin.box);
            GUILayout.BeginHorizontal();
            GUILayout.Label("<b>Command schema (JSON)</b>", m_LabelStyle);
            if (GUILayout.Button("Close", GUILayout.Width(60))) m_ShowSchema = false;
            GUILayout.EndHorizontal();
            m_SchemaScroll = GUILayout.BeginScrollView(m_SchemaScroll);
            GUILayout.TextArea(m_Schema ?? "", m_MonoStyle);
            GUILayout.EndScrollView();
            GUILayout.EndArea();
        }

        // Rich text would interpret "<" in log text (e.g. "a<b") as a tag; break it with a zero-width space.
        private static string Escape(string s) => s?.Replace("<", "<​") ?? "";
    }
}
