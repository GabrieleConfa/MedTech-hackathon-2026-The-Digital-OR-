// -----------------------------------------------------------------------------------------------
// StartMenu.cs  (module: Launcher)
//
// What:  The first screen of the app. Drop a room video (or Browse / paste its path), type the
//        objects to find ("robotic arm, white box"), press Start: the Python pipeline
//        (digital-or/scripts/run_pipeline.py) runs frames -> COLMAP -> gsplat (in WSL2) ->
//        cleanup -> SAM 3 -> highlights, with live progress and Cancel. When the .ply is ready
//        the viewer scene opens with it (WASD, measurements, highlights, T gap sequence...).
//        "Previous results" reopens a finished run without computing anything.
// Why:   One app for the whole product: from a phone video to a navigable, measurable room.
// How it connects:
//   * PipelineRunner runs the script; NativeFileDrop / NativeFileDialog pick the video.
//   * Core.SceneLaunch hands the PLY, highlight set and metric flag to the viewer scene
//     (SplatSceneHost, SceneScale read it), then SceneManager loads viewerScene.
//   * Settings (repo, Python paths, WSL) are kept in PlayerPrefs ("dor.launcher.*").
// Extend: a folder picker for "existing reconstruction" in players (only a path field now).
// This is a demo, not a validated measurement or safety system.
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using DigitalOR.Core;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace DigitalOR.Launcher
{
    /// <summary>Start menu: choose a video and prompts, run the pipeline, open the result.</summary>
    public sealed class StartMenu : MonoBehaviour
    {
        /// <summary>Scene opened when a run is ready (must be in the build settings).</summary>
        public string viewerScene = "DigitalOR_Demo";

        /// <summary>Prompts shown the first time.</summary>
        [TextArea] public string defaultPrompts = "robotic arm, white box";

        /// <summary>Extra UI scale for high-resolution screens.</summary>
        [Range(0.75f, 2.5f)] public float uiScale = 1f;

        private static readonly string[] VideoExtensions = { "mp4", "mov", "m4v", "avi", "mkv" };
        private const string Pref = "dor.launcher.";

        // Inputs (persisted)
        private string m_Video = "";
        private string m_Prompts;
        private bool m_UseDataset;
        private string m_Dataset = "";
        private bool m_Aruco = true;
        private string m_ArucoCm = "15";
        private string m_Steps = "30000";
        private string m_SamFrames = "0";
        // Settings (persisted)
        private string m_Repo = "";
        private string m_Python = "";
        private string m_SamPython = "";
        private string m_WslDistro = "";
        private string m_WslPipelineDir = "";

        private bool m_ShowSettings;
        private bool m_BrowseRequested;   // the dialog opens in Update, not inside OnGUI
        private bool m_AutoOpenTried;     // open the finished run once, not every frame
        private PipelineRunner m_Runner;
        private string m_Message;
        private List<(string label, PipelineResult result)> m_Previous;
        private Vector2 m_LogScroll, m_PageScroll;
        private GUIStyle m_Title, m_Text, m_Drop, m_Mono, m_Small;

        private void Start()
        {
            LoadPrefs();
            NativeFileDrop.Install();
            RefreshPrevious();
        }

        private void OnDestroy()
        {
            NativeFileDrop.Uninstall();
            SavePrefs();
        }

        private void OnApplicationQuit() => m_Runner?.Abort(); // never leave a pipeline running in the background

        private void Update()
        {
            while (NativeFileDrop.TryDequeue(out var files))
            {
                var video = files.FirstOrDefault(IsVideo);
                if (video != null) { m_Video = video; m_UseDataset = false; m_Message = null; }
                else m_Message = $"Not a video: {Path.GetFileName(files[0])} (use {string.Join(", ", VideoExtensions)})";
            }
            if (m_BrowseRequested)
            {
                m_BrowseRequested = false;
                var picked = NativeFileDialog.OpenFile("Choose the room video", VideoExtensions);
                if (!string.IsNullOrEmpty(picked)) { m_Video = picked; m_Message = null; }
            }
            if (m_Runner == null) return;
            m_Runner.Poll();
            if (!m_AutoOpenTried && !m_Runner.Running && m_Runner.Result != null && !m_Runner.Result.dry_run)
            {
                m_AutoOpenTried = true;
                Open(m_Runner.Result);
            }
        }

        // ------------------------------------------------------------------ actions ---------------

        private void StartRun()
        {
            m_Message = Validate();
            if (m_Message != null) return;
            SavePrefs();
            var outDir = Path.Combine(m_Repo, "outputs", "runs");
            var stem = m_UseDataset ? new DirectoryInfo(m_Dataset).Name : Path.GetFileNameWithoutExtension(m_Video);
            var name = $"{Sanitize(stem)}_{DateTime.Now:yyyyMMdd_HHmmss}";
            // The prompts go to the script as a .txt file (the same input as on the command line).
            var promptsFile = Path.Combine(Application.temporaryCachePath, $"prompts_{name}.txt");
            File.WriteAllText(promptsFile, m_Prompts);

            var args = new List<string> { Path.Combine(m_Repo, "scripts", "run_pipeline.py") };
            if (m_UseDataset) args.AddRange(new[] { "--from-dataset", m_Dataset });
            else args.AddRange(new[] { "--video", m_Video, "--steps", m_Steps.Trim() });
            args.AddRange(new[] { "--prompts", promptsFile, "--out", outDir, "--name", name,
                                  "--sam-python", m_SamPython, "--sam-frames", m_SamFrames.Trim() });
            if (!m_UseDataset && m_Aruco) args.AddRange(new[] { "--aruco", m_ArucoCm.Trim() });
            if (!string.IsNullOrWhiteSpace(m_WslDistro)) args.AddRange(new[] { "--wsl-distro", m_WslDistro.Trim() });
            if (!string.IsNullOrWhiteSpace(m_WslPipelineDir)) args.AddRange(new[] { "--wsl-pipeline-dir", m_WslPipelineDir.Trim() });

            m_AutoOpenTried = false;
            m_Runner = new PipelineRunner();
            if (!m_Runner.Start(m_Python, m_Repo, args, Path.Combine(outDir, name)))
            {
                m_Message = m_Runner.Error;
                m_Runner = null;
            }
        }

        private string Validate()
        {
            if (!File.Exists(Path.Combine(m_Repo, "scripts", "run_pipeline.py")))
                return "Repository folder not found: open Settings and set the digital-or folder.";
            if (!File.Exists(m_Python)) return $"Python not found: {m_Python} (Settings)";
            if (string.IsNullOrWhiteSpace(m_Prompts) || m_Prompts.Trim().Length == 0) return "Write at least one object to find.";
            if (m_UseDataset)
            {
                if (!Directory.Exists(Path.Combine(m_Dataset, "sparse", "0"))) return "That folder is not a finished reconstruction (no sparse/0).";
            }
            else
            {
                if (!File.Exists(m_Video)) return "Choose a video first (drop it, Browse, or paste the path).";
                if (!IsVideo(m_Video)) return $"Not a video file ({string.Join(", ", VideoExtensions)}).";
                if (!int.TryParse(m_Steps.Trim(), out int steps) || steps < 1000) return "Training steps: a number of at least 1000.";
                if (m_Aruco && (!float.TryParse(m_ArucoCm.Trim(), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float cm) || cm <= 0f))
                    return "ArUco marker size: a positive number in cm (e.g. 15).";
            }
            if (!int.TryParse(m_SamFrames.Trim(), out int frames) || frames < 0) return "SAM 3 frames: 0 (all) or a positive number.";
            return null;
        }

        private void Open(PipelineResult r)
        {
            if (string.IsNullOrEmpty(r.ply) || !File.Exists(r.ply)) { m_Message = $"The result's .ply is missing: {r.ply}"; return; }
            if (!Application.CanStreamedLevelBeLoaded(viewerScene)) { m_Message = $"Scene '{viewerScene}' is not in the build settings."; return; }
            SceneLaunch.Set(r.ply, r.highlights, r.metric, SceneManager.GetActiveScene().name);
            SceneManager.LoadScene(viewerScene);
        }

        private void RefreshPrevious()
        {
            m_Previous = new List<(string, PipelineResult)>();
            var dir = Path.Combine(m_Repo ?? "", "outputs", "runs");
            if (!Directory.Exists(dir)) return;
            foreach (var d in new DirectoryInfo(dir).GetDirectories().OrderByDescending(x => x.LastWriteTimeUtc).Take(30))
            {
                var f = Path.Combine(d.FullName, "result.json");
                if (!File.Exists(f)) continue;
                try
                {
                    var r = JsonUtility.FromJson<PipelineResult>(File.ReadAllText(f));
                    if (r == null) continue;
                    // Paths may be relative (a copied viewer package): to the base folder, then the run folder.
                    r.ply = ResolveResultPath(r.ply, d.FullName);
                    r.highlights = ResolveResultPath(r.highlights, d.FullName);
                    if (r.dry_run || string.IsNullOrEmpty(r.ply) || !File.Exists(r.ply)) continue;
                    var objs = r.objects != null && r.objects.Length > 0 ? string.Join(", ", r.objects) : "no objects";
                    m_Previous.Add(($"{d.Name}   ({objs}{(r.metric ? ", meters" : "")})", r));
                }
                catch (Exception) { /* unreadable result: skip */ }
                if (m_Previous.Count >= 8) break;
            }
        }

        // ------------------------------------------------------------------ GUI -------------------

        private void OnGUI()
        {
            Styles();
            GUI.matrix = Matrix4x4.Scale(new Vector3(uiScale, uiScale, 1f));
            float w = Mathf.Min(820f, Screen.width / uiScale - 40f), h = Screen.height / uiScale - 40f;
            GUILayout.BeginArea(new Rect((Screen.width / uiScale - w) * 0.5f, 20f, w, h));
            m_PageScroll = GUILayout.BeginScrollView(m_PageScroll);
            GUILayout.Label("Digital OR", m_Title);
            GUILayout.Label("From a room video to a navigable, measurable 3D scene. Demo only, not a validated measurement or safety system.", m_Small);
            GUILayout.Space(10);
            if (m_Runner != null && (m_Runner.Running || m_Runner.Error != null || m_Runner.Result != null)) DrawRun(w);
            else DrawSetup(w);
            GUILayout.EndScrollView();
            GUILayout.EndArea();
        }

        private void DrawSetup(float w)
        {
            // 1. Video
            GUILayout.Label("<b>1. Room video</b>", m_Text);
            m_UseDataset = GUILayout.Toolbar(m_UseDataset ? 1 : 0, new[] { "New video (full pipeline)", "Existing reconstruction (SAM 3 only)" }) == 1;
            if (!m_UseDataset)
            {
                string dropText = string.IsNullOrEmpty(m_Video)
                    ? (NativeFileDrop.Installed ? "Drop a video file here (.mp4, .mov)" : "Choose a video with Browse (drag and drop works in the built Windows app)")
                    : Path.GetFileName(m_Video);
                GUILayout.Box(dropText, m_Drop, GUILayout.Height(90), GUILayout.ExpandWidth(true));
                GUILayout.BeginHorizontal();
                m_Video = GUILayout.TextField(m_Video ?? "", GUILayout.ExpandWidth(true));
                GUI.enabled = NativeFileDialog.Supported;
                if (GUILayout.Button("Browse...", GUILayout.Width(100))) m_BrowseRequested = true;
                GUI.enabled = true;
                GUILayout.EndHorizontal();
            }
            else
            {
                GUILayout.Label("A finished reconstruction folder (images/, sparse/0, results/ply), e.g. data/sala_final_v1 or a run's recon folder:", m_Small);
                m_Dataset = GUILayout.TextField(m_Dataset ?? "");
            }
            GUILayout.Space(10);

            // 2. Prompts
            GUILayout.Label("<b>2. Objects to find</b>  (comma separated; optional detection threshold, e.g. surgical table=0.3)", m_Text);
            m_Prompts = GUILayout.TextArea(m_Prompts ?? "", GUILayout.Height(54));
            GUILayout.Space(10);

            // 3. Options
            GUILayout.Label("<b>3. Options</b>", m_Text);
            GUILayout.BeginHorizontal();
            GUI.enabled = !m_UseDataset;
            m_Aruco = GUILayout.Toggle(m_Aruco, " ArUco markers in the room (scene in meters), side in cm:", GUILayout.Width(380));
            m_ArucoCm = GUILayout.TextField(m_ArucoCm, GUILayout.Width(50));
            GUILayout.Space(20);
            GUILayout.Label("Training steps", GUILayout.Width(95));
            m_Steps = GUILayout.TextField(m_Steps, GUILayout.Width(60));
            GUI.enabled = true;
            GUILayout.Space(20);
            GUILayout.Label("SAM 3 frames (0 = all)", GUILayout.Width(140));
            m_SamFrames = GUILayout.TextField(m_SamFrames, GUILayout.Width(45));
            GUILayout.EndHorizontal();
            if (!m_UseDataset && !m_Aruco) GUILayout.Label("<color=#ffd166>Without markers the scale is arbitrary: calibrate in the viewer (C) before measuring.</color>", m_Small);

            m_ShowSettings = GUILayout.Toggle(m_ShowSettings, " Settings (paths, WSL)");
            if (m_ShowSettings) DrawSettings();
            GUILayout.Space(12);

            if (m_Message != null) GUILayout.Label($"<color=#ff7b7b>{m_Message}</color>", m_Text);
            if (GUILayout.Button(m_UseDataset ? "Start (cleanup + SAM 3 + highlights)" : "Start the pipeline (about an hour with training)", GUILayout.Height(40)))
                StartRun();

            GUILayout.Space(16);
            GUILayout.BeginHorizontal();
            GUILayout.Label("<b>Previous results</b>", m_Text);
            if (GUILayout.Button("Refresh", GUILayout.Width(80))) RefreshPrevious();
            GUILayout.EndHorizontal();
            if (m_Previous == null || m_Previous.Count == 0) GUILayout.Label("none yet (outputs/runs)", m_Small);
            else foreach (var (label, result) in m_Previous)
                if (GUILayout.Button(label, GUILayout.Height(26))) Open(result);
        }

        private void DrawSettings()
        {
            GUILayout.BeginVertical(GUI.skin.box);
            m_Repo = Field("digital-or repository folder", m_Repo);
            m_Python = Field("Python of the repo (.venv)", m_Python);
            m_SamPython = Field("Python for SAM 3 (torch + transformers)", m_SamPython);
            m_WslDistro = Field("WSL distribution (empty = default)", m_WslDistro);
            m_WslPipelineDir = Field("virtual_or_pipeline inside WSL (empty = this repo via /mnt)", m_WslPipelineDir);
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("Detect paths", GUILayout.Width(120))) { SetDefaultPaths(force: true); RefreshPrevious(); }
            GUILayout.Label("The GPU part (COLMAP, gsplat) runs in WSL2: see docs/PIPELINE.md for the one-time setup.", m_Small);
            GUILayout.EndHorizontal();
            GUILayout.EndVertical();
        }

        private string Field(string label, string value)
        {
            GUILayout.BeginHorizontal();
            GUILayout.Label(label, GUILayout.Width(330));
            value = GUILayout.TextField(value ?? "");
            GUILayout.EndHorizontal();
            return value;
        }

        private void DrawRun(float w)
        {
            var r = m_Runner;
            float elapsed = Time.realtimeSinceStartup - r.StartedAt;
            GUILayout.Label($"<b>{(r.Running ? "Running" : r.Result != null ? "Finished" : r.Cancelled ? "Cancelled" : "Failed")}</b>   " +
                            $"{TimeSpan.FromSeconds(elapsed):hh\\:mm\\:ss}", m_Text);
            GUILayout.Label($"Stage: <b>{r.Stage}</b>  {r.StageMessage}", m_Text);
            var bar = GUILayoutUtility.GetRect(w - 30f, 18f);
            GUI.Box(bar, GUIContent.none);
            GUI.Box(new Rect(bar.x, bar.y, bar.width * r.Progress01, bar.height), GUIContent.none, m_Drop);
            GUILayout.Space(6);

            m_LogScroll = GUILayout.BeginScrollView(m_LogScroll, GUI.skin.box, GUILayout.Height(320));
            var log = r.Log;
            for (int i = Mathf.Max(0, log.Count - 150); i < log.Count; i++) GUILayout.Label(log[i], m_Mono);
            GUILayout.EndScrollView();
            if (r.Running) m_LogScroll.y = float.MaxValue; // follow the newest line

            if (r.Error != null) GUILayout.Label($"<color=#ff7b7b>{r.Error}</color>", m_Text);
            if (m_Message != null) GUILayout.Label($"<color=#ff7b7b>{m_Message}</color>", m_Text);
            if (r.Result != null && r.Result.not_found != null && r.Result.not_found.Length > 0)
                GUILayout.Label($"<color=#ffd166>Not found: {string.Join(", ", r.Result.not_found)}</color>", m_Text);
            GUILayout.BeginHorizontal();
            if (r.Running)
            {
                if (GUILayout.Button("Cancel", GUILayout.Height(32))) r.Cancel();
            }
            else
            {
                if (r.Result != null && !r.Result.dry_run && GUILayout.Button("Open the scene", GUILayout.Height(32))) Open(r.Result);
                if (GUILayout.Button("Back", GUILayout.Height(32))) { m_Runner = null; m_Message = null; RefreshPrevious(); }
            }
            GUILayout.EndHorizontal();
            if (!string.IsNullOrEmpty(r.RunDir)) GUILayout.Label($"Run folder and full log: {r.RunDir}", m_Small);
        }

        private void Styles()
        {
            if (m_Title != null) return;
            m_Title = new GUIStyle(GUI.skin.label) { fontSize = 28, fontStyle = FontStyle.Bold };
            m_Text = new GUIStyle(GUI.skin.label) { fontSize = 14, richText = true, wordWrap = true };
            m_Small = new GUIStyle(GUI.skin.label) { fontSize = 12, richText = true, wordWrap = true };
            m_Mono = new GUIStyle(GUI.skin.label) { fontSize = 11, wordWrap = false, richText = false };
            m_Drop = new GUIStyle(GUI.skin.box) { fontSize = 16, alignment = TextAnchor.MiddleCenter, wordWrap = true };
        }

        // ------------------------------------------------------------------ settings --------------

        private void LoadPrefs()
        {
            m_Video = PlayerPrefs.GetString(Pref + "video", "");
            m_Prompts = PlayerPrefs.GetString(Pref + "prompts", defaultPrompts);
            m_UseDataset = PlayerPrefs.GetInt(Pref + "useDataset", 0) == 1;
            m_Dataset = PlayerPrefs.GetString(Pref + "dataset", "");
            m_Aruco = PlayerPrefs.GetInt(Pref + "aruco", 1) == 1;
            m_ArucoCm = PlayerPrefs.GetString(Pref + "arucoCm", "15");
            m_Steps = PlayerPrefs.GetString(Pref + "steps", "30000");
            m_SamFrames = PlayerPrefs.GetString(Pref + "samFrames", "0");
            m_Repo = PlayerPrefs.GetString(Pref + "repo", "");
            m_Python = PlayerPrefs.GetString(Pref + "python", "");
            m_SamPython = PlayerPrefs.GetString(Pref + "samPython", "");
            m_WslDistro = PlayerPrefs.GetString(Pref + "wslDistro", "");
            m_WslPipelineDir = PlayerPrefs.GetString(Pref + "wslPipelineDir", "");
            SetDefaultPaths(force: false);
        }

        private void SavePrefs()
        {
            PlayerPrefs.SetString(Pref + "video", m_Video ?? "");
            PlayerPrefs.SetString(Pref + "prompts", m_Prompts ?? "");
            PlayerPrefs.SetInt(Pref + "useDataset", m_UseDataset ? 1 : 0);
            PlayerPrefs.SetString(Pref + "dataset", m_Dataset ?? "");
            PlayerPrefs.SetInt(Pref + "aruco", m_Aruco ? 1 : 0);
            PlayerPrefs.SetString(Pref + "arucoCm", m_ArucoCm ?? "15");
            PlayerPrefs.SetString(Pref + "steps", m_Steps ?? "30000");
            PlayerPrefs.SetString(Pref + "samFrames", m_SamFrames ?? "0");
            PlayerPrefs.SetString(Pref + "repo", m_Repo ?? "");
            PlayerPrefs.SetString(Pref + "python", m_Python ?? "");
            PlayerPrefs.SetString(Pref + "samPython", m_SamPython ?? "");
            PlayerPrefs.SetString(Pref + "wslDistro", m_WslDistro ?? "");
            PlayerPrefs.SetString(Pref + "wslPipelineDir", m_WslPipelineDir ?? "");
            PlayerPrefs.Save();
        }

        // Repo: the folder above the Unity project (unity/ lives inside digital-or), or a sibling
        // "digital-or" folder; Python: the repo's .venv; SAM 3: .venv-sam if present.
        private void SetDefaultPaths(bool force)
        {
            if (force || !File.Exists(Path.Combine(m_Repo ?? "", "scripts", "run_pipeline.py"))) m_Repo = GuessRepo() ?? m_Repo;
            bool win = Application.platform == RuntimePlatform.WindowsEditor || Application.platform == RuntimePlatform.WindowsPlayer;
            string Venv(string name) => win ? Path.Combine(m_Repo, name, "Scripts", "python.exe") : Path.Combine(m_Repo, name, "bin", "python");
            if (force || string.IsNullOrWhiteSpace(m_Python) || !File.Exists(m_Python)) m_Python = Venv(".venv");
            if (force || string.IsNullOrWhiteSpace(m_SamPython) || !File.Exists(m_SamPython))
                m_SamPython = File.Exists(Venv(".venv-sam")) ? Venv(".venv-sam") : m_Python;
        }

        private static string GuessRepo()
        {
            // 1. DIGITAL_OR_REPO, for a build kept outside the repository clone.
            var env = Environment.GetEnvironmentVariable("DIGITAL_OR_REPO");
            if (!string.IsNullOrWhiteSpace(env) && File.Exists(Path.Combine(env, "scripts", "run_pipeline.py"))) return Path.GetFullPath(env);
            // 2. Walk up from the app (works when the build or the project sits inside the clone).
            // Editor: dataPath = <project>/Assets; player: <build>/<app>_Data. Walk up from there.
            for (var d = new DirectoryInfo(Path.GetFullPath(Path.Combine(Application.dataPath, ".."))); d != null; d = d.Parent)
            {
                foreach (var c in new[] { d.FullName, Path.Combine(d.FullName, "digital-or") })
                    if (File.Exists(Path.Combine(c, "scripts", "run_pipeline.py"))) return c;
            }
            // 3. A viewer-only package (no repository): the first folder above the app with outputs/runs.
            for (var d = new DirectoryInfo(Path.GetFullPath(Path.Combine(Application.dataPath, ".."))); d != null; d = d.Parent)
                if (Directory.Exists(Path.Combine(d.FullName, "outputs", "runs"))) return d.FullName;
            return null;
        }

        // result.json from the pipeline holds absolute paths; a copied package can hold paths
        // relative to its base folder (the one with outputs/) or to the run folder.
        private string ResolveResultPath(string path, string runDir)
        {
            if (string.IsNullOrEmpty(path) || Path.IsPathRooted(path)) return path;
            foreach (var root in new[] { m_Repo, runDir })
            {
                if (string.IsNullOrEmpty(root)) continue;
                var full = Path.GetFullPath(Path.Combine(root, path));
                if (File.Exists(full) || Directory.Exists(full)) return full;
            }
            return path;
        }

        private static bool IsVideo(string path) =>
            !string.IsNullOrEmpty(path) && VideoExtensions.Contains(Path.GetExtension(path).TrimStart('.').ToLowerInvariant());

        private static string Sanitize(string s)
        {
            var chars = s.Select(c => char.IsLetterOrDigit(c) || c == '-' || c == '_' ? c : '_').ToArray();
            var r = new string(chars).Trim('_');
            return r.Length == 0 ? "run" : r;
        }
    }
}
