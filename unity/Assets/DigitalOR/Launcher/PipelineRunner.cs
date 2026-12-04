// -----------------------------------------------------------------------------------------------
// PipelineRunner.cs  (module: Launcher)
//
// What:  Starts digital-or/scripts/run_pipeline.py as a child process, collects its output
//        (stdout + stderr) on background threads, and turns the protocol lines into state the
//        start menu can draw: current stage, progress, log tail, final result or error.
// Why:   The whole pipeline (frames, COLMAP, gsplat in WSL2, cleanup, SAM 3) runs for about an
//        hour; Unity must stay responsive, show what is happening, and be able to cancel.
// How it connects: used by StartMenu. Protocol (see run_pipeline.py): "@@PROGRESS {json}",
//        "@@RESULT {json}", "@@ERROR {json}"; other lines are log text. Cancel = create
//        <run>/CANCEL (the script stops its stage, also inside WSL), then kill the process tree
//        if it has not exited after CancelGraceSeconds.
// Extend: a progress estimate per stage from the log (e.g. the training step counter).
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using UnityEngine;

namespace DigitalOR.Launcher
{
    /// <summary>Final result of a run, as written to result.json.</summary>
    [Serializable]
    public sealed class PipelineResult
    {
        /// <summary>Run folder.</summary>
        public string run_dir;
        /// <summary>Cleaned .ply to load.</summary>
        public string ply;
        /// <summary>Highlight set folder, or null when no object was found.</summary>
        public string highlights;
        /// <summary>True when the scene is in meters (ArUco markers).</summary>
        public bool metric;
        /// <summary>Ids of the objects found.</summary>
        public string[] objects;
        /// <summary>Ids of the prompts SAM 3 did not find.</summary>
        public string[] not_found;
        /// <summary>Run time in minutes.</summary>
        public float minutes;
        /// <summary>True for a dry run (nothing was computed).</summary>
        public bool dry_run;
    }

    /// <summary>One run of the Python pipeline as a child process.</summary>
    public sealed class PipelineRunner
    {
        [Serializable] private sealed class ProgressDto { public string stage; public int index; public int total; public string message; }
        [Serializable] private sealed class ErrorDto { public string message; public bool cancelled; }

        private const int MaxLogLines = 400;
        private const float CancelGraceSeconds = 30f;

        private readonly ConcurrentQueue<string> m_Incoming = new();
        private readonly List<string> m_Log = new();
        private Process m_Process;
        private float m_CancelAt = -1f;

        /// <summary>Run folder (CANCEL goes here).</summary>
        public string RunDir { get; private set; }
        /// <summary>True from Start until the process has exited and its output is read.</summary>
        public bool Running { get; private set; }
        /// <summary>Current stage name (reconstruction, copy, cleanup, segmentation, highlights, done).</summary>
        public string Stage { get; private set; } = "starting";
        /// <summary>Message of the current stage.</summary>
        public string StageMessage { get; private set; } = "starting Python...";
        /// <summary>Stage index / total, 0..1.</summary>
        public float Progress01 { get; private set; }
        /// <summary>Result when the run succeeded.</summary>
        public PipelineResult Result { get; private set; }
        /// <summary>Error message when the run failed or was cancelled.</summary>
        public string Error { get; private set; }
        /// <summary>True when the run ended because of Cancel.</summary>
        public bool Cancelled { get; private set; }
        /// <summary>Recent log lines (oldest first).</summary>
        public IReadOnlyList<string> Log => m_Log;
        /// <summary>Realtime when the run started.</summary>
        public float StartedAt { get; private set; }

        /// <summary>Starts the script. Returns false (with Error set) if the process cannot start.</summary>
        /// <param name="python">Python executable (the repo's venv).</param>
        /// <param name="workingDir">Repo root.</param>
        /// <param name="arguments">Script path and its arguments, unquoted (quoted here).</param>
        /// <param name="runDir">The run folder the script will create (it receives --out/--name).</param>
        public bool Start(string python, string workingDir, IReadOnlyList<string> arguments, string runDir)
        {
            RunDir = runDir;
            StartedAt = Time.realtimeSinceStartup;
            var psi = new ProcessStartInfo
            {
                FileName = python,
                Arguments = JoinArguments(arguments),
                WorkingDirectory = workingDir,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8,
            };
            // Unbuffered, UTF-8 output: lines arrive as they are printed, accents survive.
            psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
            psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
            try
            {
                m_Process = new Process { StartInfo = psi, EnableRaisingEvents = true };
                m_Process.OutputDataReceived += (_, e) => { if (e.Data != null) m_Incoming.Enqueue(e.Data); };
                m_Process.ErrorDataReceived += (_, e) => { if (e.Data != null) m_Incoming.Enqueue(e.Data); };
                if (!m_Process.Start()) { Error = "the Python process did not start"; return false; }
                m_Process.BeginOutputReadLine();
                m_Process.BeginErrorReadLine();
            }
            catch (Exception e)
            {
                Error = $"cannot start '{python}': {e.Message} (check the Python path in Settings)";
                return false;
            }
            Running = true;
            AddLog($"$ {python} {psi.Arguments}");
            return true;
        }

        /// <summary>Main thread, every frame: reads new output, updates the state, enforces cancel.</summary>
        public void Poll()
        {
            while (m_Incoming.TryDequeue(out var line)) Handle(line);
            if (!Running) return;
            if (m_CancelAt > 0f && Time.realtimeSinceStartup > m_CancelAt && !HasExited()) KillTree();
            if (HasExited() && m_Incoming.IsEmpty)
            {
                // Exited: the async readers may still deliver their last lines for a moment.
                m_Process.WaitForExit();
                while (m_Incoming.TryDequeue(out var last)) Handle(last);
                Running = false;
                if (Result == null && Error == null)
                    Error = Cancelled ? "cancelled" : $"the pipeline stopped without a result (exit code {SafeExitCode()}); see the log";
            }
        }

        /// <summary>Asks the script to stop (CANCEL file); kills the process tree after a grace period.</summary>
        public void Cancel()
        {
            if (!Running) return;
            Cancelled = true;
            try
            {
                if (!string.IsNullOrEmpty(RunDir) && Directory.Exists(RunDir))
                    File.WriteAllText(Path.Combine(RunDir, "CANCEL"), "cancelled from the Unity start menu");
                else KillTree(); // the script has not created its folder yet
            }
            catch (Exception e) { AddLog("cancel: " + e.Message); KillTree(); }
            m_CancelAt = Time.realtimeSinceStartup + CancelGraceSeconds;
            AddLog("cancel requested: waiting for the current stage to stop...");
        }

        /// <summary>Kills the process tree now (application quit).</summary>
        public void Abort()
        {
            if (Running && !HasExited()) { Cancel(); KillTree(); }
        }

        private void Handle(string line)
        {
            if (line.StartsWith("@@PROGRESS ", StringComparison.Ordinal))
            {
                var p = Parse<ProgressDto>(line.Substring(11));
                if (p != null)
                {
                    Stage = p.stage;
                    StageMessage = p.message;
                    Progress01 = p.total > 0 ? Mathf.Clamp01((float)p.index / p.total) : 0f;
                    AddLog($"== {p.stage}: {p.message}");
                }
                return;
            }
            if (line.StartsWith("@@RESULT ", StringComparison.Ordinal))
            {
                Result = Parse<PipelineResult>(line.Substring(9));
                if (Result == null) Error = "could not read the result line";
                return;
            }
            if (line.StartsWith("@@ERROR ", StringComparison.Ordinal))
            {
                var e = Parse<ErrorDto>(line.Substring(8));
                Error = e?.message ?? line;
                if (e != null && e.cancelled) Cancelled = true;
                AddLog("ERROR: " + Error);
                return;
            }
            AddLog(line);
        }

        private void AddLog(string line)
        {
            m_Log.Add(line);
            if (m_Log.Count > MaxLogLines) m_Log.RemoveRange(0, m_Log.Count - MaxLogLines);
        }

        private static T Parse<T>(string json) where T : class
        {
            try { return JsonUtility.FromJson<T>(json); }
            catch (Exception) { return null; }
        }

        private bool HasExited()
        {
            try { return m_Process == null || m_Process.HasExited; }
            catch (InvalidOperationException) { return true; }
        }

        private string SafeExitCode()
        {
            try { return m_Process.ExitCode.ToString(); }
            catch (Exception) { return "?"; }
        }

        // Process.Kill(true) (whole tree) is not in .NET Standard 2.1, so use the OS tools.
        private void KillTree()
        {
            if (m_Process == null || HasExited()) return;
            try
            {
                if (Application.platform == RuntimePlatform.WindowsPlayer || Application.platform == RuntimePlatform.WindowsEditor)
                {
                    using var k = Process.Start(new ProcessStartInfo("taskkill", $"/T /F /PID {m_Process.Id}") { CreateNoWindow = true, UseShellExecute = false });
                    k?.WaitForExit(5000);
                }
                else m_Process.Kill();
                AddLog("process tree stopped");
            }
            catch (Exception e) { AddLog("could not stop the process: " + e.Message); }
        }

        /// <summary>Quotes arguments the way the Windows C runtime (and Mono on Linux) splits them.</summary>
        public static string JoinArguments(IReadOnlyList<string> args)
        {
            var sb = new StringBuilder();
            foreach (var a in args)
            {
                if (sb.Length > 0) sb.Append(' ');
                if (a.Length > 0 && a.IndexOfAny(new[] { ' ', '\t', '"' }) < 0) { sb.Append(a); continue; }
                sb.Append('"');
                int backslashes = 0;
                foreach (char c in a)
                {
                    if (c == '\\') { backslashes++; continue; }
                    if (c == '"') { sb.Append('\\', backslashes * 2 + 1); sb.Append('"'); backslashes = 0; continue; }
                    sb.Append('\\', backslashes); backslashes = 0; sb.Append(c);
                }
                sb.Append('\\', backslashes * 2); // backslashes before the closing quote are doubled
                sb.Append('"');
            }
            return sb.ToString();
        }
    }
}
