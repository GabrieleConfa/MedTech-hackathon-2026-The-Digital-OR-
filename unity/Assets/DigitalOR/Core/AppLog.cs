// -----------------------------------------------------------------------------------------------
// AppLog.cs  (module: Core)
//
// What:  One-line helpers that write to the Unity console AND publish a LogMessage event, so the
//        in-game log panel (UI module) shows the same line.
// Why:   During a demo the Unity console is not visible; the in-game panel is. Using AppLog
//        everywhere keeps both in sync without modules knowing about the UI.
// Extend: nothing to do; call AppLog.Info("MyModule", "text").
// -----------------------------------------------------------------------------------------------
using System.Threading;
using UnityEngine;

namespace DigitalOR.Core
{
    /// <summary>Logging helpers that mirror messages to the Unity console and the in-game log panel.</summary>
    public static class AppLog
    {
        /// <summary>Logs an informational message.</summary>
        /// <param name="source">Short module tag.</param>
        /// <param name="text">Message.</param>
        public static void Info(string source, string text) => Write(LogLevel.Info, source, text);

        /// <summary>Logs a warning.</summary>
        /// <param name="source">Short module tag.</param>
        /// <param name="text">Message.</param>
        public static void Warn(string source, string text) => Write(LogLevel.Warning, source, text);

        /// <summary>Logs an error. Use for real failures only (it turns the Unity console red).</summary>
        /// <param name="source">Short module tag.</param>
        /// <param name="text">Message.</param>
        public static void Error(string source, string text) => Write(LogLevel.Error, source, text);

        private static void Write(LogLevel level, string source, string text)
        {
            var line = $"[{source}] {text}";
            switch (level)
            {
                case LogLevel.Warning: Debug.LogWarning(line); break;
                case LogLevel.Error: Debug.LogError(line); break;
                default: Debug.Log(line); break;
            }
            var msg = new LogMessage { level = level, source = source, text = text };
            // Debug.Log is thread-safe, the event bus and its subscribers (UI lists) are not:
            // from a worker thread, publish on the main thread instead.
            if (s_MainThreadId != -1 && Thread.CurrentThread.ManagedThreadId != s_MainThreadId)
                MainThreadDispatcher.Enqueue(() => EventBus.Publish(msg));
            else
                EventBus.Publish(msg);
        }

        // -1 = unknown (edit mode): everything is treated as the main thread.
        private static int s_MainThreadId = -1;

        // Runs on the main thread at the start of every Play session.
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
        private static void CaptureMainThread()
        {
            s_MainThreadId = Thread.CurrentThread.ManagedThreadId;
        }
    }
}
