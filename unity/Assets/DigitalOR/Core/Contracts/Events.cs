// -----------------------------------------------------------------------------------------------
// Events.cs  (module: Core / Contracts)
//
// What:  The event payload types published on the EventBus.
// Why:   Notifications ("scale changed", "commands ran", "log this") cross module boundaries, so
//        their types must live in Core where every module can see them.
// How it connects: publishers call EventBus.Publish(new X{...}); listeners Subscribe<X>(...).
//        The UI command console listens to LogMessage and CommandsExecuted.
// Extend: add a new sealed class here with public fields. Keep payloads small and immutable in
//        spirit (listeners must not modify them). Module-private events can live in the module.
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using UnityEngine;

namespace DigitalOR.Core
{
    /// <summary>Severity of a <see cref="LogMessage"/>.</summary>
    public enum LogLevel
    {
        /// <summary>Normal information.</summary>
        Info,
        /// <summary>Something unexpected but recoverable.</summary>
        Warning,
        /// <summary>Something failed.</summary>
        Error,
    }

    /// <summary>A line for the in-game log panel (also mirrored to the Unity console by <see cref="AppLog"/>).</summary>
    public sealed class LogMessage
    {
        /// <summary>Severity.</summary>
        public LogLevel level;
        /// <summary>Short source tag, e.g. "Splat", "Commands".</summary>
        public string source;
        /// <summary>The text.</summary>
        public string text;
    }

    /// <summary>Published after a JSON envelope was executed.</summary>
    public sealed class CommandsExecuted
    {
        /// <summary>Who sent the JSON ("console", "socket", "test", ...).</summary>
        public string origin;
        /// <summary>The JSON that was executed (after code-fence stripping).</summary>
        public string json;
        /// <summary>One result per command.</summary>
        public IReadOnlyList<CommandResult> results;
        /// <summary>Optional free-text "reply" from the envelope (an answer or a clarifying question), or null.</summary>
        public string reply;
    }

    /// <summary>Published when the scene scale factor changes.</summary>
    public sealed class ScaleChanged
    {
        /// <summary>New meters-per-unit factor.</summary>
        public float metersPerUnit;
        /// <summary>Whether the factor is calibrated.</summary>
        public bool calibrated;
        /// <summary>Where it came from.</summary>
        public string description;
    }

    /// <summary>Published when objects are added, updated or removed in the registry.</summary>
    public sealed class RegistryChanged
    {
        /// <summary>Short reason, e.g. "upsert robot", "load json".</summary>
        public string reason;
    }

    /// <summary>Published when the splat scene starts/finishes loading or switches to the placeholder.</summary>
    public sealed class SplatSceneChanged
    {
        /// <summary>Human-readable status, e.g. "loaded 1.2M splats".</summary>
        public string status;
    }

    /// <summary>Published when all annotations were cleared.</summary>
    public sealed class AnnotationsCleared { }

    /// <summary>Published when the user clicked a point in the scene (proxy raycast).</summary>
    public sealed class PointPicked
    {
        /// <summary>Hit point, world space, scene units.</summary>
        public Vector3 point;
        /// <summary>Registry id of the hit proxy, or null.</summary>
        public string objectId;
    }

    /// <summary>Published when a viewpoint is saved.</summary>
    public sealed class ViewpointSaved
    {
        /// <summary>Viewpoint name.</summary>
        public string name;
    }

    /// <summary>
    /// Published (on the main thread) when an external process sent command JSON, e.g. over the
    /// local socket. The Commands module executes it and calls <see cref="reply"/> with the result JSON.
    /// </summary>
    public sealed class ExternalCommandReceived
    {
        /// <summary>The command envelope JSON.</summary>
        public string json;
        /// <summary>Origin label for the log, e.g. "socket".</summary>
        public string origin;
        /// <summary>Callback that sends the serialized results back to the sender (may be null).</summary>
        public Action<string> reply;
    }
}
