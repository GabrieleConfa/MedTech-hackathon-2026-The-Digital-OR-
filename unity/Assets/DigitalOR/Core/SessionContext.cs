// -----------------------------------------------------------------------------------------------
// SessionContext.cs  (module: Core)
//
// What:  Small conversational memory shared across modules: which object was referenced last,
//        and the last measurement summary.
// Why:   Commands accept "it" as a target (e.g. {"command":"highlight_object","args":{"target":"it"}}).
//        Commands record the object they acted on here, so "it" resolves to the last referenced
//        object, and keyboard shortcuts (F = focus) can use it too.
// Extend: add fields for more context (e.g. the last viewpoint). Keep it tiny.
// -----------------------------------------------------------------------------------------------
using UnityEngine;

namespace DigitalOR.Core
{
    /// <summary>Shared short-term context of the current session ("it", "that object").</summary>
    public static class SessionContext
    {
        /// <summary>Id of the registry object most recently targeted by a command or a click, or null.</summary>
        public static string LastReferencedObjectId { get; set; }

        /// <summary>Human-readable summary of the most recent measurement, or null.</summary>
        public static string LastMeasurementSummary { get; set; }

        /// <summary>Clears the context (start of a Play session, tests).</summary>
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
        public static void Reset()
        {
            LastReferencedObjectId = null;
            LastMeasurementSummary = null;
        }
    }
}
