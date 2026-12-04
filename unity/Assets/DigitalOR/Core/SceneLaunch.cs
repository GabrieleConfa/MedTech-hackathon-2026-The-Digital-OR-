// -----------------------------------------------------------------------------------------------
// SceneLaunch.cs  (module: Core)
//
// What:  The hand-over from the start menu to the viewer scene: which .ply to load, which
//        highlight set belongs to it, and whether the scene is in meters.
// Why:   The start menu runs the Python pipeline and then loads the viewer scene. The viewer's
//        config assets (SplatConfig, MeasurementConfig) must not be overwritten by a run (in the
//        Editor a change at runtime would be saved into the asset), so the viewer reads this
//        override instead when it is set.
// How it connects: written by Launcher.StartMenu before SceneManager.LoadScene; read once in
//        SplatSceneHost.Awake (source + highlights) and SceneScale.Awake (metric scale).
//        Reset at the start of every Play session.
// Extend: more per-run settings (e.g. a start viewpoint) as further fields.
// -----------------------------------------------------------------------------------------------
using UnityEngine;

namespace DigitalOR.Core
{
    /// <summary>Per-run override of the viewer's splat, highlights and scale (set by the start menu).</summary>
    public static class SceneLaunch
    {
        /// <summary>True when the start menu chose a run; the viewer then ignores its config paths.</summary>
        public static bool HasOverride { get; private set; }

        /// <summary>Absolute path of the .ply to load.</summary>
        public static string PlyPath { get; private set; }

        /// <summary>Highlight set folder (highlights.json + labels), or null for none.</summary>
        public static string HighlightsPath { get; private set; }

        /// <summary>True when the reconstruction is in meters (ArUco markers): start calibrated, 1 m per unit.</summary>
        public static bool Metric { get; private set; }

        /// <summary>Name of the start menu scene (for "back to menu"); null when the viewer was opened directly.</summary>
        public static string MenuScene { get; private set; }

        /// <summary>Sets the override for the next viewer scene load.</summary>
        /// <param name="plyPath">Absolute .ply path.</param>
        /// <param name="highlightsPath">Highlight set folder, or null.</param>
        /// <param name="metric">Scene in meters.</param>
        /// <param name="menuScene">Scene to return to (F10), or null.</param>
        public static void Set(string plyPath, string highlightsPath, bool metric, string menuScene)
        {
            PlyPath = plyPath;
            HighlightsPath = string.IsNullOrWhiteSpace(highlightsPath) ? null : highlightsPath;
            Metric = metric;
            MenuScene = menuScene;
            HasOverride = !string.IsNullOrWhiteSpace(plyPath);
        }

        /// <summary>Clears the override (start of a Play session, tests).</summary>
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
        public static void Reset()
        {
            HasOverride = false;
            PlyPath = HighlightsPath = MenuScene = null;
            Metric = false;
        }
    }
}
