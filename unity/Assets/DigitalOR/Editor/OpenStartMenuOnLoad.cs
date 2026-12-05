// -----------------------------------------------------------------------------------------------
// OpenStartMenuOnLoad.cs  (module: Editor)
//
// What:  When the project opens with an empty, untitled scene (first open of a fresh clone: the
//        last opened scene is remembered in Library/, which is not in git), opens
//        Assets/DigitalOR/Scenes/StartMenu.unity, so pressing Play shows the start menu.
// Why:   Without it a new user presses Play on an empty scene and sees nothing.
// How it connects: Editor only; runs once per Editor session (SessionState), never replaces a
//        saved or modified scene, never during Play mode.
// Extend: nothing planned.
// -----------------------------------------------------------------------------------------------
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;

namespace DigitalOR.EditorTools
{
    /// <summary>Opens the start menu scene when the Editor starts on an empty untitled scene.</summary>
    [InitializeOnLoad]
    internal static class OpenStartMenuOnLoad
    {
        private const string SessionKey = "DigitalOR.OpenStartMenuOnLoad.Done";

        static OpenStartMenuOnLoad()
        {
            // delayCall: the scene manager is not ready inside the static constructor at startup.
            EditorApplication.delayCall += TryOpen;
        }

        private static void TryOpen()
        {
            // Only the first time per Editor session (domain reloads would call this again).
            if (SessionState.GetBool(SessionKey, false)) return;
            SessionState.SetBool(SessionKey, true);
            if (EditorApplication.isPlayingOrWillChangePlaymode) return;

            var active = EditorSceneManager.GetActiveScene();
            bool emptyUntitled = EditorSceneManager.sceneCount == 1 && string.IsNullOrEmpty(active.path) && !active.isDirty;
            if (!emptyUntitled || !File.Exists(DemoSceneBuilder.StartMenuPath)) return;
            EditorSceneManager.OpenScene(DemoSceneBuilder.StartMenuPath, OpenSceneMode.Single);
        }
    }
}
