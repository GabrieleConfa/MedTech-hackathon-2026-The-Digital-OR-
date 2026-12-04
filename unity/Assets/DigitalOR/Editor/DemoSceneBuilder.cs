// -----------------------------------------------------------------------------------------------
// DemoSceneBuilder.cs  (module: Editor, editor-only)
//
// What:  Menu items that (re)create the config assets and the end-to-end demo scene
//        (Assets/DigitalOR/Scenes/DigitalOR_Demo.unity) with every module wired in.
// Why:   Building the scene from code is reproducible and reviewable, avoids hand-edited scene
//        YAML, and documents exactly which components the app needs. Re-run it after adding a
//        module to get a fresh, correctly wired scene.
// How it connects: this is a composition layer, so (unlike runtime modules) it references
//        several module assemblies. It only creates objects and assigns config assets; it
//        contains no runtime behavior.
// Extend: when you add a module, add its component(s) in BuildScene() and its config asset in
//        EnsureConfigs(). See docs/HOW_TO_ADD_A_MODULE.md.
// -----------------------------------------------------------------------------------------------
using System.IO;
using DigitalOR.Commands;
using DigitalOR.Launcher;
using DigitalOR.Measurement;
using DigitalOR.Navigation;
using DigitalOR.Registry;
using DigitalOR.Splat;
using DigitalOR.UI;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

namespace DigitalOR.EditorTools
{
    /// <summary>Editor menu commands that build the demo scene and its configuration assets.</summary>
    public static class DemoSceneBuilder
    {
        /// <summary>Folder for configuration ScriptableObjects.</summary>
        public const string ConfigFolder = "Assets/DigitalOR/Config";

        /// <summary>Path of the generated demo scene.</summary>
        public const string ScenePath = "Assets/DigitalOR/Scenes/DigitalOR_Demo.unity";

        /// <summary>Creates any missing config assets under <see cref="ConfigFolder"/>.</summary>
        [MenuItem("Digital OR/Create Missing Config Assets")]
        public static void EnsureConfigs()
        {
            EnsureFolder(ConfigFolder);
            LoadOrCreate<SplatConfig>("SplatConfig");
            LoadOrCreate<NavigationConfig>("NavigationConfig");
            LoadOrCreate<MeasurementConfig>("MeasurementConfig");
            LoadOrCreate<RegistryConfig>("RegistryConfig");
            AssetDatabase.SaveAssets();
        }

        /// <summary>
        /// Creates (or overwrites) the demo scene with all modules wired, saves it and adds it to
        /// the build settings. Asks before discarding unsaved changes in the open scene.
        /// </summary>
        [MenuItem("Digital OR/Build Demo Scene")]
        public static void BuildSceneInteractive()
        {
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
            BuildScene();
        }

        /// <summary>Non-interactive variant (used from scripts / batch mode). Discards unsaved scene changes.</summary>
        /// <returns>The path of the saved scene.</returns>
        public static string BuildScene()
        {
            EnsureConfigs();
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

            // ---- Lighting (only matters for the placeholder primitives; splats are unlit) --------
            var light = new GameObject("Directional Light").AddComponent<Light>();
            light.type = LightType.Directional;
            light.intensity = 1.1f;
            light.shadows = LightShadows.Soft;
            light.transform.rotation = Quaternion.Euler(50f, -30f, 0f);
            RenderSettings.ambientMode = AmbientMode.Trilight;
            RenderSettings.ambientSkyColor = new Color(0.75f, 0.78f, 0.82f);
            RenderSettings.ambientEquatorColor = new Color(0.55f, 0.57f, 0.60f);
            RenderSettings.ambientGroundColor = new Color(0.30f, 0.30f, 0.32f);

            // ---- Camera + Navigation --------------------------------------------------------------
            var camGo = new GameObject("Main Camera") { tag = "MainCamera" };
            var cam = camGo.AddComponent<Camera>();
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = new Color(0.10f, 0.11f, 0.13f);
            cam.nearClipPlane = 0.01f; // scene units are small for SfM reconstructions; avoid clipping close objects
            cam.farClipPlane = 1000f;
            camGo.AddComponent<AudioListener>();
            camGo.transform.SetPositionAndRotation(new Vector3(2f, 1.5f, -2.5f), Quaternion.Euler(25f, -35f, 0f));
            var nav = camGo.AddComponent<CameraNavigator>();
            Assign(nav, "config", LoadOrCreate<NavigationConfig>("NavigationConfig"));

            // ---- App root with one child per module ------------------------------------------------
            var root = new GameObject("DigitalOR");

            var splat = Child(root, "Splat").AddComponent<SplatSceneHost>();
            Assign(splat, "config", LoadOrCreate<SplatConfig>("SplatConfig"));

            var measureCfg = LoadOrCreate<MeasurementConfig>("MeasurementConfig");
            var measurement = Child(root, "Measurement");
            Assign(measurement.AddComponent<SceneScale>(), "config", measureCfg);
            Assign(measurement.AddComponent<MeasurementService>(), "config", measureCfg);
            Assign(measurement.AddComponent<AnnotationRenderer>(), "config", measureCfg);
            Assign(measurement.AddComponent<PointPicker>(), "config", measureCfg);
            Assign(measurement.AddComponent<MeasurementAssessment>(), "config", measureCfg);
            // T key: table highlights + animated gap line (overlay shader, no renderer reload).
            measurement.AddComponent<TableGapSequence>().overlayShader =
                AssetDatabase.LoadAssetAtPath<Shader>("Assets/DigitalOR/Measurement/Shaders/HighlightPoints.shader");

            var registryCfg = LoadOrCreate<RegistryConfig>("RegistryConfig");
            var registry = Child(root, "Registry");
            Assign(registry.AddComponent<ObjectRegistry>(), "config", registryCfg);
            Assign(registry.AddComponent<RegistrySocketServer>(), "config", registryCfg);

            Child(root, "Commands").AddComponent<CommandHost>();

            var ui = Child(root, "UI");
            ui.AddComponent<StatusHud>();
            ui.AddComponent<CommandConsole>();

            // (Further modules are added below as they are implemented.)

            EnsureFolder(Path.GetDirectoryName(ScenePath).Replace('\\', '/'));
            EditorSceneManager.SaveScene(scene, ScenePath);
            AddToBuildSettings(ScenePath);
            Debug.Log($"[DigitalOR] Demo scene built: {ScenePath}");
            return ScenePath;
        }

        /// <summary>Path of the start menu scene (first scene of a build).</summary>
        public const string StartMenuPath = "Assets/DigitalOR/Scenes/StartMenu.unity";

        /// <summary>
        /// Creates (or overwrites) the start menu scene (video + prompts -> pipeline -> viewer),
        /// saves it and puts it first in the build settings, before the demo scene.
        /// </summary>
        [MenuItem("Digital OR/Build Start Menu Scene")]
        public static void BuildStartMenuInteractive()
        {
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
            BuildStartMenuScene();
        }

        /// <summary>Non-interactive variant. Discards unsaved scene changes.</summary>
        /// <returns>The path of the saved scene.</returns>
        public static string BuildStartMenuScene()
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var camGo = new GameObject("Main Camera") { tag = "MainCamera" };
            var cam = camGo.AddComponent<Camera>();
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = new Color(0.11f, 0.12f, 0.14f);
            new GameObject("StartMenu").AddComponent<StartMenu>();
            EnsureFolder(Path.GetDirectoryName(StartMenuPath).Replace('\\', '/'));
            EditorSceneManager.SaveScene(scene, StartMenuPath);
            // Start menu first (the app opens with it), then the viewer it loads by name.
            var scenes = new System.Collections.Generic.List<EditorBuildSettingsScene>(EditorBuildSettings.scenes);
            scenes.RemoveAll(s => s.path == StartMenuPath);
            scenes.Insert(0, new EditorBuildSettingsScene(StartMenuPath, true));
            if (!scenes.Exists(s => s.path == ScenePath)) scenes.Add(new EditorBuildSettingsScene(ScenePath, true));
            EditorBuildSettings.scenes = scenes.ToArray();
            Debug.Log($"[DigitalOR] Start menu scene built: {StartMenuPath}");
            return StartMenuPath;
        }

        // ------------------------------------------------------------------ helpers -------------

        private static GameObject Child(GameObject parent, string name)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent.transform, false);
            return go;
        }

        // Private [SerializeField] fields cannot be set directly from another assembly; going
        // through SerializedObject also records the change properly for the scene file.
        private static void Assign(Object target, string field, Object value)
        {
            var so = new SerializedObject(target);
            var prop = so.FindProperty(field);
            if (prop == null)
            {
                Debug.LogError($"[DigitalOR] Field '{field}' not found on {target.GetType().Name}.");
                return;
            }
            prop.objectReferenceValue = value;
            so.ApplyModifiedPropertiesWithoutUndo();
        }

        private static T LoadOrCreate<T>(string name) where T : ScriptableObject
        {
            var path = $"{ConfigFolder}/{name}.asset";
            var asset = AssetDatabase.LoadAssetAtPath<T>(path);
            if (asset != null) return asset;
            asset = ScriptableObject.CreateInstance<T>();
            AssetDatabase.CreateAsset(asset, path);
            return asset;
        }

        private static void EnsureFolder(string path)
        {
            if (AssetDatabase.IsValidFolder(path)) return;
            var parent = Path.GetDirectoryName(path).Replace('\\', '/');
            EnsureFolder(parent);
            AssetDatabase.CreateFolder(parent, Path.GetFileName(path));
        }

        private static void AddToBuildSettings(string scenePath)
        {
            var scenes = new System.Collections.Generic.List<EditorBuildSettingsScene>(EditorBuildSettings.scenes);
            foreach (var s in scenes) if (s.path == scenePath) return;
            scenes.Insert(0, new EditorBuildSettingsScene(scenePath, true));
            EditorBuildSettings.scenes = scenes.ToArray();
        }
    }
}
