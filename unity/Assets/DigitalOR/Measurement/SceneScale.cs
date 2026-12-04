// -----------------------------------------------------------------------------------------------
// SceneScale.cs  (module: Measurement)
//
// What:  The one and only conversion between scene units and meters (implements ISceneScale).
// Why:   SfM / 3DGS reconstructions are in arbitrary units. A distance only becomes meters after
//        multiplying by a factor derived from a known real length in the room. Every module that
//        shows a distance must call ISceneScale.FormatDistance (never format meters itself).
// How it connects:
//   * Registers as ISceneScale in Services; publishes ScaleChanged on every change.
//   * Optional persistence: the factor is stored per splat source path, so reopening the same
//     reconstruction restores it, and a new reconstruction (new SfM run = new units) never
//     inherits a stale factor.
// Extend: other ways to calibrate (e.g. ArUco marker size, a known robot link length) should
//        compute a factor and call TrySetMetersPerUnit / TryCalibrate; do not add a second scale.
//
// The math:
//   metersPerUnit = knownMeters / |b - a|        (a, b: reference points in scene units)
//   meters        = sceneUnits * metersPerUnit
//   sceneUnits    = meters / metersPerUnit
// Example: the table is 2.0 m long and measures 0.84 units in the scene -> 2.0 / 0.84 = 2.381
// meters per unit; a 0.30-unit gap is then 0.30 * 2.381 = 0.714 m.
// Note this is a uniform scale: it assumes the reconstruction is not distorted. Check it with a
// second known length (measure it after calibrating) before trusting distances.
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using System.IO;
using DigitalOR.Core;
using UnityEngine;

namespace DigitalOR.Measurement
{
    /// <summary>Scene-units-to-meters conversion; implements <see cref="ISceneScale"/>.</summary>
    [DefaultExecutionOrder(-450)]
    public sealed class SceneScale : MonoBehaviour, ISceneScale
    {
        /// <summary>Initial scale and persistence settings.</summary>
        [SerializeField] private MeasurementConfig config;

        private float m_MetersPerUnit = 1f;
        private bool m_Calibrated;
        private string m_Description = "not calibrated";

        /// <inheritdoc />
        public float MetersPerUnit => m_MetersPerUnit;

        /// <inheritdoc />
        public bool IsCalibrated => m_Calibrated;

        /// <inheritdoc />
        public string ReferenceDescription => m_Description;

        private string PersistFile => Path.Combine(Application.persistentDataPath, "digital_or_scale.json");

        private void Awake()
        {
            if (config == null) config = ScriptableObject.CreateInstance<MeasurementConfig>();
            if (SceneLaunch.HasOverride)
            {
                // Run from the start menu: meters only if the pipeline scaled it with ArUco markers.
                if (SceneLaunch.Metric)
                {
                    m_MetersPerUnit = 1f;
                    m_Calibrated = true;
                    m_Description = "ArUco markers (pipeline)";
                }
            }
            else if (config.startCalibrated && config.initialMetersPerUnit > 0f)
            {
                m_MetersPerUnit = config.initialMetersPerUnit;
                m_Calibrated = true;
                m_Description = string.IsNullOrWhiteSpace(config.initialReferenceDescription) ? "from config" : config.initialReferenceDescription;
            }
            Services.Register<ISceneScale>(this);
        }

        private void OnEnable() => EventBus.Subscribe<SplatSceneChanged>(OnSplatSceneChanged);
        private void OnDisable() => EventBus.Unsubscribe<SplatSceneChanged>(OnSplatSceneChanged);
        private void OnDestroy() => Services.Unregister<ISceneScale>(this);

        /// <inheritdoc />
        public float ToMeters(float sceneUnits) => sceneUnits * m_MetersPerUnit;

        /// <inheritdoc />
        public float ToSceneUnits(float meters) => meters / m_MetersPerUnit;

        /// <inheritdoc />
        public bool TrySetMetersPerUnit(float metersPerUnit, string description, out string error)
        {
            if (!(metersPerUnit > 0f) || float.IsInfinity(metersPerUnit) || float.IsNaN(metersPerUnit))
            {
                error = $"Invalid scale factor {metersPerUnit}: must be a positive finite number of meters per scene unit.";
                return false;
            }
            Apply(metersPerUnit, true, string.IsNullOrWhiteSpace(description) ? "set explicitly" : description);
            error = null;
            return true;
        }

        /// <inheritdoc />
        public bool TryCalibrate(Vector3 a, Vector3 b, float knownMeters, string description, out string error)
        {
            float units = Vector3.Distance(a, b);
            if (units < config.minReferenceLengthUnits)
            {
                error = $"Reference points are too close ({units:G3} scene units). Pick points further apart.";
                return false;
            }
            if (!(knownMeters > 0f) || float.IsInfinity(knownMeters))
            {
                error = $"Known distance must be a positive number of meters (got {knownMeters}).";
                return false;
            }
            var desc = string.IsNullOrWhiteSpace(description) ? $"reference {knownMeters:0.###} m = {units:0.####} units" : description;
            Apply(knownMeters / units, true, desc);
            error = null;
            return true;
        }

        /// <inheritdoc />
        public void ResetCalibration()
        {
            Apply(1f, false, "not calibrated");
        }

        /// <inheritdoc />
        public string FormatDistance(float sceneUnits)
        {
            if (!m_Calibrated) return $"{sceneUnits:0.###} units (scale not set)";
            float m = ToMeters(sceneUnits);
            return m < 1f ? $"{m:0.000} m ({m * 100f:0.#} cm)" : $"{m:0.00} m";
        }

        private void Apply(float metersPerUnit, bool calibrated, string description)
        {
            m_MetersPerUnit = metersPerUnit;
            m_Calibrated = calibrated;
            m_Description = description;
            AppLog.Info("Scale", calibrated
                ? $"Scale set: 1 scene unit = {metersPerUnit:0.#####} m ({description})."
                : "Scale reset: distances are shown in scene units until a reference is given.");
            EventBus.Publish(new ScaleChanged { metersPerUnit = metersPerUnit, calibrated = calibrated, description = description });
            Persist();
        }

        // ------------------------------------------------------------ persistence per source ----

        [Serializable] private sealed class Entry { public string source; public float metersPerUnit; public bool calibrated; public string description; }
        [Serializable] private sealed class FileData { public List<Entry> entries = new(); }

        // Key under which the current reconstruction's scale is stored (ISplatScene.SourceKey:
        // path + size + modification time). A retrained file saved under the same name gets a new
        // key, so an old factor is never applied to it; the placeholder has its own key.
        private static string CurrentSourceKey() =>
            Services.TryGet<ISplatScene>(out var s) ? s.SourceKey : null;

        private void Persist()
        {
            if (!config.persistCalibrationPerSource) return;
            var key = CurrentSourceKey();
            if (string.IsNullOrEmpty(key)) return;
            try
            {
                var data = ReadFile();
                data.entries.RemoveAll(e => e.source == key);
                data.entries.Add(new Entry { source = key, metersPerUnit = m_MetersPerUnit, calibrated = m_Calibrated, description = m_Description });
                File.WriteAllText(PersistFile, JsonUtility.ToJson(data, true));
            }
            catch (Exception e)
            {
                AppLog.Warn("Scale", $"Could not save scale: {e.Message}");
            }
        }

        private FileData ReadFile()
        {
            try
            {
                if (File.Exists(PersistFile)) return JsonUtility.FromJson<FileData>(File.ReadAllText(PersistFile)) ?? new FileData();
            }
            catch (Exception e)
            {
                AppLog.Warn("Scale", $"Could not read saved scales: {e.Message}");
            }
            return new FileData();
        }

        private string m_LastSourceKey;

        private void OnSplatSceneChanged(SplatSceneChanged evt)
        {
            if (!Services.TryGet<ISplatScene>(out var scene) || scene.IsLoading) return;
            var key = CurrentSourceKey();
            if (string.IsNullOrEmpty(key) || key == m_LastSourceKey) return;
            bool firstScene = m_LastSourceKey == null;
            m_LastSourceKey = key;

            // A different reconstruction has different units: drop the old factor unless a saved
            // factor for THIS source exists (below) or the config says the start factor is known.
            if (!firstScene && m_Calibrated)
            {
                m_MetersPerUnit = 1f;
                m_Calibrated = false;
                m_Description = "not calibrated (new reconstruction)";
                AppLog.Info("Scale", "New reconstruction loaded: scale reset until a reference is given.");
                EventBus.Publish(new ScaleChanged { metersPerUnit = 1f, calibrated = false, description = m_Description });
            }

            if (!config.persistCalibrationPerSource) return;
            foreach (var e in ReadFile().entries)
            {
                if (e.source != key || !e.calibrated || !(e.metersPerUnit > 0f)) continue;
                // Restore without re-persisting (Apply would write the same entry again; harmless).
                m_MetersPerUnit = e.metersPerUnit;
                m_Calibrated = true;
                m_Description = $"{e.description} (restored)";
                AppLog.Info("Scale", $"Restored scale for this reconstruction: 1 unit = {e.metersPerUnit:0.#####} m ({e.description}).");
                EventBus.Publish(new ScaleChanged { metersPerUnit = m_MetersPerUnit, calibrated = true, description = m_Description });
                return;
            }
        }
    }
}
