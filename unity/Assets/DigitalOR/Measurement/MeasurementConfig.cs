// -----------------------------------------------------------------------------------------------
// MeasurementConfig.cs  (module: Measurement)
//
// What:  ScriptableObject with the scale defaults, persistence options and measurement/annotation
//        appearance.
// Why:   Keeps tunables out of code. The initial scale is deliberately UNCALIBRATED: an SfM
//        reconstruction has arbitrary units, and showing "meters" before a real reference was
//        given would be wrong.
// How it connects: read by SceneScale, MeasurementService, AnnotationRenderer, PointPicker and
//        MeasurementAssessment.
// Extend: add a field and read it where needed.
// -----------------------------------------------------------------------------------------------
using System.Collections.Generic;
using UnityEngine;

namespace DigitalOR.Measurement
{
    /// <summary>Scale, measurement and annotation settings.</summary>
    [CreateAssetMenu(menuName = "Digital OR/Measurement Config", fileName = "MeasurementConfig")]
    public sealed class MeasurementConfig : ScriptableObject
    {
        /// <summary>
        /// Start calibrated with <see cref="initialMetersPerUnit"/>. Leave OFF unless the factor is
        /// known for the loaded reconstruction (e.g. computed by the Python pipeline).
        /// </summary>
        [Header("Scale")]
        public bool startCalibrated = false;

        /// <summary>Meters per scene unit used when <see cref="startCalibrated"/> is on.</summary>
        public float initialMetersPerUnit = 1f;

        /// <summary>Description stored with the initial factor.</summary>
        public string initialReferenceDescription = "";

        /// <summary>
        /// Remember the calibration per reconstruction (ISplatScene.SourceKey: path + size + date) in
        /// Application.persistentDataPath, and restore it when the same file is loaded again. A
        /// different or retrained file never inherits a scale. OFF by default (user decision
        /// 2026-12-04): every session starts uncalibrated and everything is measured again.
        /// </summary>
        public bool persistCalibrationPerSource = false;

        /// <summary>Reference points closer than this (scene units) are rejected as too unreliable.</summary>
        public float minReferenceLengthUnits = 1e-4f;

        /// <summary>Registry tags ignored by "distance to nearest surface" (e.g. floor and walls).</summary>
        [Header("Measurement")]
        public List<string> nearestSurfaceIgnoredTags = new() { "structure" };

        /// <summary>
        /// Pick tolerance on the splat, in pixels: if the exact pixel under the cursor has a gap,
        /// rays at half and at this radius are tried and the nearest hit wins. Larger = more
        /// forgiving near holes, but a click near an edge may land on the nearer object.
        /// </summary>
        [Header("Picking")]
        [Range(1f, 30f)] public float splatPickRadiusPixels = 6f;

        /// <summary>
        /// Store check lengths per reconstruction in Application.persistentDataPath. OFF by default
        /// (user decision 2026-12-04): check lengths last for one session only; export a CSV
        /// (assess_measurements with export_csv) to keep the results.
        /// </summary>
        [Header("Accuracy assessment")]
        public bool persistCheckLengths = false;

        /// <summary>Name proposed in the check-length dialog (K key).</summary>
        public string defaultCheckName = "door width";

        /// <summary>Color of measurement lines.</summary>
        [Header("Annotation colors")]
        public Color measureColor = new(1f, 0.85f, 0.1f);

        /// <summary>Color of highlight boxes.</summary>
        public Color highlightColor = new(0.1f, 0.9f, 1f);

        /// <summary>Color of calibration reference lines.</summary>
        public Color calibrationColor = new(1f, 0.35f, 0.9f);
        /// <summary>Color of check-length lines (accuracy assessment).</summary>
        public Color checkColor = new(0.3f, 1f, 0.45f);

        /// <summary>Marker cross size as a fraction of the camera distance (keeps markers readable at any zoom).</summary>
        public float markerScreenFraction = 0.015f;
    }
}
