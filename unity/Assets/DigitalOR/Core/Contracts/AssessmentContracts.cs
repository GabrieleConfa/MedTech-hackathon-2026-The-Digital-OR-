// -----------------------------------------------------------------------------------------------
// AssessmentContracts.cs  (module: Core)
//
// What:  The contract for assessing measurement accuracy with "check lengths": real distances
//        measured in the room (tape measure) that are compared with what the app measures.
// Why:   A measurement shown in meters is only useful if its error is known. The error has three
//        sources: the reconstruction itself, the scale factor (one reference length), and where
//        the points are picked (splat centres lie near, not on, the surface). Comparing several
//        known lengths that were NOT used for calibration measures all three together.
// How it connects: implemented by MeasurementAssessment (Measurement module), used by the
//        assessment commands (Commands), PointPicker's check mode and the status HUD (UI).
// Extend: new statistics go into AssessmentSummary and MeasurementAssessment.Summarize.
//
// Rule for valid results: a check length must not be the calibration reference (that one is
// correct by construction). Example: calibrate with the door height, check the door width.
// -----------------------------------------------------------------------------------------------
using System.Collections.Generic;
using UnityEngine;

namespace DigitalOR.Core
{
    /// <summary>One check length: two picked points and the true distance, evaluated with the current scale.</summary>
    public struct CheckLength
    {
        /// <summary>Unique id ("c1", "c2", ...).</summary>
        public string id;
        /// <summary>What was measured, e.g. "door width". Repeating a name measures repeatability.</summary>
        public string name;
        /// <summary>First end, world space.</summary>
        public Vector3 pointA;
        /// <summary>Second end, world space.</summary>
        public Vector3 pointB;
        /// <summary>True length in meters (tape measure).</summary>
        public float trueMeters;
        /// <summary>Distance between the points in scene units.</summary>
        public float sceneUnits;
        /// <summary>False while the scale is not calibrated: the meter fields are then NaN.</summary>
        public bool metersValid;
        /// <summary>Measured length in meters (sceneUnits converted with the current scale).</summary>
        public float measuredMeters;
        /// <summary>measured - true, meters (positive = the app measures too long).</summary>
        public float errorMeters;
        /// <summary>errorMeters / trueMeters (0.05 = 5 % too long).</summary>
        public float relativeError;
    }

    /// <summary>Error statistics over all check lengths, with the current scale.</summary>
    public struct AssessmentSummary
    {
        /// <summary>Number of check lengths.</summary>
        public int count;
        /// <summary>Whether the scale is calibrated (otherwise only impliedMetersPerUnit is meaningful).</summary>
        public bool calibrated;
        /// <summary>Mean of |error|, meters.</summary>
        public float meanAbsErrorMeters;
        /// <summary>Root mean square error, meters.</summary>
        public float rmseMeters;
        /// <summary>Largest |error|, meters.</summary>
        public float maxAbsErrorMeters;
        /// <summary>Name of the check with the largest |error|.</summary>
        public string worstName;
        /// <summary>Mean of |relative error| (0.03 = 3 %).</summary>
        public float meanAbsRelativeError;
        /// <summary>Mean signed relative error: clearly non-zero with all errors of one sign means the scale is off.</summary>
        public float meanRelativeError;
        /// <summary>Current scale, meters per scene unit.</summary>
        public float currentMetersPerUnit;
        /// <summary>Least-squares scale from the check lengths alone: sum(true * units) / sum(units^2).</summary>
        public float impliedMetersPerUnit;
        /// <summary>Human-readable summary.</summary>
        public string text;
    }

    /// <summary>Stores check lengths for the current reconstruction and computes their errors.</summary>
    public interface IMeasurementAssessment
    {
        /// <summary>All check lengths of the current reconstruction, evaluated with the current scale.</summary>
        IReadOnlyList<CheckLength> Entries { get; }

        /// <summary>Adds a check length.</summary>
        /// <param name="name">What was measured (e.g. "door width").</param>
        /// <param name="a">First end, world space.</param>
        /// <param name="b">Second end, world space.</param>
        /// <param name="trueMeters">True length in meters.</param>
        /// <param name="entry">The new entry, evaluated.</param>
        /// <param name="error">Why it was rejected.</param>
        /// <returns>True when added.</returns>
        bool TryAdd(string name, Vector3 a, Vector3 b, float trueMeters, out CheckLength entry, out string error);

        /// <summary>Removes one check length by id or name (all entries with that name).</summary>
        /// <returns>Number of entries removed.</returns>
        int Remove(string idOrName);

        /// <summary>Removes all check lengths of the current reconstruction.</summary>
        void Clear();

        /// <summary>Computes the error statistics with the current scale.</summary>
        AssessmentSummary Summarize();

        /// <summary>(Re)draws every check length as a labelled line.</summary>
        void ShowAnnotations();

        /// <summary>Writes the entries and the summary as CSV to Application.persistentDataPath.</summary>
        /// <param name="path">Path of the written file.</param>
        /// <param name="error">Why writing failed.</param>
        /// <returns>True when written.</returns>
        bool TryExportCsv(out string path, out string error);
    }
}
