// -----------------------------------------------------------------------------------------------
// AssessmentCommands.cs  (module: Commands / Handlers)
//
// What:  add_check_length, assess_measurements, remove_check_length.
// Why:   Measurement accuracy is assessed with check lengths: real distances measured with a tape
//        (e.g. the door width) compared with what the app measures. These commands make that
//        reachable from the console, the socket and scripts, next to the K key of PointPicker.
// How it connects: IMeasurementAssessment (Measurement module).
// Extend: e.g. "compare_reconstructions" could load the saved sets of two reconstruction keys.
//
// Rule repeated in every result: a check length must NOT be the calibration reference, which is
// exact by construction (calibrate with the door height, check the door width, or the reverse).
// -----------------------------------------------------------------------------------------------
using System.Collections.Generic;
using DigitalOR.Core;

namespace DigitalOR.Commands.Handlers
{
    /// <summary>add_check_length: stores a tape-measured length between two points or objects.</summary>
    public sealed class AddCheckLengthCommand : CommandBase
    {
        /// <inheritdoc />
        protected override CommandSchema BuildSchema() => new CommandSchema
        {
            Name = "add_check_length",
            Description = "Add a check length for the accuracy assessment: a real distance measured with a tape (not the calibration reference) between two points. Objects stand for their centres.",
        }
        .Arg("name", ArgType.String, true, "What was measured, e.g. \"door width\". Repeating a name measures repeatability.")
        .Arg("from", ArgType.Target, true, "First end: a point [x, y, z] (world space) or an object.")
        .Arg("to", ArgType.Target, true, "Second end: a point [x, y, z] or an object.")
        .Arg("meters", ArgType.Number, true, "True length in meters.", min: 1e-6)
        .Example("{\"name\":\"door width\",\"from\":[1.2,0.0,3.4],\"to\":[2.1,0.0,3.4],\"meters\":0.90}");

        /// <inheritdoc />
        public override CommandResult Execute(CommandArgs args, CommandContext ctx)
        {
            if (!ctx.Require<IMeasurementAssessment>(out var assess, out var err)) return Fail(err);
            if (!ctx.TryResolveTarget(args.GetToken("from"), out var a, out err)) return Fail(err);
            if (!ctx.TryResolveTarget(args.GetToken("to"), out var b, out err)) return Fail(err);
            if (!assess.TryAdd(args.GetString("name"), a.Point, b.Point, args.GetFloat("meters"), out var e, out err)) return Fail(err);
            var sum = assess.Summarize();
            return Ok($"Added {e.id} '{e.name}': {AssessmentFormat.Describe(e)}. {sum.text}", AssessmentFormat.EntryData(e));
        }
    }

    /// <summary>assess_measurements: error statistics of all check lengths with the current scale.</summary>
    public sealed class AssessMeasurementsCommand : CommandBase
    {
        /// <inheritdoc />
        protected override CommandSchema BuildSchema() => new CommandSchema
        {
            Name = "assess_measurements",
            Description = "Report the accuracy of measurements: every check length (measured vs true), mean absolute error, RMSE, worst case and the scale the checks imply. Draws the check lengths.",
        }
        .Arg("export_csv", ArgType.Boolean, false, "Also write a CSV file to the app's data folder.", defaultValue: false)
        .Arg("show", ArgType.Boolean, false, "Draw the check lengths in the scene.", defaultValue: true)
        .Example("{}")
        .Example("{\"export_csv\":true}");

        /// <inheritdoc />
        public override CommandResult Execute(CommandArgs args, CommandContext ctx)
        {
            if (!ctx.Require<IMeasurementAssessment>(out var assess, out var err)) return Fail(err);
            if (args.GetBool("show", true)) assess.ShowAnnotations();
            var sum = assess.Summarize();
            var entries = new List<object>();
            var lines = new List<string>();
            foreach (var e in assess.Entries)
            {
                entries.Add(AssessmentFormat.EntryData(e));
                lines.Add($"{e.id} {e.name}: {AssessmentFormat.Describe(e)}");
            }

            var data = new Dictionary<string, object>
            {
                ["count"] = sum.count,
                ["calibrated"] = sum.calibrated,
                ["mean_abs_error_m"] = Num(sum.calibrated && sum.count > 0, sum.meanAbsErrorMeters),
                ["rmse_m"] = Num(sum.calibrated && sum.count > 0, sum.rmseMeters),
                ["max_abs_error_m"] = Num(sum.calibrated && sum.count > 0, sum.maxAbsErrorMeters),
                ["worst"] = sum.worstName,
                ["mean_abs_relative_error"] = Num(sum.calibrated && sum.count > 0, sum.meanAbsRelativeError),
                ["mean_relative_error"] = Num(sum.calibrated && sum.count > 0, sum.meanRelativeError),
                ["current_meters_per_unit"] = Num(sum.calibrated, sum.currentMetersPerUnit),
                ["implied_meters_per_unit"] = Num(sum.count > 0, sum.impliedMetersPerUnit),
                ["entries"] = entries,
                ["summary"] = sum.text,
            };

            var msg = sum.text;
            if (lines.Count > 0) msg += " | " + string.Join(" | ", lines);
            if (args.GetBool("export_csv"))
            {
                if (assess.TryExportCsv(out var path, out err)) { msg += $" | CSV written to {path}"; data["csv_path"] = path; }
                else msg += " | CSV export failed: " + err;
            }
            return Ok(msg, data);
        }

        private static object Num(bool valid, float v) => valid && float.IsFinite(v) ? v : (float?)null;
    }

    /// <summary>remove_check_length: deletes check lengths by id or name, or all of them.</summary>
    public sealed class RemoveCheckLengthCommand : CommandBase
    {
        /// <inheritdoc />
        protected override CommandSchema BuildSchema() => new CommandSchema
        {
            Name = "remove_check_length",
            Description = "Remove check lengths of the current reconstruction: one id (e.g. \"c2\"), every entry with a name, or all.",
        }
        .Arg("id", ArgType.String, false, "Id (e.g. \"c2\") or name (e.g. \"door width\") to remove.")
        .Arg("all", ArgType.Boolean, false, "Remove all check lengths.")
        .OneOf("id", "all")
        .Example("{\"id\":\"c2\"}")
        .Example("{\"all\":true}");

        /// <inheritdoc />
        public override CommandResult Execute(CommandArgs args, CommandContext ctx)
        {
            if (!ctx.Require<IMeasurementAssessment>(out var assess, out var err)) return Fail(err);
            if (args.Has("all"))
            {
                if (!args.GetBool("all")) return Fail("all must be true when given.");
                int n = assess.Entries.Count;
                assess.Clear();
                return Ok($"Removed all {n} check length(s).");
            }
            var key = args.GetString("id");
            int removed = assess.Remove(key);
            return removed > 0 ? Ok($"Removed {removed} check length(s) matching '{key}'.")
                               : Fail($"No check length with id or name '{key}'.");
        }
    }

    /// <summary>Formatting shared by the assessment commands.</summary>
    internal static class AssessmentFormat
    {
        /// <summary>"0.874 m vs true 0.900 m (-2.6 cm, -2.9 %)", or the scene units when uncalibrated.</summary>
        public static string Describe(CheckLength e)
        {
            if (!e.metersValid) return $"{e.sceneUnits:0.####} units vs true {e.trueMeters:0.###} m (scale not set)";
            string err = UnityEngine.Mathf.Abs(e.errorMeters) < 1f ? $"{e.errorMeters * 100f:+0.0;-0.0} cm" : $"{e.errorMeters:+0.000;-0.000} m";
            return $"{e.measuredMeters:0.000} m vs true {e.trueMeters:0.000} m ({err}, {e.relativeError * 100f:+0.0;-0.0} %)";
        }

        /// <summary>JSON-friendly data of one entry (NaN meters become null).</summary>
        public static Dictionary<string, object> EntryData(CheckLength e) => new()
        {
            ["id"] = e.id,
            ["name"] = e.name,
            ["true_m"] = e.trueMeters,
            ["scene_units"] = e.sceneUnits,
            ["measured_m"] = e.metersValid ? e.measuredMeters : (float?)null,
            ["error_m"] = e.metersValid ? e.errorMeters : (float?)null,
            ["relative_error"] = e.metersValid ? e.relativeError : (float?)null,
            ["point_from"] = CommandContext.Vec(e.pointA),
            ["point_to"] = CommandContext.Vec(e.pointB),
        };
    }
}
