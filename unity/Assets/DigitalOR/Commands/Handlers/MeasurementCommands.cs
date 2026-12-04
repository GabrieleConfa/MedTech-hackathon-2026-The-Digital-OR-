// -----------------------------------------------------------------------------------------------
// MeasurementCommands.cs  (module: Commands / Handlers)
//
// What:  measure_distance, set_scale, show_clearance, clear_annotations.
// Why:   The advanced challenge task ("how far is the robot from its surroundings?") and the
//        metric-scale rule (no meters without a real reference) are exposed here.
// How it connects: IMeasurementService, ISceneScale, IAnnotationService (Measurement module),
//        IProxyGeometry (Proxy module, optional), IClearanceVisualizer (Stubs module).
// Extend: e.g. "measure_angle" would add a handler here using the same target resolution.
//
// Honesty rule enforced here: every distance message comes from ISceneScale.FormatDistance and
// includes the method ("bounding-box" = approximate, conservative). When the scale is not set,
// the message says so and suggests how to set it.
// -----------------------------------------------------------------------------------------------
using System.Collections.Generic;
using DigitalOR.Core;
using UnityEngine;

namespace DigitalOR.Commands.Handlers
{
    /// <summary>measure_distance: distance between two objects/points, or from an object to the nearest surface.</summary>
    public sealed class MeasureDistanceCommand : CommandBase
    {
        /// <inheritdoc />
        protected override CommandSchema BuildSchema() => new CommandSchema
        {
            Name = "measure_distance",
            Description = "Measure the shortest distance between two objects/points, or from an object to the nearest other surface. Draws the measurement in the scene.",
        }
        .Arg("from", ArgType.Target, true, "First object or point.")
        .Arg("to", ArgType.Target, false, "Second object or point.")
        .Arg("to_nearest_surface", ArgType.Boolean, false, "Measure from 'from' (an object) to the nearest other object/surface instead of 'to'.")
        .OneOf("to", "to_nearest_surface")
        .Example("{\"from\":\"robot\",\"to\":\"patient_table\"}")
        .Example("{\"from\":\"robot\",\"to_nearest_surface\":true}");

        /// <inheritdoc />
        public override CommandResult Execute(CommandArgs args, CommandContext ctx)
        {
            if (!ctx.Require<IMeasurementService>(out var ms, out var err)) return Fail(err);
            if (!ctx.TryResolveTarget(args.GetToken("from"), out var from, out err)) return Fail(err);

            MeasurementResult r;
            string toLabel;
            string toId = null;

            if (args.Has("to_nearest_surface"))
            {
                if (!args.GetBool("to_nearest_surface")) return Fail("Set to_nearest_surface to true, or give 'to' instead.");
                if (!from.IsObject) return Fail("to_nearest_surface needs 'from' to be an object, not a point.");
                if (!ms.TryMeasureToNearestSurface(from.Object.id, out r, out toId, out err)) return Fail(err);
                toLabel = toId ?? "nearest surface";
            }
            else
            {
                if (!ctx.TryResolveTarget(args.GetToken("to"), out var to, out err)) return Fail(err);
                toLabel = to.Label;
                toId = to.Object?.id;
                if (from.IsObject && to.IsObject)
                {
                    if (!ms.TryMeasureObjects(from.Object.id, to.Object.id, out r, out err)) return Fail(err);
                }
                else if (from.IsObject || to.IsObject)
                {
                    // Object-to-point: closest point on the object (proxy if any, else its box).
                    var obj = from.IsObject ? from.Object : to.Object;
                    var point = from.IsObject ? to.Point : from.Point;
                    var onObj = ClosestOnObject(obj, point, out var method);
                    r = from.IsObject ? ms.MeasurePoints(onObj, point) : ms.MeasurePoints(point, onObj);
                    r.method = method;
                }
                else
                {
                    r = ms.MeasurePoints(from.Point, to.Point);
                }
            }

            if (ctx.Require<IAnnotationService>(out var ann, out _))
                ann.DrawLine($"measure/{from.Label}->{toLabel}", r.pointA, r.pointB, new Color(1f, 0.85f, 0.1f), r.display);

            CommandContext.Remember(from.Object);
            SessionContext.LastMeasurementSummary = $"{from.Label} to {toLabel}: {r.display} ({r.method})";

            var data = new Dictionary<string, object>
            {
                ["from"] = from.IsObject ? from.Object.id : (object)CommandContext.Vec(from.Point),
                ["to"] = toId ?? toLabel,
                ["scene_units"] = r.sceneUnits,
                ["meters"] = r.metersValid ? r.meters : (float?)null,
                ["calibrated"] = r.metersValid,
                ["display"] = r.display,
                ["method"] = r.method,
                ["point_from"] = CommandContext.Vec(r.pointA),
                ["point_to"] = CommandContext.Vec(r.pointB),
            };
            var msg = $"{from.Label} to {toLabel}: {r.display} ({MethodNote(r.method)}).";
            if (!r.metersValid) msg += " Scale not set: give a known length with set_scale (e.g. the patient table is 2.0 m long) to get meters.";
            return Ok(msg, data);
        }

        private static Vector3 ClosestOnObject(SceneObjectInfo obj, Vector3 point, out string method)
        {
            if (Services.TryGet<IProxyGeometry>(out var proxy) && proxy.TryClosestPointOnObject(obj.id, point, out var p))
            {
                method = "proxy-collider";
                return p;
            }
            method = "bounding-box";
            return BoxMath.ClosestPoint(obj, point);
        }

        /// <summary>Human-readable accuracy note for a measurement method.</summary>
        /// <param name="method">Method id from MeasurementResult.</param>
        /// <returns>Short note.</returns>
        public static string MethodNote(string method) => method switch
        {
            "bounding-box" => "bounding boxes, approximate and conservative",
            "proxy-collider" => "proxy geometry",
            "points" => "point to point",
            _ => method,
        };
    }

    /// <summary>set_scale: set the meters-per-unit factor from a value, an object dimension, or two points.</summary>
    public sealed class SetScaleCommand : CommandBase
    {
        /// <inheritdoc />
        protected override CommandSchema BuildSchema() => new CommandSchema
        {
            Name = "set_scale",
            Description = "Set the metric scale of the reconstruction. Use a known real length: an object's dimension (e.g. the patient table is 2.0 m long), the distance between two objects/points, or a direct meters-per-unit factor. 'reset' forgets the scale.",
        }
        .Arg("meters_per_unit", ArgType.Number, false, "Direct factor: real meters per scene unit.", min: 1e-9)
        .Arg("object", ArgType.String, false, "Object whose known dimension is given in 'meters'.")
        .Arg("dimension", ArgType.String, false, "Which dimension of 'object': length (longest horizontal side), width (shortest horizontal side) or height.", enumValues: new[] { "length", "width", "height" }, defaultValue: "length")
        .Arg("from", ArgType.Target, false, "First reference object/point (distance between centres, or the points themselves).")
        .Arg("to", ArgType.Target, false, "Second reference object/point.")
        .Arg("meters", ArgType.Number, false, "Known real length in meters (with 'object' or with 'from'/'to').", min: 1e-6)
        .Arg("reset", ArgType.Boolean, false, "Forget the scale (distances shown in scene units again).")
        .OneOf("meters_per_unit", "object", "from", "reset")
        .Example("{\"object\":\"patient_table\",\"dimension\":\"length\",\"meters\":2.0}")
        .Example("{\"meters_per_unit\":0.85}");

        /// <inheritdoc />
        public override CommandResult Execute(CommandArgs args, CommandContext ctx)
        {
            if (!ctx.Require<ISceneScale>(out var scale, out var err)) return Fail(err);

            if (args.Has("reset"))
            {
                if (!args.GetBool("reset")) return Fail("reset must be true when given.");
                scale.ResetCalibration();
                return Ok("Scale reset. Distances are shown in scene units until a new reference is given.");
            }

            if (args.Has("meters_per_unit"))
            {
                if (!scale.TrySetMetersPerUnit(args.GetFloat("meters_per_unit"), "set by command", out err)) return Fail(err);
                return Ok(Summary(scale), Data(scale));
            }

            if (!args.Has("meters")) return Fail("Give the known real length in 'meters'.");
            float meters = args.GetFloat("meters");

            if (args.Has("object"))
            {
                if (!ctx.TryResolveObject(args.GetString("object"), out var o, out err)) return Fail(err);
                var dim = args.GetString("dimension", "length");
                // Box sizes are along the object's local axes; local Y is "up" for registry boxes
                // placed upright. Length/width are the longer/shorter horizontal side.
                float units = dim switch
                {
                    "height" => o.size.y,
                    "width" => Mathf.Min(o.size.x, o.size.z),
                    _ => Mathf.Max(o.size.x, o.size.z),
                };
                if (units <= 1e-9f) return Fail($"The {dim} of {o.displayName} is zero in the registry; cannot calibrate from it.");
                if (!scale.TrySetMetersPerUnit(meters / units, $"{o.displayName} {dim} = {meters:0.###} m ({units:0.####} units)", out err)) return Fail(err);
                CommandContext.Remember(o);
                return Ok(Summary(scale) + " Note: this uses the registry box, so it is only as accurate as that box.", Data(scale));
            }

            // from/to reference
            if (!args.Has("to")) return Fail("Give both 'from' and 'to'.");
            if (!ctx.TryResolveTarget(args.GetToken("from"), out var a, out err)) return Fail(err);
            if (!ctx.TryResolveTarget(args.GetToken("to"), out var b, out err)) return Fail(err);
            if (!scale.TryCalibrate(a.Point, b.Point, meters, $"{a.Label} to {b.Label} = {meters:0.###} m", out err)) return Fail(err);
            return Ok(Summary(scale), Data(scale));
        }

        private static string Summary(ISceneScale s) => $"Scale set: 1 scene unit = {s.MetersPerUnit:0.#####} m ({s.ReferenceDescription}).";

        private static Dictionary<string, object> Data(ISceneScale s) => new()
        {
            ["meters_per_unit"] = s.MetersPerUnit,
            ["calibrated"] = s.IsCalibrated,
            ["reference"] = s.ReferenceDescription,
        };
    }

    /// <summary>show_clearance: distances from one object (default the robot) to the others.</summary>
    public sealed class ShowClearanceCommand : CommandBase
    {
        /// <inheritdoc />
        protected override CommandSchema BuildSchema() => new CommandSchema
        {
            Name = "show_clearance",
            Description = "Show the clearance (shortest distance) from one object, by default the robot, to the other objects, closest first. Draws colored lines (red = close, green = far).",
        }
        .Arg("from", ArgType.String, false, "Source object.", defaultValue: "robot")
        .Arg("against", ArgType.StringList, false, "Only these objects; default all others except floor/walls.")
        .Example("{\"from\":\"robot\"}")
        .Example("{\"from\":\"robot\",\"against\":[\"patient_table\",\"c_arm\"]}");

        /// <inheritdoc />
        public override CommandResult Execute(CommandArgs args, CommandContext ctx)
        {
            if (!ctx.Require<IClearanceVisualizer>(out var vis, out var err)) return Fail(err);
            if (!ctx.TryResolveObject(args.GetString("from", "robot"), out var src, out err)) return Fail(err);
            var against = args.GetStringList("against");
            if (!vis.TryShowClearance(src.id, against, out var entries, out err)) return Fail(err);
            CommandContext.Remember(src);

            var list = new List<object>();
            var parts = new List<string>();
            foreach (var e in entries)
            {
                list.Add(new Dictionary<string, object>
                {
                    ["id"] = e.otherId,
                    ["display"] = e.measurement.display,
                    ["meters"] = e.measurement.metersValid ? e.measurement.meters : (float?)null,
                    ["scene_units"] = e.measurement.sceneUnits,
                    ["method"] = e.measurement.method,
                });
                parts.Add($"{e.otherId} {e.measurement.display}");
            }
            var msg = entries.Count == 0
                ? $"No other objects to compare {src.displayName} with."
                : $"Clearance from {src.displayName} (closest first): {string.Join("; ", parts)}.";
            return Ok(msg, new Dictionary<string, object> { ["from"] = src.id, ["entries"] = list });
        }
    }

    /// <summary>clear_annotations: remove highlights, measurement lines and clearance lines.</summary>
    public sealed class ClearAnnotationsCommand : CommandBase
    {
        /// <inheritdoc />
        protected override CommandSchema BuildSchema() => new CommandSchema
        {
            Name = "clear_annotations",
            Description = "Remove annotations from the scene: all of them, or only one kind. Check lengths stay stored (assess_measurements draws them again).",
        }
        .Arg("kind", ArgType.String, false, "Only this kind; default all.", enumValues: new[] { "all", "highlight", "measure", "clearance", "select", "calibration", "check" }, defaultValue: "all")
        .Example("{}");

        /// <inheritdoc />
        public override CommandResult Execute(CommandArgs args, CommandContext ctx)
        {
            if (!ctx.Require<IAnnotationService>(out var ann, out var err)) return Fail(err);
            var kind = args.GetString("kind", "all");
            if (kind == "all")
            {
                ann.ClearAll();
                if (Services.TryGet<IClearanceVisualizer>(out var vis)) vis.Hide();
                return Ok("Cleared all annotations.");
            }
            ann.RemoveByPrefix(kind + "/");
            if (kind == "clearance" && Services.TryGet<IClearanceVisualizer>(out var v)) v.Hide();
            return Ok($"Cleared '{kind}' annotations.");
        }
    }
}
