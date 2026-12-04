// -----------------------------------------------------------------------------------------------
// ObjectCommands.cs  (module: Commands / Handlers)
//
// What:  Registry commands: highlight_object, get_object_info, list_objects.
// Why:   Answer "where is the robot?", "what is in the room?", and make objects visible.
// How it connects: IObjectRegistry (Registry module), IAnnotationService and IMeasurementService
//        (Measurement module), ISceneScale for every displayed size or distance.
// Extend: e.g. "rename_object" or "set_object_box" commands would call IObjectRegistry.Upsert.
// -----------------------------------------------------------------------------------------------
using System.Collections.Generic;
using DigitalOR.Core;
using UnityEngine;

namespace DigitalOR.Commands.Handlers
{
    /// <summary>highlight_object: draw a colored box around an object (or a marker at a point).</summary>
    public sealed class HighlightObjectCommand : CommandBase
    {
        /// <summary>Annotation key prefix used for highlights.</summary>
        public const string KeyPrefix = "highlight/";

        /// <inheritdoc />
        protected override CommandSchema BuildSchema() => new CommandSchema
        {
            Name = "highlight_object",
            Description = "Draw a colored box with a label around an object (or a marker at a point).",
        }
        .Arg("target", ArgType.Target, true, "Object to highlight, or a point [x, y, z].")
        .Arg("color", ArgType.String, false, "Color name (red, green, blue, yellow, orange, magenta, cyan, white) or #RRGGBB.", defaultValue: "cyan")
        .Arg("label", ArgType.String, false, "Label text; default is the object's display name.")
        .Arg("exclusive", ArgType.Boolean, false, "Remove other highlights first.", defaultValue: true)
        .Example("{\"target\":\"robot\",\"color\":\"orange\"}");

        /// <inheritdoc />
        public override CommandResult Execute(CommandArgs args, CommandContext ctx)
        {
            if (!ctx.Require<IAnnotationService>(out var ann, out var err)) return Fail(err);
            if (!ctx.TryResolveTarget(args.GetToken("target"), out var t, out err)) return Fail(err);
            var color = CommandContext.ParseColor(args.GetString("color"), new Color(0.1f, 0.9f, 1f));
            if (args.GetBool("exclusive", true)) ann.RemoveByPrefix(KeyPrefix);

            if (t.IsObject)
            {
                var o = t.Object;
                ann.DrawBox(KeyPrefix + o.id, o.center, o.size, o.rotation, color, args.GetString("label", o.displayName));
                CommandContext.Remember(o);
            }
            else
            {
                ann.DrawMarker(KeyPrefix + "point", t.Point, color, args.GetString("label", t.Label));
            }
            return Ok($"Highlighted {t.Label}.");
        }
    }

    /// <summary>get_object_info: position, size, tags and nearest neighbour of an object.</summary>
    public sealed class GetObjectInfoCommand : CommandBase
    {
        /// <inheritdoc />
        protected override CommandSchema BuildSchema() => new CommandSchema
        {
            Name = "get_object_info",
            Description = "Return where an object is (centre, box size, orientation), its tags and its nearest neighbouring object.",
        }
        .Arg("target", ArgType.String, true, "Object id, name or alias (\"it\" = last referenced object).")
        .Example("{\"target\":\"robot\"}");

        /// <inheritdoc />
        public override CommandResult Execute(CommandArgs args, CommandContext ctx)
        {
            if (!ctx.TryResolveObject(args.GetString("target"), out var o, out var err)) return Fail(err);
            CommandContext.Remember(o);
            Services.TryGet<ISceneScale>(out var scale);

            string Fmt(float units) => scale != null ? scale.FormatDistance(units) : $"{units:0.###} units";

            var data = new Dictionary<string, object>
            {
                ["id"] = o.id,
                ["display_name"] = o.displayName,
                ["aliases"] = o.aliases,
                ["tags"] = o.tags,
                ["center"] = CommandContext.Vec(o.center),
                ["size"] = CommandContext.Vec(o.size),
                ["rotation_xyzw"] = new List<float> { o.rotation.x, o.rotation.y, o.rotation.z, o.rotation.w },
                ["size_display"] = new Dictionary<string, string> { ["x"] = Fmt(o.size.x), ["y_height"] = Fmt(o.size.y), ["z"] = Fmt(o.size.z) },
                ["scale_calibrated"] = scale != null && scale.IsCalibrated,
                ["source"] = o.source,
                ["notes"] = o.notes,
            };

            var msg = $"{o.displayName} ({o.id}) is centred at ({o.center.x:0.###}, {o.center.y:0.###}, {o.center.z:0.###}) scene units; " +
                      $"box {Fmt(o.size.x)} x {Fmt(o.size.y)} (height) x {Fmt(o.size.z)}.";

            if (Services.TryGet<IMeasurementService>(out var ms) &&
                ms.TryMeasureToNearestSurface(o.id, out var near, out var nearId, out _))
            {
                data["nearest"] = new Dictionary<string, object> { ["id"] = nearId, ["distance_display"] = near.display, ["method"] = near.method };
                msg += $" Nearest: {nearId ?? "unlabeled surface"} at {near.display} ({near.method}).";
            }
            return Ok(msg, data);
        }
    }

    /// <summary>list_objects: list registry objects, optionally filtered by tag.</summary>
    public sealed class ListObjectsCommand : CommandBase
    {
        /// <inheritdoc />
        protected override CommandSchema BuildSchema() => new CommandSchema
        {
            Name = "list_objects",
            Description = "List the labeled objects in the scene, optionally only those with a tag.",
        }
        .Arg("tag", ArgType.String, false, "Only objects with this tag (e.g. \"equipment\", \"robot\").")
        .Example("{}");

        /// <inheritdoc />
        public override CommandResult Execute(CommandArgs args, CommandContext ctx)
        {
            if (!ctx.Require<IObjectRegistry>(out var reg, out var err)) return Fail(err);
            var tag = args.GetString("tag");
            var list = new List<object>();
            var names = new List<string>();
            foreach (var o in reg.All)
            {
                if (tag != null && (o.tags == null || !o.tags.Contains(tag))) continue;
                list.Add(new Dictionary<string, object> { ["id"] = o.id, ["display_name"] = o.displayName, ["tags"] = o.tags });
                names.Add(o.id);
            }
            var msg = names.Count == 0
                ? (tag == null ? "The registry is empty." : $"No objects with tag '{tag}'.")
                : $"{names.Count} object(s){(tag == null ? "" : $" tagged '{tag}'")}: {string.Join(", ", names)}.";
            return Ok(msg, new Dictionary<string, object> { ["objects"] = list });
        }
    }
}
