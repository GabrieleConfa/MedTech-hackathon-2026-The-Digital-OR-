// -----------------------------------------------------------------------------------------------
// NavigationCommands.cs  (module: Commands / Handlers)
//
// What:  Camera commands: look_at, fly_to, save_viewpoint.
// Why:   Lets JSON senders (console, socket, scripts) move the camera: "fly to the C-arm", "look at the robot",
//        "save this view as overview".
// How it connects: uses Core's ICameraNavigator (Navigation module) and the target resolution in
//        CommandContext. No reference to the Navigation module itself.
// Extend: e.g. an "orbit_around" command would call ICameraNavigator.SetMode + Focus.
// -----------------------------------------------------------------------------------------------
using DigitalOR.Core;
using UnityEngine;

namespace DigitalOR.Commands.Handlers
{
    /// <summary>look_at: turn the camera to face an object or point without moving it.</summary>
    public sealed class LookAtCommand : CommandBase
    {
        /// <inheritdoc />
        protected override CommandSchema BuildSchema() => new CommandSchema
        {
            Name = "look_at",
            Description = "Turn the camera (without moving it) to face an object or a point.",
        }
        .Arg("target", ArgType.Target, true, "Object to face, or a point [x, y, z].")
        .Arg("duration", ArgType.Number, false, "Transition time in seconds.", min: 0, max: 10, defaultValue: 1.0)
        .Example("{\"target\":\"robot\"}");

        /// <inheritdoc />
        public override CommandResult Execute(CommandArgs args, CommandContext ctx)
        {
            if (!ctx.Require<ICameraNavigator>(out var nav, out var err)) return Fail(err);
            if (!ctx.TryResolveTarget(args.GetToken("target"), out var t, out err)) return Fail(err);
            nav.LookAt(t.Point, args.GetFloat("duration", 1f));
            CommandContext.Remember(t.Object);
            return Ok($"Looking at {t.Label}.");
        }
    }

    /// <summary>fly_to: move the camera to frame an object/point, or to a saved viewpoint.</summary>
    public sealed class FlyToCommand : CommandBase
    {
        /// <inheritdoc />
        protected override CommandSchema BuildSchema() => new CommandSchema
        {
            Name = "fly_to",
            Description = "Smoothly move the camera so an object (or point) fills the view, or go to a saved viewpoint.",
        }
        .Arg("target", ArgType.Target, false, "Object or point to frame.")
        .Arg("viewpoint", ArgType.String, false, "Name of a saved viewpoint.")
        .Arg("duration", ArgType.Number, false, "Transition time in seconds.", min: 0, max: 10, defaultValue: 1.2)
        .OneOf("target", "viewpoint")
        .Example("{\"target\":\"c_arm\"}")
        .Example("{\"viewpoint\":\"overview\"}");

        /// <inheritdoc />
        public override CommandResult Execute(CommandArgs args, CommandContext ctx)
        {
            if (!ctx.Require<ICameraNavigator>(out var nav, out var err)) return Fail(err);
            float duration = args.GetFloat("duration", 1.2f);

            if (args.Has("viewpoint"))
            {
                var name = args.GetString("viewpoint");
                if (nav.GoToViewpoint(name, duration)) return Ok($"Flying to viewpoint '{name}'.");
                var known = nav.ViewpointNames.Count == 0 ? "(none saved yet)" : string.Join(", ", nav.ViewpointNames);
                return Fail($"No viewpoint named '{name}'. Saved viewpoints: {known}.");
            }

            if (!ctx.TryResolveTarget(args.GetToken("target"), out var t, out err)) return Fail(err);
            var bounds = t.Bounds;
            if (!t.IsObject && Services.TryGet<ISplatScene>(out var scene))
            {
                // A bare point has no size; frame a region of 10% of the scene around it.
                bounds = new Bounds(t.Point, Vector3.one * Mathf.Max(0.01f, scene.WorldBounds.size.magnitude * 0.1f));
            }
            nav.Focus(bounds, duration);
            CommandContext.Remember(t.Object);
            return Ok($"Flying to {t.Label}.");
        }
    }

    /// <summary>save_viewpoint: store the current camera pose under a name.</summary>
    public sealed class SaveViewpointCommand : CommandBase
    {
        /// <inheritdoc />
        protected override CommandSchema BuildSchema() => new CommandSchema
        {
            Name = "save_viewpoint",
            Description = "Save the current camera pose under a name so fly_to can return to it later.",
        }
        .Arg("name", ArgType.String, true, "Viewpoint name, e.g. \"overview\".")
        .Example("{\"name\":\"overview\"}");

        /// <inheritdoc />
        public override CommandResult Execute(CommandArgs args, CommandContext ctx)
        {
            if (!ctx.Require<ICameraNavigator>(out var nav, out var err)) return Fail(err);
            var name = args.GetString("name").Trim();
            nav.SaveViewpoint(name);
            return Ok($"Saved viewpoint '{name}'.", new System.Collections.Generic.Dictionary<string, object> { ["viewpoints"] = nav.ViewpointNames });
        }
    }
}
