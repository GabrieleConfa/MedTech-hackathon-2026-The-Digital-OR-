// -----------------------------------------------------------------------------------------------
// SceneCommands.cs  (module: Commands / Handlers)
//
// What:  create_proxy_mesh, load_splat, set_min_opacity and set_highlight.
// Why:   Proxy geometry (invisible colliders) is needed for picking and precise distances; it can
//        be created on demand. load_splat wires a newly trained .ply into the running app.
// How it connects: IProxyGeometry (Proxy module), ISplatScene, ISplatCleaning and ISceneHighlights (Splat module).
// Extend: e.g. "set_splat_quality" would add arguments for SH order / splat size.
// -----------------------------------------------------------------------------------------------
using System.Collections.Generic;
using DigitalOR.Core;

namespace DigitalOR.Commands.Handlers
{
    /// <summary>create_proxy_mesh: build invisible collision geometry for picking and distances.</summary>
    public sealed class CreateProxyMeshCommand : CommandBase
    {
        /// <inheritdoc />
        protected override CommandSchema BuildSchema() => new CommandSchema
        {
            Name = "create_proxy_mesh",
            Description = "Create invisible proxy collision geometry used for picking and distances: 'boxes' (one box per labeled object), 'voxels' (voxel grid from the splat point cloud) or 'mesh' (import an OBJ produced offline, e.g. by Open3D).",
        }
        .Arg("mode", ArgType.String, false, "What to build.", enumValues: new[] { "boxes", "voxels", "mesh" }, defaultValue: "boxes")
        .Arg("voxel_size", ArgType.Number, false, "Voxel edge length in scene units (voxels mode). Default from config.", min: 1e-6)
        .Arg("path", ArgType.String, false, "OBJ file for 'mesh' (absolute or relative to StreamingAssets), or a .ply point cloud for 'voxels'.")
        .Arg("replace", ArgType.Boolean, false, "Remove existing proxy geometry first.", defaultValue: true)
        .Arg("show", ArgType.Boolean, false, "Draw the proxies as a debug wireframe.", defaultValue: false)
        .Example("{\"mode\":\"boxes\"}")
        .Example("{\"mode\":\"voxels\",\"voxel_size\":0.05}");

        /// <inheritdoc />
        public override CommandResult Execute(CommandArgs args, CommandContext ctx)
        {
            if (!ctx.Require<IProxyGeometry>(out var proxy, out var err)) return Fail(err);
            var mode = args.GetString("mode", "boxes") switch
            {
                "voxels" => ProxyBuildMode.VoxelsFromPointCloud,
                "mesh" => ProxyBuildMode.ImportedMesh,
                _ => ProxyBuildMode.RegistryBoxes,
            };
            if (mode == ProxyBuildMode.ImportedMesh && !args.Has("path")) return Fail("mode 'mesh' needs a 'path' to an OBJ file.");

            var req = new ProxyBuildRequest
            {
                mode = mode,
                voxelSize = args.GetFloat("voxel_size", 0f),
                path = args.GetString("path"),
                replaceExisting = args.GetBool("replace", true),
            };
            if (!proxy.TryBuild(req, out var message)) return Fail(message);
            if (args.Has("show")) proxy.DebugVisible = args.GetBool("show");
            return Ok(message, new Dictionary<string, object> { ["collider_count"] = proxy.ColliderCount });
        }
    }

    /// <summary>load_splat: load a .ply/.spz reconstruction (or go back to the placeholder).</summary>
    public sealed class LoadSplatCommand : CommandBase
    {
        /// <inheritdoc />
        protected override CommandSchema BuildSchema() => new CommandSchema
        {
            Name = "load_splat",
            Description = "Load a Gaussian splat file (.ply or .spz): absolute path, path relative to StreamingAssets, or URL. Use \"placeholder\" to show the placeholder room.",
        }
        .Arg("path", ArgType.String, true, "File path or URL, or \"placeholder\".")
        .Example("{\"path\":\"Splats/or_scene.ply\"}");

        /// <inheritdoc />
        public override CommandResult Execute(CommandArgs args, CommandContext ctx)
        {
            if (!ctx.Require<ISplatScene>(out var scene, out var err)) return Fail(err);
            var path = args.GetString("path").Trim();
            scene.Load(path.Equals("placeholder", System.StringComparison.OrdinalIgnoreCase) ? string.Empty : path);
            if (!string.IsNullOrEmpty(scene.LoadError)) return Fail(scene.LoadError);
            return Ok(scene.IsLoading ? $"Loading '{path}'... (watch the log for completion)" : $"Showing '{path}'.");
        }
    }

    /// <summary>set_min_opacity: hide the Gaussians below an opacity threshold (runtime cleaning, per file).</summary>
    public sealed class SetMinOpacityCommand : CommandBase
    {
        /// <inheritdoc />
        protected override CommandSchema BuildSchema() => new CommandSchema
        {
            Name = "set_min_opacity",
            Description = "Hide the nearly transparent Gaussians (haze) below an opacity threshold. The renderer shows a filtered copy; the .ply itself is not changed. Remembered per file. 0 shows the file unfiltered. Lower the value if walls get holes.",
        }
        .Arg("min_opacity", ArgType.Number, true, "Opacity threshold, 0..1 (e.g. 0.02).", min: 0, max: 1)
        .Example("{\"min_opacity\":0.02}")
        .Example("{\"min_opacity\":0}");

        /// <inheritdoc />
        public override CommandResult Execute(CommandArgs args, CommandContext ctx)
        {
            if (!ctx.Require<ISplatCleaning>(out var clean, out var err)) return Fail(err);
            float t = args.GetFloat("min_opacity");
            if (!clean.TryApply(t, out var message)) return Fail(message);
            var data = new Dictionary<string, object>();
            if (clean.Available)
            {
                data["kept"] = clean.CountKept(t);
                data["total"] = clean.TotalCount;
            }
            return Ok(message, data);
        }
    }

    /// <summary>set_highlight: paint (or stop painting) a segmented object in its colour.</summary>
    public sealed class SetHighlightCommand : CommandBase
    {
        /// <inheritdoc />
        protected override CommandSchema BuildSchema() => new CommandSchema
        {
            Name = "set_highlight",
            Description = "Paint a segmented object (from the SAM 3 segmentation, SplatConfig.highlightManifestPath) in its colour, or stop painting it. The renderer reloads a recoloured copy; the .ply itself is not changed. Without arguments it lists the objects.",
        }
        .Arg("object", ArgType.String, false, "Object id, name or prompt (e.g. \"robot_arm\"), or \"all\".")
        .Arg("enabled", ArgType.Boolean, false, "Paint it (true, default) or not (false).", defaultValue: true)
        .Example("{\"object\":\"robot_arm\",\"enabled\":true}")
        .Example("{\"object\":\"all\",\"enabled\":false}")
        .Example("{}");

        /// <inheritdoc />
        public override CommandResult Execute(CommandArgs args, CommandContext ctx)
        {
            if (!ctx.Require<ISceneHighlights>(out var hl, out var err)) return Fail(err);
            var objects = new List<object>();
            foreach (var o in hl.Objects)
                objects.Add(new Dictionary<string, object> { ["id"] = o.Id, ["prompt"] = o.Prompt, ["count"] = o.Count, ["enabled"] = o.Enabled });
            var name = args.GetString("object");
            if (string.IsNullOrWhiteSpace(name))
                return hl.Available ? Ok($"{objects.Count} highlight object(s)", new Dictionary<string, object> { ["objects"] = objects })
                                    : Fail(hl.Status ?? "no highlight set configured (SplatConfig.highlightManifestPath)");
            if (!hl.SetEnabled(name, args.GetBool("enabled", true), out var message)) return Fail(message);
            return Ok(message);
        }
    }
}
