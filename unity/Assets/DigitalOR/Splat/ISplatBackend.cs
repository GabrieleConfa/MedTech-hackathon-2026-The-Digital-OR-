// -----------------------------------------------------------------------------------------------
// ISplatBackend.cs  (module: Splat)
//
// What:  The internal seam between our code and a concrete Gaussian splat renderer.
// Why:   The requirement is "keep the splat package behind a thin wrapper so we can swap the
//        renderer later". Only GaussianSplatBackend.cs touches the package's types
//        (GaussianSplatting.Runtime.*). Everything else in this module talks to ISplatBackend,
//        and everything outside the module talks to Core's ISplatScene.
// Extend: to try another renderer (a different 3DGS package, a point-cloud fallback, a mesh),
//        implement this interface in a new class and return it from SplatSceneHost.CreateBackend.
// -----------------------------------------------------------------------------------------------
using UnityEngine;

namespace DigitalOR.Splat
{
    /// <summary>Minimal surface a splat renderer must offer to <see cref="SplatSceneHost"/>.</summary>
    public interface ISplatBackend
    {
        /// <summary>True while a file is loading.</summary>
        bool IsLoading { get; }

        /// <summary>Last error, or null.</summary>
        string Error { get; }

        /// <summary>Number of splats currently uploaded (0 when nothing is rendering).</summary>
        int Count { get; }

        /// <summary>Bounds of the splats in the backend object's LOCAL space.</summary>
        Bounds LocalBounds { get; }

        /// <summary>Transform of the object that renders the splats (local bounds are relative to it).</summary>
        Transform Transform { get; }

        /// <summary>Starts loading a file. An empty path unloads.</summary>
        /// <param name="path">Absolute path, path relative to StreamingAssets, or URL.</param>
        void Load(string path);

        /// <summary>Applies visual settings (size, opacity, SH order).</summary>
        /// <param name="config">The config to read.</param>
        void ApplyRenderSettings(SplatConfig config);
    }
}
