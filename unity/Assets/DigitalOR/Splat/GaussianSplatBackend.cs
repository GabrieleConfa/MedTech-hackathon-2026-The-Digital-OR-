// -----------------------------------------------------------------------------------------------
// GaussianSplatBackend.cs  (module: Splat)
//
// What:  ISplatBackend implemented with aras-p/UnityGaussianSplatting v2.0.0
//        (package org.nesnausk.gaussian-splatting, MIT license).
// Why:   This is the ONLY file that uses the package's types, so swapping or upgrading the
//        renderer only touches this file.
// How it connects: SplatSceneHost creates it on a child GameObject and polls it.
//
// Package facts this relies on (read from the package source, v2.0.0, Runtime/GaussianSplatRenderer.cs):
//  * GaussianSplatRenderer.m_SourcePath: "Path relative to StreamingAssets or current directory,
//    an absolute path, or a URL". Supported formats: binary 3DGS .ply (float properties) and .spz.
//  * Loading is asynchronous: Reload() starts it, the component's own Update() advances it in
//    Play Mode (in Edit Mode it hooks EditorApplication.update). isLoading / loadError report state.
//  * splatCount, localBounds are valid after loading. Bounds are in the component's local space.
//  * m_SplatScale / m_OpacityScale / m_SHOrder are plain public fields read every frame.
//  * Rendering needs compute shaders and D3D12/Vulkan/Metal (DX11 will not work).
//  * Built-in render pipeline: the package hooks Camera.onPreCull itself; no setup needed.
//    URP/HDRP would need the package's renderer feature / custom pass (see its docs).
//  * Local files are read with Unity's AsyncReadManager (Runtime/GaussianSplatLoadOperation.cs);
//    URLs go through UnityWebRequest into memory and never use AsyncReadManager.
//
// Player fallback (2026-12-04): in a Windows development build the local read failed with
// "Could not read PLY vertex data" for a file that loads fine in the Editor (cause not found:
// AsyncReadManager behaves differently in the player). So in a PLAYER a local file is loaded
// directly as a file:// URL, i.e. through the package's UnityWebRequest path (verified: the build
// then loads all 660,595 Gaussians). Loading it locally first and retrying worked too, but the
// package logs the failed attempt as an error, which a development build shows on screen. The
// Editor keeps the fast local path and retries once as a URL only if it fails. The URL path
// reads the whole file into memory once, which is fine for files of a few hundred MB.
// -----------------------------------------------------------------------------------------------
using System;
using System.IO;
using GaussianSplatting.Runtime;
using UnityEngine;

namespace DigitalOR.Splat
{
    /// <summary>
    /// <see cref="ISplatBackend"/> implemented with the GaussianSplatRenderer component of the
    /// UnityGaussianSplatting package.
    /// </summary>
    public sealed class GaussianSplatBackend : ISplatBackend
    {
        private readonly GaussianSplatRenderer m_Renderer;
        private string m_RetryUrl; // file:// URL to retry with when the local read fails, or null

        /// <summary>Adds a GaussianSplatRenderer to <paramref name="host"/> and wraps it.</summary>
        /// <param name="host">GameObject that will carry the renderer component.</param>
        public GaussianSplatBackend(GameObject host)
        {
            m_Renderer = host.GetComponent<GaussianSplatRenderer>();
            if (m_Renderer == null) m_Renderer = host.AddComponent<GaussianSplatRenderer>();
        }

        /// <inheritdoc />
        public bool IsLoading
        {
            get
            {
                if (m_Renderer == null) return false;
                if (m_Renderer.isLoading) return true;
                // The local load finished with an error: retry once through the URL path. The host
                // polls IsLoading every frame, so this is where the retry starts.
                if (m_RetryUrl != null && !string.IsNullOrEmpty(m_Renderer.loadError))
                {
                    var url = m_RetryUrl;
                    m_RetryUrl = null;
                    Debug.LogWarning($"[Splat] Local read failed ({m_Renderer.loadError}); retrying as {url}.");
                    m_Renderer.m_SourcePath = url;
                    m_Renderer.Reload();
                    return true;
                }
                return false;
            }
        }

        /// <inheritdoc />
        public string Error => m_Renderer != null ? m_Renderer.loadError : "renderer missing";

        /// <inheritdoc />
        public int Count => m_Renderer != null && m_Renderer.HasValidRenderSetup ? m_Renderer.splatCount : 0;

        /// <inheritdoc />
        public Bounds LocalBounds => m_Renderer != null ? m_Renderer.localBounds : default;

        /// <inheritdoc />
        public Transform Transform => m_Renderer != null ? m_Renderer.transform : null;

        /// <inheritdoc />
        public void Load(string path)
        {
            if (m_Renderer == null) return;
            var url = LocalFileUrl(path);
            if (url != null && !Application.isEditor)
            {
                // Player: skip the local read that fails there (see the header).
                m_Renderer.m_SourcePath = url;
                m_RetryUrl = null;
            }
            else
            {
                m_Renderer.m_SourcePath = path ?? string.Empty;
                m_RetryUrl = url;
            }
            // Reload() disposes the previous GPU buffers and starts the async load operation.
            // It also logs its own error (and sets loadError) when the file is missing or invalid.
            m_Renderer.Reload();
        }

        // file:// URL of an existing local file (absolute, or relative to StreamingAssets), else null.
        private static string LocalFileUrl(string path)
        {
            if (string.IsNullOrWhiteSpace(path) || path.Contains("://")) return null;
            try
            {
                var full = Path.IsPathRooted(path) ? path : Path.Combine(Application.streamingAssetsPath, path);
                return File.Exists(full) ? new Uri(Path.GetFullPath(full)).AbsoluteUri : null;
            }
            catch (Exception) { return null; }
        }

        /// <inheritdoc />
        public void ApplyRenderSettings(SplatConfig config)
        {
            if (m_Renderer == null || config == null) return;
            m_Renderer.m_SplatScale = config.splatScale;
            m_Renderer.m_OpacityScale = config.opacityScale;
            m_Renderer.m_SHOrder = config.shOrder;
        }
    }
}
