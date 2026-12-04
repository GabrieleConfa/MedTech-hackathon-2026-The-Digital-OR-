// -----------------------------------------------------------------------------------------------
// NavigationConfig.cs  (module: Navigation)
//
// What:  ScriptableObject with camera speeds, sensitivities, transition timing and preset
//        viewpoints.
// Why:   Tuning the feel of the camera should not need code changes, and presets for the demo
//        ("overview", "robot close-up") belong in an asset that can differ per capture.
// How it connects: read by CameraNavigator only.
// Extend: add a field, read it in CameraNavigator.
//
// Units: speeds are in SCENE UNITS per second. Because SfM units are arbitrary, a fixed speed can
//        feel far too fast or too slow; autoSpeedFromScene derives the speed from the size of
//        the loaded scene instead.
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using UnityEngine;

namespace DigitalOR.Navigation
{
    /// <summary>A named camera pose stored in a config asset or saved at runtime.</summary>
    [Serializable]
    public sealed class ViewpointData
    {
        /// <summary>Viewpoint name (case-insensitive lookup).</summary>
        public string name;
        /// <summary>Camera position, world space, scene units.</summary>
        public Vector3 position;
        /// <summary>Camera orientation.</summary>
        public Quaternion rotation = Quaternion.identity;
    }

    /// <summary>Camera navigation tuning and preset viewpoints.</summary>
    [CreateAssetMenu(menuName = "Digital OR/Navigation Config", fileName = "NavigationConfig")]
    public sealed class NavigationConfig : ScriptableObject
    {
        /// <summary>Base fly speed in scene units per second (used when autoSpeedFromScene is off).</summary>
        [Header("Fly mode")]
        public float moveSpeed = 1.0f;

        /// <summary>Derive the base speed from the scene size (diagonal x autoSpeedFraction per second).</summary>
        public bool autoSpeedFromScene = true;

        /// <summary>Fraction of the scene diagonal travelled per second at speed multiplier 1.</summary>
        public float autoSpeedFraction = 0.15f;

        /// <summary>Multiplier while Shift is held.</summary>
        public float fastMultiplier = 4f;

        /// <summary>Multiplier while Ctrl is held (precise movement).</summary>
        public float slowMultiplier = 0.25f;

        /// <summary>Mouse-look sensitivity in degrees per mouse-axis unit.</summary>
        public float lookSensitivity = 2.5f;

        /// <summary>Invert vertical mouse look.</summary>
        public bool invertY = false;

        /// <summary>Orbit rotation sensitivity in degrees per mouse-axis unit.</summary>
        [Header("Orbit mode")]
        public float orbitSensitivity = 4f;

        /// <summary>Zoom step per scroll notch, as a fraction of the current orbit distance.</summary>
        public float zoomStep = 0.12f;

        /// <summary>Pan speed as a fraction of the orbit distance per mouse-axis unit.</summary>
        public float panSpeed = 0.02f;

        /// <summary>Default duration of fly-to / focus transitions in seconds.</summary>
        [Header("Transitions")]
        public float transitionSeconds = 1.2f;

        /// <summary>When focusing, how much larger than the object the framed area is.</summary>
        public float focusPadding = 1.0f;

        /// <summary>
        /// Set the camera's near/far clip planes from the scene size whenever the scene changes.
        /// A reconstruction's units are arbitrary, so fixed clip planes are either too short (the
        /// room is cut off) or too long (depth precision is wasted, floaters far away stay visible).
        /// </summary>
        [Header("Clip planes")]
        public bool adaptClipPlanes = true;

        /// <summary>Far clip = scene diagonal times this factor.</summary>
        public float farClipSceneMultiple = 10f;

        /// <summary>Near clip = scene diagonal times this fraction (kept between 0.0005 and 0.1 units).</summary>
        public float nearClipSceneFraction = 0.0002f;

        /// <summary>
        /// When a scene loads, start inside the room at ISplatScene's start pose (if it has one)
        /// instead of framing the whole scene from outside. A saved viewpoint named "start" still wins.
        /// </summary>
        [Header("Start")]
        public bool startInsideRoom = true;

        /// <summary>Downward tilt of the start view in degrees (0 = horizontal), so the furniture is in view.</summary>
        [Range(-45f, 45f)] public float startPitchDegrees = 10f;

        /// <summary>Viewpoints available at startup (in addition to those saved at runtime).</summary>
        [Header("Viewpoints")]
        public List<ViewpointData> presetViewpoints = new();

        /// <summary>Persist runtime-saved viewpoints (per reconstruction, see ISplatScene.SourceKey) to a JSON file in Application.persistentDataPath.</summary>
        public bool persistSavedViewpoints = true;
    }
}
