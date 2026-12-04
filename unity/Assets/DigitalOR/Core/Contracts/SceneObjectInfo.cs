// -----------------------------------------------------------------------------------------------
// SceneObjectInfo.cs  (module: Core / Contracts)
//
// What:  The data record for one named thing in the operating room: "robot", "patient_table",
//        "c_arm", ... with an oriented bounding box (centre, size, rotation), tags and aliases.
// Why:   It is the shared vocabulary between the registry (stores them), the commands ("measure
//        robot to patient_table"), the proxy layer (builds colliders from the boxes) and the UI.
// How it connects: lives in Core so every module can read it; only the Registry module stores
//        and mutates the authoritative list (via IObjectRegistry).
// Extend: add a field here (it is [Serializable] and also round-trips through the registry JSON
//        DTO in DigitalOR.Registry.RegistryJson); update the JSON DTO too.
//
// Units and frames:
//  * All positions and sizes are in SCENE UNITS, in Unity WORLD space (left-handed, Y up).
//    Scene units are the reconstruction's arbitrary SfM units; convert with ISceneScale.
//  * `size` is the FULL edge length of the box along the object's local X/Y/Z axes (not the
//    half-extent), and `rotation` orients that box in world space.
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using UnityEngine;

namespace DigitalOR.Core
{
    /// <summary>
    /// A named, labeled object or region in the scene with an oriented bounding box.
    /// </summary>
    [Serializable]
    public sealed class SceneObjectInfo
    {
        /// <summary>Stable machine id, lowercase snake_case (e.g. "patient_table"). Unique in the registry.</summary>
        public string id;

        /// <summary>Human-readable name shown in the UI (e.g. "Patient table").</summary>
        public string displayName;

        /// <summary>Other names that should resolve to this object (e.g. "table", "OR table").</summary>
        public List<string> aliases = new();

        /// <summary>Free-form tags used for filtering (e.g. "robot", "equipment", "imaging").</summary>
        public List<string> tags = new();

        /// <summary>Box centre in world space, scene units.</summary>
        public Vector3 center;

        /// <summary>Full box edge lengths along the object's local axes, scene units.</summary>
        public Vector3 size = Vector3.one;

        /// <summary>Box orientation in world space. Identity means axis-aligned.</summary>
        public Quaternion rotation = Quaternion.identity;

        /// <summary>Where the record came from: "placeholder", "json", "socket", "segmentation", "manual"...</summary>
        public string source = "manual";

        /// <summary>Optional free text (e.g. how the box was obtained, confidence).</summary>
        public string notes;

        /// <summary>
        /// The axis-aligned box (in world space) that encloses the oriented box.
        /// Computed by transforming the 8 corners, so it is exact for any rotation.
        /// </summary>
        public Bounds WorldAabb
        {
            get
            {
                // Corners of the local box are center + R * (±size/2 per axis). The AABB of the
                // rotated box is the min/max over those 8 rotated corners.
                var half = size * 0.5f;
                var b = new Bounds(center, Vector3.zero);
                for (int i = 0; i < 8; i++)
                {
                    var local = new Vector3(
                        (i & 1) == 0 ? -half.x : half.x,
                        (i & 2) == 0 ? -half.y : half.y,
                        (i & 4) == 0 ? -half.z : half.z);
                    b.Encapsulate(center + rotation * local);
                }
                return b;
            }
        }

        /// <summary>
        /// True when <paramref name="query"/> names this object: id, display name or any alias,
        /// ignoring case, spaces, hyphens and underscores ("Patient Table" == "patient_table").
        /// </summary>
        /// <param name="query">A name from a command or typed by a user.</param>
        /// <returns>Whether the query refers to this object.</returns>
        public bool Matches(string query)
        {
            var q = Normalize(query);
            if (q.Length == 0) return false;
            if (Normalize(id) == q || Normalize(displayName) == q) return true;
            if (aliases == null) return false; // e.g. "aliases": null in a JSON file
            foreach (var a in aliases)
                if (Normalize(a) == q) return true;
            return false;
        }

        /// <summary>Lowercases and strips separators so different spellings of a name compare equal.</summary>
        /// <param name="s">Any name.</param>
        /// <returns>The normalized key (never null).</returns>
        public static string Normalize(string s)
        {
            if (string.IsNullOrWhiteSpace(s)) return string.Empty;
            var chars = new List<char>(s.Length);
            foreach (var c in s.Trim().ToLowerInvariant())
                if (c != ' ' && c != '_' && c != '-' && c != '.') chars.Add(c);
            return new string(chars.ToArray());
        }

        /// <summary>Returns a deep copy, so callers can edit without mutating the registry's record.</summary>
        /// <returns>An independent copy of this record.</returns>
        public SceneObjectInfo Clone() => new()
        {
            id = id,
            displayName = displayName,
            aliases = new List<string>(aliases ?? new List<string>()),
            tags = new List<string>(tags ?? new List<string>()),
            center = center,
            size = size,
            rotation = rotation,
            source = source,
            notes = notes,
        };

        /// <inheritdoc />
        public override string ToString() => $"{id} ({displayName}) center={center} size={size}";
    }
}
