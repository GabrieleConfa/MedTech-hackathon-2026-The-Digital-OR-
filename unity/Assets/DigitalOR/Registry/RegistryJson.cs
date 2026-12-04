// -----------------------------------------------------------------------------------------------
// RegistryJson.cs  (module: Registry)
//
// What:  Parsing and writing of the registry JSON format (version 1), with strict, friendly
//        validation. Pure functions: no scene access except the optional frame transform.
// Why:   The Python pipeline and the socket send this format. Clear error messages ("object 2:
//        'center' must be an array of 3 numbers") save time when integrating.
// How it connects: ObjectRegistry.TryLoadJson / ToJson call these functions.
// Extend: add a field -> read it in ParseObject, write it in Write, add it to SceneObjectInfo,
//        and document it in docs/ARCHITECTURE.md ("Registry JSON").
//
// Format (version 1):
//   {
//     "version": 1,
//     "frame": "unity_world" | "reconstruction",   // optional, default "unity_world"
//     "replace_all": false,                         // optional
//     "objects": [
//       { "id": "robot", "display_name": "Robot arm", "aliases": ["arm"], "tags": ["robot"],
//         "center": [x, y, z], "size": [sx, sy, sz],
//         "rotation_xyzw": [x, y, z, w]    OR  "rotation_wxyz": [w, x, y, z]
//                                          OR  "rotation_euler_deg": [rx, ry, rz],
//         "notes": "from SAM masks, 412 Gaussians" }
//     ]
//   }
//
// Frames and units (important):
//   * "unity_world": values are already Unity world coordinates in scene units.
//   * "reconstruction": values are in the .ply / COLMAP frame, exactly as the Python pipeline
//     computed them. They are converted with ISplatScene.ReconstructionFrame (which applies the
//     Y-down to Y-up flip etc.): centre via TransformPoint, rotation by pre-multiplying the
//     frame's world rotation, size by the frame's (absolute) scale.
//   * Quaternion component order is a classic bug source: scipy's Rotation.as_quat() returns
//     x,y,z,w (scalar LAST) by default, while COLMAP and many papers write w,x,y,z (scalar
//     FIRST). The key name must say which one, so a bare "rotation" key is rejected.
//   * Why the quaternion values can be used unchanged in the reconstruction frame: the splat
//     package copies .ply coordinates into Unity unchanged, so a rotation matrix that maps
//     reconstruction coordinates in Python maps the same numbers in Unity's local frame; the
//     quaternion -> matrix formula is the same in both. (A handedness mirror, if ever applied via
//     SplatConfig.mirrorX, is part of the frame transform, not of the quaternion.)
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using DigitalOR.Core;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace DigitalOR.Registry
{
    /// <summary>Reads and writes the registry JSON format (version 1).</summary>
    public static class RegistryJson
    {
        /// <summary>The format version this code reads and writes.</summary>
        public const int Version = 1;

        /// <summary>Result of parsing a registry document.</summary>
        public sealed class ParseResult
        {
            /// <summary>Parsed objects, in Unity world space.</summary>
            public List<SceneObjectInfo> objects = new();
            /// <summary>Value of "replace_all" in the document.</summary>
            public bool replaceAll;
        }

        /// <summary>
        /// Parses a registry document. Never throws; returns false with a readable error instead.
        /// </summary>
        /// <param name="json">Document text.</param>
        /// <param name="source">Label stored in each record's source field.</param>
        /// <param name="reconstructionFrame">Transform for "frame": "reconstruction" (may be null if unused).</param>
        /// <param name="result">Parsed data.</param>
        /// <param name="error">Readable error on failure.</param>
        /// <returns>True on success.</returns>
        public static bool TryParse(string json, string source, Transform reconstructionFrame, out ParseResult result, out string error)
        {
            // Wrong JSON types (e.g. "id": {} or "display_name": [1]) make Newtonsoft's casts throw;
            // report them as a parse error instead of letting the exception escape.
            try
            {
                return TryParseCore(json, source, reconstructionFrame, out result, out error);
            }
            catch (Exception e) when (e is ArgumentException || e is InvalidCastException || e is FormatException || e is OverflowException || e is JsonException)
            {
                result = new ParseResult();
                error = "Registry JSON has a value of the wrong type: " + e.Message;
                return false;
            }
        }

        private static bool TryParseCore(string json, string source, Transform reconstructionFrame, out ParseResult result, out string error)
        {
            result = new ParseResult();
            JObject root;
            try
            {
                root = JObject.Parse(json ?? string.Empty);
            }
            catch (JsonException e)
            {
                error = $"Registry JSON is not valid JSON: {e.Message}";
                return false;
            }

            var version = root["version"];
            if (version == null || version.Type != JTokenType.Integer || version.Value<int>() != Version)
            {
                error = $"Registry JSON must have \"version\": {Version}.";
                return false;
            }

            var frame = (string)root["frame"] ?? "unity_world";
            if (frame != "unity_world" && frame != "reconstruction")
            {
                error = $"Unknown \"frame\": '{frame}'. Use \"unity_world\" or \"reconstruction\".";
                return false;
            }
            if (frame == "reconstruction" && reconstructionFrame == null)
            {
                error = "\"frame\": \"reconstruction\" needs a loaded splat scene to convert coordinates.";
                return false;
            }

            result.replaceAll = root["replace_all"]?.Type == JTokenType.Boolean && root["replace_all"].Value<bool>();

            if (root["objects"] is not JArray arr)
            {
                error = "Registry JSON needs an \"objects\" array.";
                return false;
            }

            var seen = new HashSet<string>();
            for (int i = 0; i < arr.Count; i++)
            {
                if (arr[i] is not JObject o) { error = $"objects[{i}] must be an object."; return false; }
                if (!TryParseObject(o, i, source, frame == "reconstruction" ? reconstructionFrame : null, out var info, out error)) return false;
                if (!seen.Add(info.id)) { error = $"objects[{i}]: duplicate id '{info.id}'."; return false; }
                result.objects.Add(info);
            }
            error = null;
            return true;
        }

        private static bool TryParseObject(JObject o, int i, string source, Transform frame, out SceneObjectInfo info, out string error)
        {
            info = null;
            var id = (string)o["id"];
            if (string.IsNullOrWhiteSpace(id)) { error = $"objects[{i}]: \"id\" (string) is required."; return false; }

            if (!TryVector(o["center"], 3, out var c)) { error = $"objects[{i}] '{id}': \"center\" must be an array of 3 numbers."; return false; }
            if (!TryVector(o["size"], 3, out var sz)) { error = $"objects[{i}] '{id}': \"size\" must be an array of 3 numbers."; return false; }
            if (sz[0] < 0 || sz[1] < 0 || sz[2] < 0) { error = $"objects[{i}] '{id}': \"size\" values must be >= 0."; return false; }

            if (o["rotation"] != null)
            {
                error = $"objects[{i}] '{id}': ambiguous \"rotation\". Use \"rotation_xyzw\" (scipy default), \"rotation_wxyz\" (COLMAP) or \"rotation_euler_deg\".";
                return false;
            }

            var rot = Quaternion.identity;
            if (o["rotation_xyzw"] != null)
            {
                if (!TryVector(o["rotation_xyzw"], 4, out var q)) { error = $"objects[{i}] '{id}': \"rotation_xyzw\" must be 4 numbers."; return false; }
                rot = new Quaternion(q[0], q[1], q[2], q[3]);
            }
            else if (o["rotation_wxyz"] != null)
            {
                if (!TryVector(o["rotation_wxyz"], 4, out var q)) { error = $"objects[{i}] '{id}': \"rotation_wxyz\" must be 4 numbers."; return false; }
                rot = new Quaternion(q[1], q[2], q[3], q[0]); // reorder: Unity's constructor is (x, y, z, w)
            }
            else if (o["rotation_euler_deg"] != null)
            {
                if (!TryVector(o["rotation_euler_deg"], 3, out var e)) { error = $"objects[{i}] '{id}': \"rotation_euler_deg\" must be 3 numbers."; return false; }
                rot = Quaternion.Euler(e[0], e[1], e[2]); // Unity order: Z, then X, then Y
            }

            // Quaternions must have unit length to be rotations; normalize and reject zeros.
            float mag = Mathf.Sqrt(rot.x * rot.x + rot.y * rot.y + rot.z * rot.z + rot.w * rot.w);
            if (mag < 1e-6f) { error = $"objects[{i}] '{id}': rotation quaternion has zero length."; return false; }
            rot = new Quaternion(rot.x / mag, rot.y / mag, rot.z / mag, rot.w / mag);

            var center = new Vector3(c[0], c[1], c[2]);
            var size = new Vector3(sz[0], sz[1], sz[2]);
            if (frame != null)
            {
                // Reconstruction frame -> Unity world. Size uses the absolute frame scale, because a
                // mirror (negative scale) flips direction but not length.
                center = frame.TransformPoint(center);
                rot = frame.rotation * rot;
                var ls = frame.lossyScale;
                size = Vector3.Scale(size, new Vector3(Mathf.Abs(ls.x), Mathf.Abs(ls.y), Mathf.Abs(ls.z)));
            }

            info = new SceneObjectInfo
            {
                id = id.Trim(),
                displayName = (string)o["display_name"] ?? id.Trim(),
                aliases = StringList(o["aliases"]),
                tags = StringList(o["tags"]),
                center = center,
                size = size,
                rotation = rot,
                source = source,
                notes = (string)o["notes"],
            };
            error = null;
            return true;
        }

        /// <summary>Serializes objects to a version-1 document in the "unity_world" frame.</summary>
        /// <param name="objects">Objects to write.</param>
        /// <returns>Indented JSON text.</returns>
        public static string Write(IEnumerable<SceneObjectInfo> objects)
        {
            var arr = new JArray();
            foreach (var o in objects)
            {
                arr.Add(new JObject
                {
                    ["id"] = o.id,
                    ["display_name"] = o.displayName,
                    ["aliases"] = new JArray(o.aliases ?? new List<string>()),
                    ["tags"] = new JArray(o.tags ?? new List<string>()),
                    ["center"] = new JArray(Round(o.center.x), Round(o.center.y), Round(o.center.z)),
                    ["size"] = new JArray(Round(o.size.x), Round(o.size.y), Round(o.size.z)),
                    ["rotation_xyzw"] = new JArray(Round(o.rotation.x), Round(o.rotation.y), Round(o.rotation.z), Round(o.rotation.w)),
                    ["source"] = o.source,
                    ["notes"] = o.notes,
                });
            }
            return new JObject { ["version"] = Version, ["frame"] = "unity_world", ["objects"] = arr }.ToString(Formatting.Indented);
        }

        private static double Round(float v) => Math.Round(v, 5);

        private static bool TryVector(JToken t, int n, out float[] v)
        {
            v = null;
            if (t is not JArray a || a.Count != n) return false;
            v = new float[n];
            for (int k = 0; k < n; k++)
            {
                if (a[k].Type != JTokenType.Float && a[k].Type != JTokenType.Integer) return false;
                v[k] = a[k].Value<float>();
                if (float.IsNaN(v[k]) || float.IsInfinity(v[k])) return false;
            }
            return true;
        }

        private static List<string> StringList(JToken t)
        {
            var list = new List<string>();
            if (t is JArray a)
                foreach (var x in a)
                    if (x.Type == JTokenType.String && !string.IsNullOrWhiteSpace((string)x)) list.Add(((string)x).Trim());
            return list;
        }
    }
}
