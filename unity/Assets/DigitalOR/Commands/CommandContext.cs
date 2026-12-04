// -----------------------------------------------------------------------------------------------
// CommandContext.cs  (module: Commands)
//
// What:  What a command handler gets besides its arguments: access to scene services (through
//        Core interfaces and Services) and shared helpers, most importantly target resolution
//        ("robot", "the C-arm", "it", or a point [x, y, z]).
// Why:   Every command that acts on "something" needs the same resolution rules and the same
//        error messages; putting them here keeps handlers short and consistent.
// How it connects: created by CommandRegistry for each command; handlers call
//        context.Require<IThing>(...) and context.TryResolveTarget(...).
// Extend: add helpers that several commands need (e.g. parsing colors) here.
// -----------------------------------------------------------------------------------------------
using System.Collections.Generic;
using DigitalOR.Core;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace DigitalOR.Commands
{
    /// <summary>A resolved command target: either a registry object or a free point.</summary>
    public readonly struct TargetRef
    {
        /// <summary>The object, or null when the target is a point.</summary>
        public readonly SceneObjectInfo Object;
        /// <summary>The point (object centre when the target is an object).</summary>
        public readonly Vector3 Point;

        /// <summary>Creates a target.</summary>
        /// <param name="obj">Object or null.</param>
        /// <param name="point">Point.</param>
        public TargetRef(SceneObjectInfo obj, Vector3 point) { Object = obj; Point = point; }

        /// <summary>True when the target is a registry object.</summary>
        public bool IsObject => Object != null;

        /// <summary>Short label for messages: the display name or the coordinates.</summary>
        public string Label => IsObject ? Object.displayName : $"point ({Point.x:0.###}, {Point.y:0.###}, {Point.z:0.###})";

        /// <summary>World-space bounds: the object's box, or a tiny box around the point.</summary>
        public Bounds Bounds => IsObject ? Object.WorldAabb : new Bounds(Point, Vector3.one * 0.05f);
    }

    /// <summary>Services and helpers available to command handlers.</summary>
    public sealed class CommandContext
    {
        /// <summary>Words that refer to the last referenced object (from SessionContext).</summary>
        public static readonly HashSet<string> Pronouns = new() { "it", "that", "this", "that object", "this object", "selected", "selection", "last", "the object" };

        /// <summary>Who sent the command ("console", "socket", "test").</summary>
        public string Origin { get; }

        /// <summary>Creates a context.</summary>
        /// <param name="origin">Origin label.</param>
        public CommandContext(string origin) => Origin = origin;

        /// <summary>Gets a required service or explains which module is missing.</summary>
        /// <typeparam name="T">Core contract type.</typeparam>
        /// <param name="service">The service.</param>
        /// <param name="error">Message when missing.</param>
        /// <returns>True when available.</returns>
        public bool Require<T>(out T service, out string error) where T : class
        {
            if (Services.TryGet(out service)) { error = null; return true; }
            error = $"This command needs {typeof(T).Name}, but no component in the scene provides it.";
            return false;
        }

        /// <summary>
        /// Resolves a Target token: a string names a registry object (id, name, alias, or a pronoun
        /// such as "it" for the last referenced object); an array [x, y, z] is a point.
        /// </summary>
        /// <param name="token">The argument token.</param>
        /// <param name="target">The resolved target.</param>
        /// <param name="error">Message on failure (lists known objects).</param>
        /// <returns>True on success.</returns>
        public bool TryResolveTarget(JToken token, out TargetRef target, out string error)
        {
            target = default;
            if (token is JArray a && a.Count == 3)
            {
                target = new TargetRef(null, new Vector3(a[0].Value<float>(), a[1].Value<float>(), a[2].Value<float>()));
                error = null;
                return true;
            }
            if (!TryResolveObject((string)token, out var info, out error)) return false;
            target = new TargetRef(info, info.center);
            return true;
        }

        /// <summary>Resolves an object name (or pronoun) to a registry record.</summary>
        /// <param name="name">Name, id, alias or pronoun.</param>
        /// <param name="info">The record.</param>
        /// <param name="error">Message on failure.</param>
        /// <returns>True on success.</returns>
        public bool TryResolveObject(string name, out SceneObjectInfo info, out string error)
        {
            info = null;
            if (!Require<IObjectRegistry>(out var reg, out error)) return false;
            var key = name?.Trim().ToLowerInvariant() ?? string.Empty;
            if (Pronouns.Contains(key))
            {
                var last = SessionContext.LastReferencedObjectId;
                if (string.IsNullOrEmpty(last) || !reg.TryResolve(last, out info))
                {
                    error = $"'{name}' refers to the last mentioned object, but no object has been referenced yet.";
                    return false;
                }
                error = null;
                return true;
            }
            if (reg.TryResolve(name, out info)) { error = null; return true; }
            error = $"Unknown object '{name}'. Known objects: {KnownIds(reg)}.";
            return false;
        }

        /// <summary>Comma-separated ids of all registry objects (for error messages).</summary>
        /// <param name="reg">The registry.</param>
        /// <returns>Id list.</returns>
        public static string KnownIds(IObjectRegistry reg)
        {
            var ids = new List<string>();
            foreach (var o in reg.All) ids.Add(o.id);
            return ids.Count == 0 ? "(none)" : string.Join(", ", ids);
        }

        /// <summary>Records <paramref name="info"/> as the last referenced object (for "it").</summary>
        /// <param name="info">The object (ignored when null).</param>
        public static void Remember(SceneObjectInfo info)
        {
            if (info != null) SessionContext.LastReferencedObjectId = info.id;
        }

        /// <summary>Parses a color name ("red") or HTML code ("#ff8800").</summary>
        /// <param name="text">Color text.</param>
        /// <param name="fallback">Color when null/invalid.</param>
        /// <returns>The color.</returns>
        public static Color ParseColor(string text, Color fallback)
        {
            if (string.IsNullOrWhiteSpace(text)) return fallback;
            switch (text.Trim().ToLowerInvariant())
            {
                case "red": return new Color(1f, 0.25f, 0.2f);
                case "green": return new Color(0.2f, 1f, 0.35f);
                case "blue": return new Color(0.3f, 0.5f, 1f);
                case "yellow": return new Color(1f, 0.9f, 0.15f);
                case "orange": return new Color(1f, 0.6f, 0.1f);
                case "magenta": return new Color(1f, 0.3f, 0.9f);
                case "cyan": return new Color(0.1f, 0.9f, 1f);
                case "white": return Color.white;
            }
            return ColorUtility.TryParseHtmlString(text.Trim(), out var c) ? c : fallback;
        }

        /// <summary>Builds a JSON-friendly [x, y, z] list rounded to 4 decimals.</summary>
        /// <param name="v">Vector.</param>
        /// <returns>List of three numbers.</returns>
        public static List<float> Vec(Vector3 v) => new() { Round(v.x), Round(v.y), Round(v.z) };

        private static float Round(float f) => Mathf.Round(f * 10000f) / 10000f;
    }
}
