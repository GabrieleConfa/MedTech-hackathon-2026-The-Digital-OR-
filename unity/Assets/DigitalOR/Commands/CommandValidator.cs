// -----------------------------------------------------------------------------------------------
// CommandValidator.cs  (module: Commands)
//
// What:  Checks a command's "args" against its CommandSchema: unknown arguments, missing required
//        ones, wrong types, values outside an enum or range, and exactly-one-of groups.
// Why:   Incoming JSON is untrusted input, whoever sends it. Validating against the declared
//        schema BEFORE running anything means handlers never see malformed data, and the error
//        messages tell the sender exactly what to fix.
// How it connects: CommandRegistry calls Validate for every call; on errors the command is not
//        executed and a failed CommandResult carries the messages.
// Extend: new ArgType -> add a case in CheckType.
// -----------------------------------------------------------------------------------------------
using System.Collections.Generic;
using System.Linq;
using Newtonsoft.Json.Linq;

namespace DigitalOR.Commands
{
    /// <summary>Validates command arguments against a <see cref="CommandSchema"/>.</summary>
    public static class CommandValidator
    {
        /// <summary>Validates <paramref name="args"/>; returns all problems found (empty = valid).</summary>
        /// <param name="schema">The command's schema.</param>
        /// <param name="args">The "args" object.</param>
        /// <returns>List of readable error messages.</returns>
        public static List<string> Validate(CommandSchema schema, JObject args)
        {
            var errors = new List<string>();
            args ??= new JObject();

            // Unknown keys are rejected rather than ignored: a misspelled argument ("too" instead of
            // "to") would otherwise silently change the meaning of the command.
            foreach (var prop in args.Properties())
            {
                if (schema.Find(prop.Name) == null)
                    errors.Add($"Unknown argument '{prop.Name}'. Allowed: {string.Join(", ", schema.Args.Select(a => a.Name))}.");
            }

            foreach (var spec in schema.Args)
            {
                bool present = args.TryGetValue(spec.Name, out var value) && value.Type != JTokenType.Null;
                if (!present)
                {
                    if (spec.Required) errors.Add($"Missing required argument '{spec.Name}' ({CommandSchema.TypeDescription(spec.Type)}).");
                    continue;
                }
                var typeError = CheckType(spec, value);
                if (typeError != null) errors.Add(typeError);
            }

            foreach (var group in schema.ExactlyOneOf)
            {
                int count = group.Count(n => args.TryGetValue(n, out var v) && v.Type != JTokenType.Null);
                if (count != 1)
                    errors.Add(count == 0
                        ? $"Give exactly one of: {string.Join(", ", group)}."
                        : $"Give only one of: {string.Join(", ", group)} (got {count}).");
            }
            return errors;
        }

        private static string CheckType(ArgSpec spec, JToken v)
        {
            string n = spec.Name;
            switch (spec.Type)
            {
                case ArgType.String:
                    if (v.Type != JTokenType.String) return $"'{n}' must be a string.";
                    if (spec.EnumValues != null && !spec.EnumValues.Contains((string)v))
                        return $"'{n}' must be one of: {string.Join(", ", spec.EnumValues)} (got '{(string)v}').";
                    if (string.IsNullOrWhiteSpace((string)v)) return $"'{n}' must not be empty.";
                    return null;

                case ArgType.Number:
                case ArgType.Integer:
                    if (spec.Type == ArgType.Integer && v.Type != JTokenType.Integer) return $"'{n}' must be an integer.";
                    if (v.Type != JTokenType.Integer && v.Type != JTokenType.Float) return $"'{n}' must be a number.";
                    double d = v.Value<double>();
                    if (double.IsNaN(d) || double.IsInfinity(d)) return $"'{n}' must be a finite number.";
                    if (spec.Min.HasValue && d < spec.Min.Value) return $"'{n}' must be >= {spec.Min.Value} (got {d}).";
                    if (spec.Max.HasValue && d > spec.Max.Value) return $"'{n}' must be <= {spec.Max.Value} (got {d}).";
                    return null;

                case ArgType.Boolean:
                    return v.Type == JTokenType.Boolean ? null : $"'{n}' must be true or false.";

                case ArgType.Vector3:
                    return IsVector3(v) ? null : $"'{n}' must be an array of 3 numbers [x, y, z].";

                case ArgType.StringList:
                    if (v is not JArray list) return $"'{n}' must be an array of strings.";
                    return list.All(t => t.Type == JTokenType.String) ? null : $"'{n}' must contain only strings.";

                case ArgType.Target:
                    if (v.Type == JTokenType.String) return string.IsNullOrWhiteSpace((string)v) ? $"'{n}' must not be empty." : null;
                    return IsVector3(v) ? null : $"'{n}' must be an object name (string) or a point [x, y, z].";
            }
            return null;
        }

        private static bool IsVector3(JToken v) =>
            v is JArray a && a.Count == 3 && a.All(t => t.Type == JTokenType.Integer || t.Type == JTokenType.Float);
    }
}
