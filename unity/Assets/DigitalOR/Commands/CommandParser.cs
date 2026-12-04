// -----------------------------------------------------------------------------------------------
// CommandParser.cs  (module: Commands)
//
// What:  Turns text that should contain a command envelope into a list of (command, args) calls,
//        tolerating common wrapping around it (markdown code fences, a sentence before the JSON).
// Why:   Text from a human or an external tool may arrive as ```json { ... } ``` or "Run: {...}".
//        Extracting the JSON value is cheap and makes the system robust, while everything else
//        stays strict: the envelope
//        must have the right version and shape, and each command is validated afterwards.
// How it connects: CommandRegistry.Execute calls TryParse, then validates and runs each call.
// Extend: a new envelope version -> bump SupportedVersions and handle differences here.
//
// Accepted envelopes (schema version 1):
//   {"version":1, "command":"measure_distance", "args":{"from":"robot","to":"patient_table"}}
//   {"version":1, "commands":[{"command":"...","args":{...}}, ...], "reply":"optional text"}
//   [ {"version":1,"command":...}, {"version":1,"command":...} ]          (array of envelopes)
// "args" may be omitted (= no arguments). "reply" is optional free text for the user (an answer
// or a clarifying question); an envelope may contain only a reply and an empty command list.
// -----------------------------------------------------------------------------------------------
using System.Collections.Generic;
using System.IO;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace DigitalOR.Commands
{
    /// <summary>One parsed command call.</summary>
    public sealed class CommandCall
    {
        /// <summary>Command name.</summary>
        public string Name;
        /// <summary>The "args" object (never null).</summary>
        public JObject Args;
    }

    /// <summary>Parses command envelopes.</summary>
    public static class CommandParser
    {
        /// <summary>The envelope schema version accepted.</summary>
        public const int SchemaVersion = 1;

        /// <summary>Maximum number of commands in one envelope (guards against runaway output).</summary>
        public const int MaxCommands = 20;

        /// <summary>
        /// Parses <paramref name="text"/> into calls. Never throws.
        /// </summary>
        /// <param name="text">Raw text (JSON, possibly wrapped in fences or prose).</param>
        /// <param name="calls">Parsed calls in order.</param>
        /// <param name="reply">Optional "reply" text, or null.</param>
        /// <param name="cleanJson">The extracted JSON text (for logging).</param>
        /// <param name="error">Readable error on failure.</param>
        /// <returns>True on success.</returns>
        public static bool TryParse(string text, out List<CommandCall> calls, out string reply, out string cleanJson, out string error)
        {
            calls = new List<CommandCall>();
            reply = null;
            cleanJson = null;

            if (!TryExtractJson(text, out var token, out error)) return false;
            cleanJson = token.ToString(Formatting.None);

            if (token is JArray envelopes)
            {
                if (envelopes.Count == 0) { error = "Empty array: expected one or more command envelopes."; return false; }
                foreach (var env in envelopes)
                {
                    if (env is not JObject o) { error = "Each array element must be a command envelope object."; return false; }
                    if (!ParseEnvelope(o, calls, ref reply, out error)) return false;
                }
            }
            else if (token is JObject obj)
            {
                if (!ParseEnvelope(obj, calls, ref reply, out error)) return false;
            }
            else
            {
                error = "Expected a JSON object or array.";
                return false;
            }

            if (calls.Count > MaxCommands) { error = $"Too many commands ({calls.Count}); the limit is {MaxCommands}."; return false; }
            if (calls.Count == 0 && string.IsNullOrWhiteSpace(reply)) { error = "The envelope contains no commands and no reply."; return false; }
            error = null;
            return true;
        }

        private static bool ParseEnvelope(JObject env, List<CommandCall> calls, ref string reply, out string error)
        {
            var v = env["version"];
            if (v == null) { error = $"Missing \"version\" (expected {SchemaVersion})."; return false; }
            // Compare the text, not Value<int>(): a huge integer would throw an OverflowException.
            if (v.Type != JTokenType.Integer || v.ToString() != SchemaVersion.ToString())
            {
                error = $"Unsupported version {v}. This app understands version {SchemaVersion}.";
                return false;
            }

            if (env["reply"] != null && env["reply"].Type == JTokenType.String)
                reply = string.IsNullOrEmpty(reply) ? (string)env["reply"] : reply + "\n" + (string)env["reply"];

            bool hasSingle = env["command"] != null, hasList = env["commands"] != null;
            if (hasSingle && hasList) { error = "Use either \"command\" or \"commands\", not both."; return false; }

            if (hasSingle) return ParseCall(env, calls, out error);
            if (hasList)
            {
                if (env["commands"] is not JArray list) { error = "\"commands\" must be an array."; return false; }
                foreach (var c in list)
                {
                    if (c is not JObject co) { error = "Each entry of \"commands\" must be an object."; return false; }
                    if (!ParseCall(co, calls, out error)) return false;
                }
                error = null;
                return true;
            }
            // Neither: valid only if a reply is present (checked by the caller).
            error = null;
            return true;
        }

        private static bool ParseCall(JObject o, List<CommandCall> calls, out string error)
        {
            var name = o["command"];
            if (name == null || name.Type != JTokenType.String || string.IsNullOrWhiteSpace((string)name))
            {
                error = "Each command needs a \"command\" string.";
                return false;
            }
            var args = o["args"];
            if (args != null && args.Type != JTokenType.Null && args is not JObject)
            {
                error = $"\"args\" of '{name}' must be an object.";
                return false;
            }
            calls.Add(new CommandCall { Name = ((string)name).Trim(), Args = args as JObject ?? new JObject() });
            error = null;
            return true;
        }

        /// <summary>
        /// Finds the first complete JSON object/array in <paramref name="text"/>: strips code fences,
        /// skips any leading prose, and reads exactly one JSON value (trailing text is ignored).
        /// </summary>
        /// <param name="text">Raw text.</param>
        /// <param name="token">The parsed JSON value.</param>
        /// <param name="error">Readable error on failure.</param>
        /// <returns>True when a JSON value was found.</returns>
        public static bool TryExtractJson(string text, out JToken token, out string error)
        {
            token = null;
            if (string.IsNullOrWhiteSpace(text)) { error = "Empty input: expected JSON."; return false; }

            var s = text.Trim();
            // Remove a markdown fence: ```json ... ``` or ``` ... ```.
            if (s.StartsWith("```"))
            {
                int firstNewline = s.IndexOf('\n');
                if (firstNewline > 0) s = s.Substring(firstNewline + 1);
                int closing = s.LastIndexOf("```", System.StringComparison.Ordinal);
                if (closing >= 0) s = s.Substring(0, closing);
                s = s.Trim();
            }

            int start = s.IndexOfAny(new[] { '{', '[' });
            if (start < 0) { error = "No JSON object or array found in the input."; return false; }
            try
            {
                // JsonTextReader reads exactly one value and stops, so trailing prose is fine.
                using var reader = new JsonTextReader(new StringReader(s.Substring(start)));
                token = JToken.ReadFrom(reader);
                error = null;
                return true;
            }
            catch (JsonException e)
            {
                error = $"Invalid JSON: {e.Message}";
                return false;
            }
        }
    }
}
