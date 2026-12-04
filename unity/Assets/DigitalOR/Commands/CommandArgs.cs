// -----------------------------------------------------------------------------------------------
// CommandArgs.cs  (module: Commands)
//
// What:  Typed, read-only access to a command's "args" object after validation.
// Why:   Handlers should not deal with raw JSON tokens. Because the validator already checked
//        types and ranges, these getters can convert directly and only need defaults for
//        optional arguments.
// How it connects: CommandRegistry wraps the validated JObject in a CommandArgs and passes it to
//        ICommand.Execute.
// Extend: add a getter when you add an ArgType.
// -----------------------------------------------------------------------------------------------
using System.Collections.Generic;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace DigitalOR.Commands
{
    /// <summary>Typed accessors over a validated "args" JSON object.</summary>
    public sealed class CommandArgs
    {
        private readonly JObject m_Args;

        /// <summary>Wraps a validated args object.</summary>
        /// <param name="args">The "args" object (may be null = no args).</param>
        public CommandArgs(JObject args) => m_Args = args ?? new JObject();

        /// <summary>The raw JSON (for logging).</summary>
        public JObject Raw => m_Args;

        /// <summary>True when the argument is present and not null.</summary>
        /// <param name="name">Argument name.</param>
        /// <returns>Presence.</returns>
        public bool Has(string name) => m_Args.TryGetValue(name, out var t) && t.Type != JTokenType.Null;

        /// <summary>String value or <paramref name="fallback"/>.</summary>
        /// <param name="name">Argument name.</param>
        /// <param name="fallback">Default.</param>
        /// <returns>The value.</returns>
        public string GetString(string name, string fallback = null) => Has(name) ? (string)m_Args[name] : fallback;

        /// <summary>Number value or <paramref name="fallback"/>.</summary>
        /// <param name="name">Argument name.</param>
        /// <param name="fallback">Default.</param>
        /// <returns>The value.</returns>
        public float GetFloat(string name, float fallback = 0f) => Has(name) ? m_Args[name].Value<float>() : fallback;

        /// <summary>Integer value or <paramref name="fallback"/>.</summary>
        /// <param name="name">Argument name.</param>
        /// <param name="fallback">Default.</param>
        /// <returns>The value.</returns>
        public int GetInt(string name, int fallback = 0) => Has(name) ? m_Args[name].Value<int>() : fallback;

        /// <summary>Boolean value or <paramref name="fallback"/>.</summary>
        /// <param name="name">Argument name.</param>
        /// <param name="fallback">Default.</param>
        /// <returns>The value.</returns>
        public bool GetBool(string name, bool fallback = false) => Has(name) ? m_Args[name].Value<bool>() : fallback;

        /// <summary>[x, y, z] value or <paramref name="fallback"/>.</summary>
        /// <param name="name">Argument name.</param>
        /// <param name="fallback">Default.</param>
        /// <returns>The value.</returns>
        public Vector3 GetVector3(string name, Vector3 fallback = default)
        {
            if (!Has(name) || m_Args[name] is not JArray a || a.Count != 3) return fallback;
            return new Vector3(a[0].Value<float>(), a[1].Value<float>(), a[2].Value<float>());
        }

        /// <summary>String-array value (empty list when absent).</summary>
        /// <param name="name">Argument name.</param>
        /// <returns>The values.</returns>
        public List<string> GetStringList(string name)
        {
            var list = new List<string>();
            if (Has(name) && m_Args[name] is JArray a)
                foreach (var t in a) list.Add((string)t);
            return list;
        }

        /// <summary>The raw token of a Target argument (string or [x,y,z]), or null.</summary>
        /// <param name="name">Argument name.</param>
        /// <returns>The token.</returns>
        public JToken GetToken(string name) => Has(name) ? m_Args[name] : null;

        /// <inheritdoc />
        public override string ToString() => m_Args.ToString(Formatting.None);
    }
}
