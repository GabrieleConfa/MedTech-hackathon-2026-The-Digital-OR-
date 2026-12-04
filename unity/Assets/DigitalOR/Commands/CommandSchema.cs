// -----------------------------------------------------------------------------------------------
// CommandSchema.cs  (module: Commands)
//
// What:  The machine-readable description of a command: its name, purpose, arguments (type,
//        required, allowed values, ranges) and examples. One CommandSchema per ICommand.
// Why:   The same schema object is used for three things, so they can never disagree:
//          1. validation of incoming JSON (CommandValidator),
//          2. the exported JSON schema that documents the commands for any sender (ToJson),
//          3. documentation (docs/HOW_TO_ADD_A_COMMAND.md shows how to declare one).
// How it connects: each ICommand returns its CommandSchema; CommandRegistry collects them.
// Extend: a new argument type -> add to ArgType, handle it in CommandValidator.CheckType and
//        CommandArgs, and describe it in TypeDescription so senders know the format.
// -----------------------------------------------------------------------------------------------
using System.Collections.Generic;
using Newtonsoft.Json.Linq;

namespace DigitalOR.Commands
{
    /// <summary>Argument value types understood by the validator and described in the exported schema.</summary>
    public enum ArgType
    {
        /// <summary>JSON string.</summary>
        String,
        /// <summary>JSON number (integer or decimal).</summary>
        Number,
        /// <summary>JSON integer.</summary>
        Integer,
        /// <summary>JSON true/false.</summary>
        Boolean,
        /// <summary>Array of 3 numbers [x, y, z] (Unity world space, scene units).</summary>
        Vector3,
        /// <summary>Array of strings.</summary>
        StringList,
        /// <summary>Either an object name/id/alias (string; "it" = last referenced object) or a point [x, y, z].</summary>
        Target,
    }

    /// <summary>Declaration of one command argument.</summary>
    public sealed class ArgSpec
    {
        /// <summary>Argument key in the "args" object (snake_case).</summary>
        public string Name;
        /// <summary>Value type.</summary>
        public ArgType Type;
        /// <summary>Whether the argument must be present.</summary>
        public bool Required;
        /// <summary>One-line description for the exported schema and docs.</summary>
        public string Description;
        /// <summary>Allowed values for String arguments (null = any).</summary>
        public string[] EnumValues;
        /// <summary>Inclusive minimum for Number/Integer (null = none).</summary>
        public double? Min;
        /// <summary>Inclusive maximum for Number/Integer (null = none).</summary>
        public double? Max;
        /// <summary>Value used when the argument is omitted (documentation only; the handler applies it).</summary>
        public object Default;
    }

    /// <summary>Full description of one command.</summary>
    public sealed class CommandSchema
    {
        /// <summary>Command name used in JSON ("command": "...").</summary>
        public string Name;
        /// <summary>What the command does, in one or two plain sentences.</summary>
        public string Description;
        /// <summary>Argument declarations.</summary>
        public List<ArgSpec> Args = new();
        /// <summary>
        /// Groups where EXACTLY one of the listed arguments must be present, e.g.
        /// { "target", "viewpoint" } for fly_to. Checked by the validator.
        /// </summary>
        public List<string[]> ExactlyOneOf = new();
        /// <summary>Example "args" objects (JSON text) included in the exported schema.</summary>
        public List<string> Examples = new();

        /// <summary>Fluent helper: adds an argument.</summary>
        /// <param name="name">Argument name.</param>
        /// <param name="type">Type.</param>
        /// <param name="required">Required flag.</param>
        /// <param name="description">Description.</param>
        /// <param name="enumValues">Allowed values (strings only).</param>
        /// <param name="min">Minimum (numbers only).</param>
        /// <param name="max">Maximum (numbers only).</param>
        /// <param name="defaultValue">Documented default.</param>
        /// <returns>This schema, for chaining.</returns>
        public CommandSchema Arg(string name, ArgType type, bool required, string description,
            string[] enumValues = null, double? min = null, double? max = null, object defaultValue = null)
        {
            Args.Add(new ArgSpec { Name = name, Type = type, Required = required, Description = description, EnumValues = enumValues, Min = min, Max = max, Default = defaultValue });
            return this;
        }

        /// <summary>Fluent helper: adds an exactly-one-of group.</summary>
        /// <param name="names">Argument names of which exactly one must be given.</param>
        /// <returns>This schema.</returns>
        public CommandSchema OneOf(params string[] names)
        {
            ExactlyOneOf.Add(names);
            return this;
        }

        /// <summary>Fluent helper: adds an example args object (JSON text).</summary>
        /// <param name="argsJson">Example, e.g. {"target":"robot"}.</param>
        /// <returns>This schema.</returns>
        public CommandSchema Example(string argsJson)
        {
            Examples.Add(argsJson);
            return this;
        }

        /// <summary>Finds an argument declaration by name.</summary>
        /// <param name="name">Argument name.</param>
        /// <returns>The spec or null.</returns>
        public ArgSpec Find(string name) => Args.Find(a => a.Name == name);

        /// <summary>Describes a type in words for the exported schema.</summary>
        /// <param name="t">The type.</param>
        /// <returns>Short description.</returns>
        public static string TypeDescription(ArgType t) => t switch
        {
            ArgType.String => "string",
            ArgType.Number => "number",
            ArgType.Integer => "integer",
            ArgType.Boolean => "boolean",
            ArgType.Vector3 => "[x, y, z] numbers, Unity world space, scene units",
            ArgType.StringList => "array of strings",
            ArgType.Target => "object id/name (string; \"it\" = last referenced object) OR point [x, y, z] in scene units",
            _ => t.ToString(),
        };

        /// <summary>Converts the schema to a JSON object for export.</summary>
        /// <returns>JSON object.</returns>
        public JObject ToJson()
        {
            var args = new JObject();
            foreach (var a in Args)
            {
                var o = new JObject
                {
                    ["type"] = TypeDescription(a.Type),
                    ["required"] = a.Required,
                    ["description"] = a.Description,
                };
                if (a.EnumValues != null) o["allowed"] = new JArray(a.EnumValues);
                if (a.Min.HasValue) o["min"] = a.Min.Value;
                if (a.Max.HasValue) o["max"] = a.Max.Value;
                if (a.Default != null) o["default"] = JToken.FromObject(a.Default);
                args[a.Name] = o;
            }
            var j = new JObject { ["description"] = Description, ["args"] = args };
            if (ExactlyOneOf.Count > 0)
            {
                var groups = new JArray();
                foreach (var g in ExactlyOneOf) groups.Add(new JArray(g));
                j["exactly_one_of"] = groups;
            }
            if (Examples.Count > 0)
            {
                var ex = new JArray();
                foreach (var e in Examples) ex.Add(JToken.Parse(e));
                j["example_args"] = ex;
            }
            return j;
        }
    }
}
