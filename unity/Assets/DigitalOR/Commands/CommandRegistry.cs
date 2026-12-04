// -----------------------------------------------------------------------------------------------
// CommandRegistry.cs  (module: Commands)
//
// What:  Maps command names to ICommand handlers and runs JSON envelopes end to end:
//        parse -> validate each call -> execute -> collect structured results.
// Why:   One place enforces the contract "never crash on bad input": unknown commands, invalid
//        arguments and even exceptions inside handlers all become failed CommandResults.
// How it connects: plain C# class (no MonoBehaviour), so EditMode tests can use it directly.
//        CommandHost owns one instance in the scene and exposes it as Core's ICommandExecutor.
// Extend: Register(new MyCommand()) — see docs/HOW_TO_ADD_A_COMMAND.md.
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using DigitalOR.Core;

namespace DigitalOR.Commands
{
    /// <summary>Name-to-handler map plus the parse/validate/execute pipeline.</summary>
    public sealed class CommandRegistry
    {
        private readonly Dictionary<string, ICommand> m_Commands = new(StringComparer.OrdinalIgnoreCase);
        private readonly List<string> m_Order = new();

        /// <summary>Names of registered commands in registration order.</summary>
        public IReadOnlyList<string> Names => m_Order;

        /// <summary>Registers (or replaces) a handler under its schema name.</summary>
        /// <param name="command">The handler.</param>
        public void Register(ICommand command)
        {
            if (command?.Schema == null || string.IsNullOrWhiteSpace(command.Schema.Name))
                throw new ArgumentException("Command must have a schema with a name.");
            var name = command.Schema.Name;
            if (!m_Commands.ContainsKey(name)) m_Order.Add(name);
            m_Commands[name] = command;
        }

        /// <summary>Looks up a handler.</summary>
        /// <param name="name">Command name (case-insensitive).</param>
        /// <param name="command">The handler.</param>
        /// <returns>True when registered.</returns>
        public bool TryGet(string name, out ICommand command) => m_Commands.TryGetValue(name ?? string.Empty, out command);

        /// <summary>
        /// Parses, validates and executes an envelope. Never throws.
        /// </summary>
        /// <param name="text">Envelope text (fences/prose tolerated).</param>
        /// <param name="origin">Origin label for the context.</param>
        /// <param name="reply">The envelope's optional reply text.</param>
        /// <param name="cleanJson">Extracted JSON (for logging), or null when none was found.</param>
        /// <returns>Results, one per command (or one failure for an invalid envelope).</returns>
        public List<CommandResult> Execute(string text, string origin, out string reply, out string cleanJson)
        {
            var results = new List<CommandResult>();
            if (!CommandParser.TryParse(text, out var calls, out reply, out cleanJson, out var parseError))
            {
                results.Add(CommandResult.Fail(null, parseError));
                return results;
            }

            var context = new CommandContext(origin);
            foreach (var call in calls)
                results.Add(ExecuteCall(call, context));
            return results;
        }

        private CommandResult ExecuteCall(CommandCall call, CommandContext context)
        {
            if (!TryGet(call.Name, out var command))
                return CommandResult.Fail(call.Name, $"Unknown command '{call.Name}'. Available: {string.Join(", ", m_Order)}.");

            var errors = CommandValidator.Validate(command.Schema, call.Args);
            if (errors.Count > 0)
                return CommandResult.Fail(command.Schema.Name, "Invalid arguments: " + string.Join(" ", errors));

            try
            {
                return command.Execute(new CommandArgs(call.Args), context)
                       ?? CommandResult.Fail(command.Schema.Name, "Command returned no result.");
            }
            catch (Exception e)
            {
                // Last line of defense: a bug in a handler must not take down the app or the batch.
                UnityEngine.Debug.LogException(e);
                return CommandResult.Fail(command.Schema.Name, $"Internal error while running '{command.Schema.Name}': {e.Message}");
            }
        }

        /// <summary>
        /// The schema of every registered command as one JSON document (documentation for JSON senders).
        /// </summary>
        /// <returns>Indented JSON.</returns>
        public string GetSchemaJson()
        {
            var commands = new JObject();
            foreach (var name in m_Order) commands[name] = m_Commands[name].Schema.ToJson();
            var root = new JObject
            {
                ["version"] = CommandParser.SchemaVersion,
                ["envelope"] = new JObject
                {
                    ["single"] = JObject.Parse("{\"version\":1,\"command\":\"<name>\",\"args\":{}}"),
                    ["multiple"] = JObject.Parse("{\"version\":1,\"commands\":[{\"command\":\"<name>\",\"args\":{}}],\"reply\":\"optional short text for the user\"}"),
                },
                ["commands"] = commands,
            };
            return root.ToString(Formatting.Indented);
        }
    }
}
