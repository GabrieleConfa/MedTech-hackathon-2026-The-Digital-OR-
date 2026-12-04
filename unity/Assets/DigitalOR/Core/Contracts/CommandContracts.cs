// -----------------------------------------------------------------------------------------------
// CommandContracts.cs  (module: Core / Contracts)
//
// What:  The contracts of the command layer, as seen by other modules: CommandResult (the
//        structured answer of every command) and ICommandExecutor (run JSON, export the schema).
// Why:   Every JSON sender (the in-game command console, the local socket, tests, and any future
//        integration) needs to run commands without referencing the Commands module. They all go
//        through ICommandExecutor.
// How it connects:
//        JSON sender --ICommandExecutor.ExecuteJson(json)--> Commands module --> scene services
//        Results come back as CommandResult and are also announced with the CommandsExecuted event.
// Extend: new commands do not change these contracts; see docs/HOW_TO_ADD_A_COMMAND.md.
// -----------------------------------------------------------------------------------------------
using System.Collections.Generic;

namespace DigitalOR.Core
{
    /// <summary>
    /// Structured outcome of one command. Never null; failures are represented, not thrown.
    /// </summary>
    public sealed class CommandResult
    {
        /// <summary>Name of the command that produced this result (may be null for envelope-level errors).</summary>
        public string Command { get; set; }

        /// <summary>True when the command did what it was asked.</summary>
        public bool Success { get; set; }

        /// <summary>Short human-readable summary or error message.</summary>
        public string Message { get; set; }

        /// <summary>
        /// Optional machine-readable payload. Must be JSON-serializable (primitives, strings,
        /// lists, dictionaries with string keys). Shown in the log and returned over the socket.
        /// </summary>
        public object Data { get; set; }

        /// <summary>Creates a success result.</summary>
        /// <param name="command">Command name.</param>
        /// <param name="message">Summary.</param>
        /// <param name="data">Optional payload.</param>
        /// <returns>The result.</returns>
        public static CommandResult Ok(string command, string message, object data = null) =>
            new() { Command = command, Success = true, Message = message, Data = data };

        /// <summary>Creates a failure result.</summary>
        /// <param name="command">Command name (or null).</param>
        /// <param name="message">What went wrong, phrased for a person.</param>
        /// <param name="data">Optional payload (e.g. the list of valid names).</param>
        /// <returns>The result.</returns>
        public static CommandResult Fail(string command, string message, object data = null) =>
            new() { Command = command, Success = false, Message = message, Data = data };

        /// <inheritdoc />
        public override string ToString() => $"{(Success ? "OK" : "FAIL")} {Command}: {Message}";
    }

    /// <summary>Runs JSON commands and describes the command schema (implemented by the Commands module).</summary>
    public interface ICommandExecutor
    {
        /// <summary>The schema version this executor understands (the "version" field of an envelope).</summary>
        int SchemaVersion { get; }

        /// <summary>Names of all registered commands.</summary>
        IReadOnlyList<string> CommandNames { get; }

        /// <summary>
        /// Parses, validates and executes a JSON envelope (single command, list, or array of envelopes).
        /// Never throws: every problem becomes a failed <see cref="CommandResult"/>.
        /// Publishes <see cref="CommandsExecuted"/>.
        /// </summary>
        /// <param name="json">The JSON text (may be wrapped in markdown code fences; they are stripped).</param>
        /// <param name="origin">Who sent it: "console", "socket", "test"... (for the log).</param>
        /// <returns>One result per command, or a single failure for an unparsable envelope.</returns>
        IReadOnlyList<CommandResult> ExecuteJson(string json, string origin);

        /// <summary>The machine-readable schema of every command, as JSON (for documentation and for whatever sends commands).</summary>
        /// <returns>JSON text.</returns>
        string GetSchemaJson();
    }

}
