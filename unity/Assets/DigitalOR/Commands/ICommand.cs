// -----------------------------------------------------------------------------------------------
// ICommand.cs  (module: Commands)
//
// What:  The small interface every command handler implements: a schema plus an Execute method.
// Why:   This is the main extension point of the app. A JSON sender never runs code; it only
//        names a command and gives arguments. Each command is a small class that validates nothing
//        itself (the validator already checked the schema) and calls scene services through
//        Core interfaces.
// How it connects: CommandHost registers handlers in a CommandRegistry; CommandRegistry parses
//        JSON, validates against Schema, then calls Execute with typed arguments.
// Extend: see docs/HOW_TO_ADD_A_COMMAND.md. In short: new class implementing ICommand (or
//        deriving from CommandBase), register it in BuiltInCommands.RegisterAll.
//
// Rules for implementations:
//   * Never throw for expected problems (unknown object, missing service): return
//     CommandResult.Fail with a message a person can act on. Unexpected exceptions are caught by
//     CommandRegistry anyway, but they produce less helpful messages.
//   * Keep Data JSON-friendly (Dictionary<string, object>, lists, numbers, strings).
//   * Report distances through ISceneScale so meters only appear when calibrated.
// -----------------------------------------------------------------------------------------------
using DigitalOR.Core;

namespace DigitalOR.Commands
{
    /// <summary>A command any JSON sender can invoke by name.</summary>
    public interface ICommand
    {
        /// <summary>Name, description and argument declarations (also used for validation and the exported schema).</summary>
        CommandSchema Schema { get; }

        /// <summary>Executes the command with already-validated arguments.</summary>
        /// <param name="args">Typed access to the validated arguments.</param>
        /// <param name="context">Access to scene services and helpers (target resolution...).</param>
        /// <returns>Structured result; never null.</returns>
        CommandResult Execute(CommandArgs args, CommandContext context);
    }

    /// <summary>Convenience base class: builds the schema once and offers Ok/Fail shortcuts.</summary>
    public abstract class CommandBase : ICommand
    {
        private CommandSchema m_Schema;

        /// <inheritdoc />
        public CommandSchema Schema => m_Schema ??= BuildSchema();

        /// <summary>Command name (shortcut for Schema.Name).</summary>
        protected string Name => Schema.Name;

        /// <summary>Declares the command's schema. Called once.</summary>
        /// <returns>The schema.</returns>
        protected abstract CommandSchema BuildSchema();

        /// <inheritdoc />
        public abstract CommandResult Execute(CommandArgs args, CommandContext context);

        /// <summary>Success result for this command.</summary>
        /// <param name="message">Summary.</param>
        /// <param name="data">Optional payload.</param>
        /// <returns>The result.</returns>
        protected CommandResult Ok(string message, object data = null) => CommandResult.Ok(Name, message, data);

        /// <summary>Failure result for this command.</summary>
        /// <param name="message">What went wrong.</param>
        /// <param name="data">Optional payload.</param>
        /// <returns>The result.</returns>
        protected CommandResult Fail(string message, object data = null) => CommandResult.Fail(Name, message, data);
    }
}
