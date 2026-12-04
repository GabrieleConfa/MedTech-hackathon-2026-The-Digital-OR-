// -----------------------------------------------------------------------------------------------
// CommandHost.cs  (module: Commands)
//
// What:  The scene component that owns the CommandRegistry, registers the built-in commands and
//        exposes everything as Core's ICommandExecutor. It also executes command JSON arriving
//        from outside (the local socket) and announces every execution on the event bus.
// Why:   Keeps CommandRegistry a plain, testable class while giving the scene one registered
//        service that the UI console, the socket and tests can use without referencing this module.
// How it connects:
//   * Services: registers ICommandExecutor.
//   * EventBus: listens to ExternalCommandReceived (socket); publishes CommandsExecuted.
// Extend: commands are added in BuiltInCommands, not here.
// -----------------------------------------------------------------------------------------------
using System.Collections.Generic;
using DigitalOR.Core;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace DigitalOR.Commands
{
    /// <summary>Scene owner of the command registry; implements <see cref="ICommandExecutor"/>.</summary>
    [DefaultExecutionOrder(-300)]
    public sealed class CommandHost : MonoBehaviour, ICommandExecutor
    {
        private CommandRegistry m_Registry;

        /// <summary>The underlying registry (e.g. to register extra commands from a test).</summary>
        public CommandRegistry Registry => m_Registry;

        /// <inheritdoc />
        public int SchemaVersion => CommandParser.SchemaVersion;

        /// <inheritdoc />
        public IReadOnlyList<string> CommandNames => m_Registry.Names;

        private void Awake()
        {
            m_Registry = new CommandRegistry();
            BuiltInCommands.RegisterAll(m_Registry);
            Services.Register<ICommandExecutor>(this);
        }

        private void OnEnable() => EventBus.Subscribe<ExternalCommandReceived>(OnExternalCommand);
        private void OnDisable() => EventBus.Unsubscribe<ExternalCommandReceived>(OnExternalCommand);
        private void OnDestroy() => Services.Unregister<ICommandExecutor>(this);

        /// <inheritdoc />
        public IReadOnlyList<CommandResult> ExecuteJson(string json, string origin)
        {
            var results = m_Registry.Execute(json, origin, out var reply, out var clean);
            foreach (var r in results)
            {
                if (r.Success) AppLog.Info("Commands", $"{r.Command}: {r.Message}");
                else AppLog.Warn("Commands", $"{r.Command ?? "envelope"} failed: {r.Message}");
            }
            EventBus.Publish(new CommandsExecuted { origin = origin, json = clean ?? json, results = results, reply = reply });
            return results;
        }

        /// <inheritdoc />
        public string GetSchemaJson() => m_Registry.GetSchemaJson();

        private void OnExternalCommand(ExternalCommandReceived evt)
        {
            var results = ExecuteJson(evt.json, evt.origin ?? "external");
            evt.reply?.Invoke(ResultsToJson(results));
        }

        /// <summary>Serializes results as one JSON line: {"ok":bool,"results":[...]}.</summary>
        /// <param name="results">Command results.</param>
        /// <returns>Compact JSON.</returns>
        public static string ResultsToJson(IReadOnlyList<CommandResult> results)
        {
            var arr = new JArray();
            bool allOk = true;
            foreach (var r in results)
            {
                allOk &= r.Success;
                arr.Add(new JObject
                {
                    ["command"] = r.Command,
                    ["success"] = r.Success,
                    ["message"] = r.Message,
                    ["data"] = r.Data != null ? JToken.FromObject(r.Data) : null,
                });
            }
            return new JObject { ["ok"] = allOk, ["results"] = arr }.ToString(Formatting.None);
        }
    }
}
