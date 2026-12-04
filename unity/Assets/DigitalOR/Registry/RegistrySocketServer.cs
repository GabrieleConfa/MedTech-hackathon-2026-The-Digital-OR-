// -----------------------------------------------------------------------------------------------
// RegistrySocketServer.cs  (module: Registry)
//
// What:  A tiny local TCP server (127.0.0.1 only) that accepts newline-delimited JSON messages
//        from external processes, e.g. the Python robot-localization module, and answers each
//        message with one JSON line.
// Why:   The robot pose will be computed outside Unity. A socket lets Python push updates live
//        ("robot moved") and also send commands, without files or extra dependencies on either side.
// How it connects:
//   * Network I/O runs on background threads; every message is handed to the main thread via
//     Core.MainThreadDispatcher, because Unity APIs (and our services) are main-thread only.
//   * Registry messages go to IObjectRegistry. Command messages are published as
//     ExternalCommandReceived; the Commands module executes them and replies through the callback.
// Extend: add a "type" in HandleMessage. Keep replies one JSON object per line.
//
// Protocol (one JSON object per line, UTF-8, '\n' terminated; replies likewise):
//   {"type":"ping"}                                   -> {"ok":true,"type":"pong"}
//   {"type":"registry", ...registry document...}      -> {"ok":true,"count":N}
//        (same fields as the registry JSON file: version, frame, replace_all, objects)
//   {"type":"remove","ids":["robot"]}                 -> {"ok":true,"removed":1}
//   {"type":"get_registry"}                           -> {"ok":true,"registry":{...}}
//   {"type":"command","envelope":{...command JSON...}}-> {"ok":true,"results":[...]}
//   A message with a top-level "command" or "commands" key is treated as a command envelope.
// A Python example client is in Tools/python/unity_bridge_client.py.
//
// Security: loopback only, no authentication (see RegistryConfig).
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using DigitalOR.Core;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace DigitalOR.Registry
{
    /// <summary>Local (loopback) JSON-lines socket for registry updates and external commands.</summary>
    public sealed class RegistrySocketServer : MonoBehaviour
    {
        /// <summary>Port and limits.</summary>
        [SerializeField] private RegistryConfig config;

        private TcpListener m_Listener;
        private Thread m_AcceptThread;
        private volatile bool m_Running;
        private int m_MaxLineLength; // copied from the config on the main thread; read by client threads
        private readonly List<TcpClient> m_Clients = new();
        private readonly object m_ClientsLock = new();

        /// <summary>True while the server is listening.</summary>
        public bool IsRunning => m_Running;

        /// <summary>The port in use.</summary>
        public int Port => config != null ? config.socketPort : 0;

        private void Awake()
        {
            if (config == null) config = ScriptableObject.CreateInstance<RegistryConfig>();
        }

        private void OnEnable()
        {
            if (!config.socketEnabled) return;
            MainThreadDispatcher.EnsureExists(); // must exist before worker threads enqueue
            m_MaxLineLength = Mathf.Max(256, config.maxLineLength);
            try
            {
                m_Listener = new TcpListener(IPAddress.Loopback, config.socketPort);
                m_Listener.Start();
                m_Running = true;
                m_AcceptThread = new Thread(AcceptLoop) { IsBackground = true, Name = "DigitalOR.RegistrySocket" };
                m_AcceptThread.Start();
                AppLog.Info("Registry", $"Socket listening on 127.0.0.1:{config.socketPort} (JSON lines).");
            }
            catch (SocketException e)
            {
                m_Running = false;
                AppLog.Warn("Registry", $"Socket could not start on port {config.socketPort}: {e.Message}");
            }
        }

        private void OnDisable()
        {
            // Stopping the listener makes AcceptTcpClient throw, which ends the accept thread;
            // closing clients ends their read loops. IsBackground threads never block app exit.
            m_Running = false;
            try { m_Listener?.Stop(); } catch (Exception) { /* already stopped */ }
            lock (m_ClientsLock)
            {
                foreach (var c in m_Clients) { try { c.Close(); } catch (Exception) { } }
                m_Clients.Clear();
            }
        }

        private void AcceptLoop()
        {
            while (m_Running)
            {
                TcpClient client;
                try { client = m_Listener.AcceptTcpClient(); }
                catch (Exception) { break; } // listener stopped
                lock (m_ClientsLock) m_Clients.Add(client);
                new Thread(() => ClientLoop(client)) { IsBackground = true, Name = "DigitalOR.RegistryClient" }.Start();
            }
        }

        private void ClientLoop(TcpClient client)
        {
            try
            {
                using var stream = client.GetStream();
                using var reader = new StreamReader(stream, new UTF8Encoding(false));
                var writer = new StreamWriter(stream, new UTF8Encoding(false)) { AutoFlush = true, NewLine = "\n" };
                var writeLock = new object();
                void Reply(string line)
                {
                    lock (writeLock)
                    {
                        try { writer.WriteLine(line); } catch (Exception) { /* client went away */ }
                    }
                }

                while (m_Running)
                {
                    var line = reader.ReadLine();
                    if (line == null) break; // client closed the connection
                    if (line.Length == 0) continue;
                    if (line.Length > m_MaxLineLength) { Reply(Error($"line too long ({line.Length} > {m_MaxLineLength})")); continue; }
                    // Hop to the main thread: everything in HandleMessage touches Unity objects.
                    MainThreadDispatcher.Enqueue(() => HandleMessage(line, Reply));
                }
            }
            catch (Exception)
            {
                // Connection reset etc.: just drop this client.
            }
            finally
            {
                lock (m_ClientsLock) m_Clients.Remove(client);
                try { client.Close(); } catch (Exception) { }
            }
        }

        /// <summary>
        /// Handles one message on the main thread. Public for tests and for other transports
        /// (e.g. a future WebSocket) that want the same protocol.
        /// </summary>
        /// <param name="line">One JSON message.</param>
        /// <param name="reply">Callback receiving one JSON reply line.</param>
        public static void HandleMessage(string line, Action<string> reply)
        {
            reply ??= _ => { };
            JToken token;
            try { token = JToken.Parse(line); }
            catch (JsonException e) { reply(Error($"invalid JSON: {e.Message}")); return; }

            // A JSON array is a list of command envelopes (accepted by the command parser as is).
            var msg = token as JObject ?? new JObject { ["type"] = "command", ["envelope"] = token };
            var type = msg["type"]?.Type == JTokenType.String ? (string)msg["type"] : null;
            if (type == null && (msg["command"] != null || msg["commands"] != null)) type = "command";

            Services.TryGet<IObjectRegistry>(out var registry);
            switch (type)
            {
                case "ping":
                    reply(new JObject { ["ok"] = true, ["type"] = "pong" }.ToString(Formatting.None));
                    return;

                case "registry":
                    if (registry == null) { reply(Error("no registry")); return; }
                    if (registry.TryLoadJson(line, "socket", false, out var err))
                        reply(new JObject { ["ok"] = true, ["count"] = registry.All.Count }.ToString(Formatting.None));
                    else reply(Error(err));
                    return;

                case "remove":
                    if (registry == null) { reply(Error("no registry")); return; }
                    int removed = 0;
                    if (msg["ids"] is JArray ids)
                        foreach (var id in ids) if (registry.Remove((string)id)) removed++;
                    reply(new JObject { ["ok"] = true, ["removed"] = removed }.ToString(Formatting.None));
                    return;

                case "get_registry":
                    if (registry == null) { reply(Error("no registry")); return; }
                    reply(new JObject { ["ok"] = true, ["registry"] = JObject.Parse(registry.ToJson()) }.ToString(Formatting.None));
                    return;

                case "command":
                    var envelope = msg["envelope"] != null ? msg["envelope"].ToString(Formatting.None) : line;
                    // The Commands module listens for this event, executes and calls reply.
                    // If no one listens (Commands module absent), answer with an error instead of silence.
                    bool handled = false;
                    EventBus.Publish(new ExternalCommandReceived
                    {
                        json = envelope,
                        origin = "socket",
                        reply = r => { handled = true; reply(r); },
                    });
                    if (!handled) reply(Error("no command executor in the scene"));
                    return;

                default:
                    reply(Error($"unknown message type '{type}'. Use ping, registry, remove, get_registry or command."));
                    return;
            }
        }

        private static string Error(string message) => new JObject { ["ok"] = false, ["error"] = message }.ToString(Formatting.None);
    }
}
