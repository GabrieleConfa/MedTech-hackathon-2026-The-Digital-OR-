// -----------------------------------------------------------------------------------------------
// ObjectRegistry.cs  (module: Registry)
//
// What:  The authoritative list of named objects in the room (robot, patient table, C-arm...).
//        Implements Core's IObjectRegistry. Loads a JSON file at start, re-loads it when it
//        changes, and accepts updates from RegistrySocketServer.
// Why:   Questions like "where is the robot?" and "how far is it from the table?" need names
//        mapped to geometry. Commands resolve names here.
// How it connects:
//   * Registers as IObjectRegistry; publishes RegistryChanged on every change.
//   * The Splat module adds placeholder objects; the Python pipeline adds real ones via the JSON
//     file or the socket; the Commands module reads them.
// Extend: richer records -> SceneObjectInfo + RegistryJson. Another update channel (HTTP, ROS)
//        -> a new component that calls TryLoadJson / Upsert on the IObjectRegistry service.
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using System.IO;
using DigitalOR.Core;
using UnityEngine;

namespace DigitalOR.Registry
{
    /// <summary>Named scene objects with oriented boxes; implements <see cref="IObjectRegistry"/>.</summary>
    [DefaultExecutionOrder(-480)]
    public sealed class ObjectRegistry : MonoBehaviour, IObjectRegistry
    {
        /// <summary>File and socket settings.</summary>
        [SerializeField] private RegistryConfig config;

        private readonly List<SceneObjectInfo> m_Objects = new();
        private string m_ResolvedFile;
        private DateTime m_LastWrite;
        private float m_NextPoll;

        /// <inheritdoc />
        public IReadOnlyList<SceneObjectInfo> All => m_Objects;

        /// <summary>The configuration in use.</summary>
        public RegistryConfig Config => config;

        private void Awake()
        {
            if (config == null) config = ScriptableObject.CreateInstance<RegistryConfig>();
            Services.Register<IObjectRegistry>(this);
        }

        private void Start()
        {
            m_ResolvedFile = ResolvePath(config.jsonPath);
            if (config.loadOnStart) LoadFileIfPresent(initial: true);
        }

        private void OnDestroy() => Services.Unregister<IObjectRegistry>(this);

        private void Update()
        {
            if (!config.watchFile || string.IsNullOrEmpty(m_ResolvedFile) || Time.unscaledTime < m_NextPoll) return;
            m_NextPoll = Time.unscaledTime + Mathf.Max(0.2f, config.watchIntervalSeconds);
            // Polling the modification time is simpler and more predictable than
            // FileSystemWatcher (whose events arrive on a worker thread and can fire twice).
            if (File.Exists(m_ResolvedFile) && File.GetLastWriteTimeUtc(m_ResolvedFile) != m_LastWrite)
                LoadFileIfPresent(initial: false);
        }

        // ---------------------------------------------------------------- IObjectRegistry -------

        /// <inheritdoc />
        public bool TryResolve(string nameOrAlias, out SceneObjectInfo info)
        {
            info = null;
            if (string.IsNullOrWhiteSpace(nameOrAlias)) return false;
            // Exact id first (fast, unambiguous), then display names and aliases.
            foreach (var o in m_Objects)
                if (string.Equals(o.id, nameOrAlias.Trim(), StringComparison.OrdinalIgnoreCase)) { info = o; return true; }
            foreach (var o in m_Objects)
                if (o.Matches(nameOrAlias)) { info = o; return true; }
            return false;
        }

        /// <inheritdoc />
        public void Upsert(SceneObjectInfo info)
        {
            if (info == null || string.IsNullOrWhiteSpace(info.id)) return;
            var copy = info.Clone();
            int idx = m_Objects.FindIndex(o => string.Equals(o.id, copy.id, StringComparison.OrdinalIgnoreCase));
            if (idx >= 0) m_Objects[idx] = copy;
            else m_Objects.Add(copy);
            EventBus.Publish(new RegistryChanged { reason = $"upsert {copy.id}" });
        }

        /// <inheritdoc />
        public bool Remove(string id)
        {
            int n = m_Objects.RemoveAll(o => string.Equals(o.id, id, StringComparison.OrdinalIgnoreCase));
            if (n > 0) EventBus.Publish(new RegistryChanged { reason = $"remove {id}" });
            return n > 0;
        }

        /// <inheritdoc />
        public void Clear()
        {
            m_Objects.Clear();
            EventBus.Publish(new RegistryChanged { reason = "clear" });
        }

        /// <inheritdoc />
        public bool TryLoadJson(string json, string source, bool replaceAll, out string error)
        {
            Transform frame = Services.TryGet<ISplatScene>(out var scene) ? scene.ReconstructionFrame : null;
            if (!RegistryJson.TryParse(json, source, frame, out var parsed, out error)) return false;

            if (replaceAll || parsed.replaceAll)
            {
                // Keep placeholder objects unless the document replaces them by id: they describe
                // the visible placeholder geometry, which a data file cannot remove.
                m_Objects.RemoveAll(o => o.source != "placeholder");
            }
            foreach (var o in parsed.objects)
            {
                int idx = m_Objects.FindIndex(x => string.Equals(x.id, o.id, StringComparison.OrdinalIgnoreCase));
                if (idx >= 0) m_Objects[idx] = o; else m_Objects.Add(o);
            }
            EventBus.Publish(new RegistryChanged { reason = $"load {parsed.objects.Count} objects from {source}" });
            return true;
        }

        /// <inheritdoc />
        public string ToJson() => RegistryJson.Write(m_Objects);

        // ---------------------------------------------------------------- file handling ---------

        private void LoadFileIfPresent(bool initial)
        {
            if (string.IsNullOrEmpty(m_ResolvedFile) || !File.Exists(m_ResolvedFile))
            {
                if (initial && !string.IsNullOrWhiteSpace(config.jsonPath))
                    AppLog.Info("Registry", $"No registry file at '{config.jsonPath}' (optional). Using placeholder/socket data only.");
                return;
            }
            try
            {
                var stamp = File.GetLastWriteTimeUtc(m_ResolvedFile);
                var text = File.ReadAllText(m_ResolvedFile);
                // Remember the stamp only after a successful read: a locked file is retried on the
                // next poll, while invalid content waits for the next write (re-parsing the same
                // broken text every second would only spam the log).
                m_LastWrite = stamp;
                if (TryLoadJson(text, "json", config.fileReplacesAll, out var err))
                    AppLog.Info("Registry", $"Loaded registry file '{config.jsonPath}' ({m_Objects.Count} objects now).");
                else
                    AppLog.Warn("Registry", $"Registry file '{config.jsonPath}' rejected: {err}");
            }
            catch (Exception e) when (e is IOException || e is UnauthorizedAccessException)
            {
                // The writer may still hold the file; the next poll retries because m_LastWrite
                // was not updated.
                AppLog.Warn("Registry", $"Could not read '{config.jsonPath}': {e.Message}");
            }
        }

        private static string ResolvePath(string path)
        {
            if (string.IsNullOrWhiteSpace(path)) return null;
            return Path.IsPathRooted(path) ? path : Path.Combine(Application.streamingAssetsPath, path);
        }
    }
}
