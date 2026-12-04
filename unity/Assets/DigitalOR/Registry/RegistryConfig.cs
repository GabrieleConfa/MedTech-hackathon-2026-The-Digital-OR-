// -----------------------------------------------------------------------------------------------
// RegistryConfig.cs  (module: Registry)
//
// What:  ScriptableObject configuring where registry data comes from: a JSON file (loaded at
//        start and optionally re-loaded when it changes) and a local TCP socket.
// Why:   The robot pose and object boxes will be produced by an external Python module
//        (segmentation, pose estimation). Two simple integration paths are offered: write a JSON
//        file, or send JSON lines to 127.0.0.1:<port>.
// How it connects: read by ObjectRegistry and RegistrySocketServer.
// Extend: add fields (e.g. authentication token for the socket) and read them there.
//
// Security: the socket binds to the loopback interface only (127.0.0.1), so other machines on
//        the network cannot connect. It has no authentication; any local process can send data.
//        That is acceptable for a local demo, not for a networked deployment.
// -----------------------------------------------------------------------------------------------
using UnityEngine;

namespace DigitalOR.Registry
{
    /// <summary>Sources of registry data (JSON file, local socket).</summary>
    [CreateAssetMenu(menuName = "Digital OR/Registry Config", fileName = "RegistryConfig")]
    public sealed class RegistryConfig : ScriptableObject
    {
        /// <summary>Registry JSON file: absolute or relative to StreamingAssets. Empty = none.</summary>
        [Header("JSON file")]
        [Tooltip("Absolute path or path relative to Assets/StreamingAssets. Missing file = ignored.")]
        public string jsonPath = "DigitalOR/registry.json";

        /// <summary>Load the JSON file at startup.</summary>
        public bool loadOnStart = true;

        /// <summary>Re-load the file whenever its modification time changes (polled).</summary>
        public bool watchFile = true;

        /// <summary>How often the file's modification time is checked, in seconds.</summary>
        public float watchIntervalSeconds = 1f;

        /// <summary>When the file is (re)loaded, remove objects that are not in it (except placeholder objects).</summary>
        public bool fileReplacesAll = false;

        /// <summary>Start the local socket server.</summary>
        [Header("Local socket (127.0.0.1 only)")]
        public bool socketEnabled = true;

        /// <summary>TCP port on 127.0.0.1.</summary>
        public int socketPort = 5055;

        /// <summary>Longest accepted message line in characters (protects against runaway input).</summary>
        public int maxLineLength = 1_000_000;
    }
}
