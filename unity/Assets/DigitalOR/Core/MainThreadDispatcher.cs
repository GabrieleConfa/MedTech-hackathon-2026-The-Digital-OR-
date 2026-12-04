// -----------------------------------------------------------------------------------------------
// MainThreadDispatcher.cs  (module: Core)
//
// What:  A thread-safe queue of actions that are executed on the Unity main thread every frame.
// Why:   Almost all Unity APIs (Transform, Physics, Debug drawing, EventBus handlers that touch
//        scene objects) may only be called on the main thread. The registry socket server and
//        other background code receive data on worker threads, so they Enqueue() the work here.
// How it connects: created automatically (hidden GameObject) the first time Enqueue is called
//        in Play Mode, or placed explicitly in the scene. No module needs a reference to it.
// Extend: nothing to configure. Keep enqueued actions short; heavy work belongs on the worker.
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Concurrent;
using UnityEngine;

namespace DigitalOR.Core
{
    /// <summary>
    /// Runs actions queued from any thread on the Unity main thread, in Update.
    /// </summary>
    [DefaultExecutionOrder(-1000)]
    public sealed class MainThreadDispatcher : MonoBehaviour
    {
        // ConcurrentQueue is lock-free and safe for many producers (socket threads) and one
        // consumer (Update on the main thread).
        private static readonly ConcurrentQueue<Action> s_Queue = new();
        private static MainThreadDispatcher s_Instance;

        /// <summary>
        /// Queues <paramref name="action"/> to run on the main thread during the next Update.
        /// Safe to call from any thread.
        /// </summary>
        /// <param name="action">The work to run on the main thread.</param>
        public static void Enqueue(Action action)
        {
            if (action == null) return;
            s_Queue.Enqueue(action);
        }

        /// <summary>
        /// Makes sure a dispatcher exists in the scene. Must be called from the main thread
        /// (e.g. in a MonoBehaviour's Awake) before background threads start enqueuing.
        /// </summary>
        public static void EnsureExists()
        {
            if (s_Instance != null || !Application.isPlaying) return;
            var go = new GameObject("[MainThreadDispatcher]") { hideFlags = HideFlags.HideInHierarchy };
            DontDestroyOnLoad(go);
            s_Instance = go.AddComponent<MainThreadDispatcher>();
        }

        private void Awake()
        {
            if (s_Instance != null && s_Instance != this) { Destroy(gameObject); return; }
            s_Instance = this;
        }

        private void Update()
        {
            // Drain everything queued so far. Exceptions are logged per action so one failing
            // callback does not block the rest of the queue.
            while (s_Queue.TryDequeue(out var action))
            {
                try { action(); }
                catch (Exception e) { Debug.LogException(e); }
            }
        }

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
        private static void ResetOnPlay()
        {
            s_Instance = null;
            while (s_Queue.TryDequeue(out _)) { }
        }
    }
}
