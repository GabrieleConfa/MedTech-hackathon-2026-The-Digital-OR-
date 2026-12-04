// -----------------------------------------------------------------------------------------------
// EventBus.cs  (module: Core)
//
// What:  A tiny, typed publish/subscribe bus. Any code can Publish(new SomeEvent{...}) and any
//        code can Subscribe<SomeEvent>(handler) without either side knowing about the other.
// Why:   The architecture rule is "modules never hold hard references to each other". Services
//        (see Services.cs) cover request/response calls ("measure this"); the event bus covers
//        notifications ("the scale changed", "a command ran") that any number of listeners may
//        care about, e.g. the UI log panel.
// How it connects: event types live in Core/Contracts/Events.cs so every module can see them.
//        Publishers and subscribers only reference Core.
// Extend: declare a new event as a plain class or struct (ideally in Events.cs or in your own
//        module if only your module publishes it), then Publish / Subscribe. No registration step.
//
// Unity gotchas:
//  * Handlers run synchronously on the thread that calls Publish. Unity APIs are main-thread
//    only, so background threads (sockets, HTTP callbacks) must hop to the main thread first
//    (see MainThreadDispatcher.cs) before publishing.
//  * Static state survives Play Mode when "Enter Play Mode Options" disables domain reload.
//    ResetOnPlay() clears it at the start of every Play session so stale subscribers from a
//    previous session (destroyed MonoBehaviours) are never called.
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using UnityEngine;

namespace DigitalOR.Core
{
    /// <summary>
    /// Static, typed publish/subscribe event bus used for module-to-module notifications.
    /// </summary>
    public static class EventBus
    {
        // One list of handlers per event type. Stored as Delegate so a single dictionary can hold
        // Action<A>, Action<B>, ... The cast back happens in Publish<T>.
        private static readonly Dictionary<Type, List<Delegate>> s_Handlers = new();

        /// <summary>
        /// Registers <paramref name="handler"/> for events of type <typeparamref name="T"/>.
        /// Call <see cref="Unsubscribe{T}"/> (typically in OnDisable) to avoid leaks.
        /// </summary>
        /// <typeparam name="T">The event type to listen for.</typeparam>
        /// <param name="handler">Callback invoked for every published event of that type.</param>
        public static void Subscribe<T>(Action<T> handler)
        {
            if (handler == null) return;
            if (!s_Handlers.TryGetValue(typeof(T), out var list))
            {
                list = new List<Delegate>();
                s_Handlers[typeof(T)] = list;
            }
            if (!list.Contains(handler)) list.Add(handler);
        }

        /// <summary>Removes a handler previously added with <see cref="Subscribe{T}"/>.</summary>
        /// <typeparam name="T">The event type the handler was registered for.</typeparam>
        /// <param name="handler">The same delegate instance that was subscribed.</param>
        public static void Unsubscribe<T>(Action<T> handler)
        {
            if (handler == null) return;
            if (s_Handlers.TryGetValue(typeof(T), out var list)) list.Remove(handler);
        }

        /// <summary>
        /// Delivers <paramref name="evt"/> to every subscriber of <typeparamref name="T"/>.
        /// A throwing handler is logged and skipped so one broken listener cannot stop the others.
        /// Must be called on the Unity main thread.
        /// </summary>
        /// <typeparam name="T">The event type.</typeparam>
        /// <param name="evt">The event payload.</param>
        public static void Publish<T>(T evt)
        {
            if (!s_Handlers.TryGetValue(typeof(T), out var list) || list.Count == 0) return;

            // Copy first: a handler may subscribe/unsubscribe while we iterate, which would
            // otherwise throw "collection was modified".
            var snapshot = list.ToArray();
            foreach (var d in snapshot)
            {
                try
                {
                    ((Action<T>)d).Invoke(evt);
                }
                catch (Exception e)
                {
                    Debug.LogException(e);
                }
            }
        }

        /// <summary>Removes every subscriber of every event type. Used by tests and on Play start.</summary>
        public static void Clear() => s_Handlers.Clear();

        // SubsystemRegistration runs before any scene loads, once per Play session, even when
        // domain reload is disabled. That is exactly when stale static state must be dropped.
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
        private static void ResetOnPlay() => Clear();
    }
}
