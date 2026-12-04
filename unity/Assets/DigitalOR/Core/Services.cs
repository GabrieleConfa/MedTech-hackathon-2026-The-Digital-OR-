// -----------------------------------------------------------------------------------------------
// Services.cs  (module: Core)
//
// What:  A minimal service locator: a map from an interface type (e.g. ISceneScale) to the one
//        object that currently implements it.
// Why:   Modules must not reference each other. Instead, a module that *provides* something
//        registers itself under a Core interface, and a module that *needs* it asks Services for
//        that interface. Example: the Commands module calls Services.Get<IMeasurementService>()
//        without knowing that DigitalOR.Measurement.MeasurementService exists.
// How it connects: interfaces live in Core/Contracts. Each providing MonoBehaviour calls
//        Services.Register<IThing>(this) in Awake and Services.Unregister<IThing>(this) in
//        OnDestroy. Consumers resolve lazily (at call time, not in Awake) so the order in which
//        Unity runs Awake on different objects does not matter.
// Extend: add an interface to Core/Contracts, implement it in your module, register it.
//        To swap an implementation (e.g. a different splat renderer), register a different
//        object under the same interface; consumers do not change.
//
// Unity gotchas: same static-state caveat as EventBus (cleared at the start of each Play session).
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using UnityEngine;

namespace DigitalOR.Core
{
    /// <summary>
    /// Static service locator mapping a contract type to its current implementation.
    /// </summary>
    public static class Services
    {
        private static readonly Dictionary<Type, object> s_Services = new();

        /// <summary>
        /// Registers <paramref name="implementation"/> as the provider of <typeparamref name="T"/>.
        /// A later registration replaces an earlier one (last writer wins) and logs a warning,
        /// because two providers of the same contract usually means a scene setup mistake.
        /// </summary>
        /// <typeparam name="T">The contract (usually an interface from Core/Contracts).</typeparam>
        /// <param name="implementation">The object implementing the contract.</param>
        public static void Register<T>(T implementation) where T : class
        {
            if (implementation == null) return;
            if (s_Services.TryGetValue(typeof(T), out var existing) && !ReferenceEquals(existing, implementation) && IsAlive(existing))
                Debug.LogWarning($"[Services] Replacing provider of {typeof(T).Name}: {existing} -> {implementation}");
            s_Services[typeof(T)] = implementation;
        }

        /// <summary>
        /// Removes the registration of <typeparamref name="T"/>, but only if it still points at
        /// <paramref name="implementation"/> (so a destroyed old provider cannot remove a newer one).
        /// </summary>
        /// <typeparam name="T">The contract type.</typeparam>
        /// <param name="implementation">The provider that is going away.</param>
        public static void Unregister<T>(T implementation) where T : class
        {
            if (s_Services.TryGetValue(typeof(T), out var existing) && ReferenceEquals(existing, implementation))
                s_Services.Remove(typeof(T));
        }

        /// <summary>Tries to find the provider of <typeparamref name="T"/>.</summary>
        /// <typeparam name="T">The contract type.</typeparam>
        /// <param name="service">The provider, or null when none is registered.</param>
        /// <returns>True when a live provider is registered.</returns>
        public static bool TryGet<T>(out T service) where T : class
        {
            if (s_Services.TryGetValue(typeof(T), out var obj) && IsAlive(obj))
            {
                service = (T)obj;
                return true;
            }
            service = null;
            return false;
        }

        /// <summary>Returns the provider of <typeparamref name="T"/>, or null when none is registered.</summary>
        /// <typeparam name="T">The contract type.</typeparam>
        /// <returns>The provider or null.</returns>
        public static T Get<T>() where T : class => TryGet<T>(out var s) ? s : null;

        /// <summary>Removes all registrations. Used by tests and at the start of each Play session.</summary>
        public static void Clear() => s_Services.Clear();

        // A destroyed MonoBehaviour is not C#-null, but Unity's overloaded == says it equals null.
        // Casting to UnityEngine.Object and comparing uses that overload, so destroyed providers
        // are treated as "not registered" instead of throwing MissingReferenceException later.
        private static bool IsAlive(object obj)
        {
            if (obj == null) return false;
            if (obj is UnityEngine.Object uo) return uo != null;
            return true;
        }

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
        private static void ResetOnPlay() => Clear();
    }
}
