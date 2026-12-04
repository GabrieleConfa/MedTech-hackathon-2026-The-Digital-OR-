// -----------------------------------------------------------------------------------------------
// InputGate.cs  (module: Core)
//
// What:  Shared flags that say "the keyboard / mouse currently belongs to a UI element".
// Why:   When the user types "fly to the robot" into the request box, W/A/S/D must not also move
//        the camera, and clicking the log panel must not pick a measurement point. UI code
//        (the UI module's console, the Measurement module's calibration dialog, ...) claims the
//        keyboard or pointer; Navigation and Measurement check the flags. None of them know
//        about each other.
// How:   Claims are per owner (a short string such as "ui.console"), so two UI elements cannot
//        overwrite each other's state: the keyboard is captured while ANY owner claims it.
// Extend: a new UI element calls SetKeyboardCapture("my.owner", focused) whenever its focus
//        changes (calling it every frame is fine) and releases the claim when it closes.
// -----------------------------------------------------------------------------------------------
using System.Collections.Generic;
using UnityEngine;

namespace DigitalOR.Core
{
    /// <summary>
    /// Shared flags telling scene-interaction code whether the UI currently owns keyboard or mouse.
    /// </summary>
    public static class InputGate
    {
        private static readonly HashSet<string> s_KeyboardOwners = new();
        private static readonly HashSet<string> s_PointerOwners = new();

        /// <summary>True while any UI element has keyboard focus. Camera and hotkeys should ignore keys.</summary>
        public static bool KeyboardCapturedByUI => s_KeyboardOwners.Count > 0;

        /// <summary>True while the mouse is over any UI panel. Scene clicks (picking, scroll) should be ignored.</summary>
        public static bool PointerOverUI => s_PointerOwners.Count > 0;

        /// <summary>Claims or releases the keyboard for <paramref name="owner"/>.</summary>
        /// <param name="owner">Stable id of the UI element, e.g. "ui.console".</param>
        /// <param name="captured">True while the element has keyboard focus.</param>
        public static void SetKeyboardCapture(string owner, bool captured)
        {
            if (captured) s_KeyboardOwners.Add(owner);
            else s_KeyboardOwners.Remove(owner);
        }

        /// <summary>Claims or releases the pointer for <paramref name="owner"/>.</summary>
        /// <param name="owner">Stable id of the UI element.</param>
        /// <param name="over">True while the mouse is over the element.</param>
        public static void SetPointerOver(string owner, bool over)
        {
            if (over) s_PointerOwners.Add(owner);
            else s_PointerOwners.Remove(owner);
        }

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
        private static void ResetOnPlay()
        {
            s_KeyboardOwners.Clear();
            s_PointerOwners.Clear();
        }
    }
}
