// -----------------------------------------------------------------------------------------------
// NavInput.cs  (module: Navigation)
//
// What:  The only place that reads raw keyboard/mouse input for camera navigation.
// Why:   The project currently uses Unity's legacy Input Manager (Project Settings > Player >
//        Active Input Handling = "Input Manager (Old)"). If the team switches to the new Input
//        System package later, only this file changes.
// How it connects: CameraNavigator calls these helpers every frame. InputGate (Core) suppresses
//        keyboard input while a UI text field is focused.
// Extend: add a helper for a new binding; keep key choices documented in README "Controls".
// -----------------------------------------------------------------------------------------------
using DigitalOR.Core;
using UnityEngine;

namespace DigitalOR.Navigation
{
    /// <summary>Thin input abstraction over the legacy Input Manager for camera navigation.</summary>
    public static class NavInput
    {
        /// <summary>Keyboard movement axes: x = strafe (A/D), y = vertical (Q/E), z = forward (W/S). Zero while the UI has the keyboard.</summary>
        /// <returns>Movement intent, each component in -1..1.</returns>
        public static Vector3 MoveAxes()
        {
            if (InputGate.KeyboardCapturedByUI) return Vector3.zero;
            float x = (Input.GetKey(KeyCode.D) ? 1 : 0) - (Input.GetKey(KeyCode.A) ? 1 : 0);
            float y = (Input.GetKey(KeyCode.E) ? 1 : 0) - (Input.GetKey(KeyCode.Q) ? 1 : 0);
            float z = (Input.GetKey(KeyCode.W) ? 1 : 0) - (Input.GetKey(KeyCode.S) ? 1 : 0);
            return new Vector3(x, y, z);
        }

        /// <summary>Mouse movement since last frame ("Mouse X"/"Mouse Y" axes of the Input Manager).</summary>
        /// <returns>Mouse delta in Input Manager axis units.</returns>
        public static Vector2 MouseDelta() => new(Input.GetAxis("Mouse X"), Input.GetAxis("Mouse Y"));

        /// <summary>Scroll wheel delta (positive = away from the user). Zero while the pointer is over UI.</summary>
        /// <returns>Scroll amount in notches (fractional on touchpads).</returns>
        public static float Scroll() => InputGate.PointerOverUI ? 0f : Input.mouseScrollDelta.y;

        /// <summary>True while the right mouse button is held (look in fly mode, orbit in orbit mode).</summary>
        /// <returns>Button state.</returns>
        public static bool LookHeld() => Input.GetMouseButton(1);

        /// <summary>True on the frame the right mouse button was pressed, unless the pointer is over UI.</summary>
        /// <returns>Button-down state.</returns>
        public static bool LookPressed() => Input.GetMouseButtonDown(1) && !InputGate.PointerOverUI;

        /// <summary>True while the middle mouse button is held (pan in orbit mode).</summary>
        /// <returns>Button state.</returns>
        public static bool PanHeld() => Input.GetMouseButton(2);

        /// <summary>True while Shift is held (fast movement).</summary>
        /// <returns>Modifier state.</returns>
        public static bool Fast() => !InputGate.KeyboardCapturedByUI && (Input.GetKey(KeyCode.LeftShift) || Input.GetKey(KeyCode.RightShift));

        /// <summary>True while Ctrl is held (slow movement; also "save viewpoint" with a digit).</summary>
        /// <returns>Modifier state.</returns>
        public static bool Ctrl() => !InputGate.KeyboardCapturedByUI && (Input.GetKey(KeyCode.LeftControl) || Input.GetKey(KeyCode.RightControl));

        /// <summary>True on the frame <paramref name="key"/> was pressed, unless the UI has the keyboard.</summary>
        /// <param name="key">Key to test.</param>
        /// <returns>Key-down state.</returns>
        public static bool Pressed(KeyCode key) => !InputGate.KeyboardCapturedByUI && Input.GetKeyDown(key);
    }
}
