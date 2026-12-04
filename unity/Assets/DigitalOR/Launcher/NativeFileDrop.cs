// -----------------------------------------------------------------------------------------------
// NativeFileDrop.cs  (module: Launcher)
//
// What:  Files dragged from Windows Explorer onto the app window, in a Windows player build.
//        DragAcceptFiles marks the Unity window as a drop target; a WH_GETMESSAGE hook on the
//        window's thread catches WM_DROPFILES and reads the paths (DragQueryFile).
// Why:   Unity has no OS drag-and-drop for standalone players. The Editor's Game view does not
//        pass OS drops to the game either, so in the Editor the start menu offers Browse.
// How it connects: StartMenu calls Install() once and TryDequeue() every frame. The hook runs
//        on the window thread (possibly not the main thread), so paths go through a queue.
// Extend: Linux/macOS players (no equivalent here).
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Concurrent;
#if UNITY_STANDALONE_WIN && !UNITY_EDITOR
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
#endif

namespace DigitalOR.Launcher
{
    /// <summary>OS file drag and drop onto the player window (Windows players only).</summary>
    public static class NativeFileDrop
    {
        private static readonly ConcurrentQueue<string[]> s_Dropped = new();

        /// <summary>True where dropping files on the window works (Windows player builds).</summary>
        public static bool Supported =>
#if UNITY_STANDALONE_WIN && !UNITY_EDITOR
            true;
#else
            false;
#endif

        /// <summary>True after a successful Install.</summary>
        public static bool Installed { get; private set; }

        /// <summary>Next dropped file list, if any (main thread).</summary>
        public static bool TryDequeue(out string[] files) => s_Dropped.TryDequeue(out files);

#if UNITY_STANDALONE_WIN && !UNITY_EDITOR
        private delegate IntPtr HookProc(int code, IntPtr wParam, IntPtr lParam);
        private delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);

        [StructLayout(LayoutKind.Sequential)]
        private struct Msg { public IntPtr hwnd; public uint message; public IntPtr wParam; public IntPtr lParam; public uint time; public int ptX; public int ptY; }

        private const int WhGetMessage = 3;
        private const uint WmDropFiles = 0x0233;
        private const int PmRemove = 1;

        [DllImport("user32.dll", SetLastError = true)] private static extern IntPtr SetWindowsHookEx(int idHook, HookProc fn, IntPtr hMod, uint threadId);
        [DllImport("user32.dll")] private static extern bool UnhookWindowsHookEx(IntPtr hook);
        [DllImport("user32.dll")] private static extern IntPtr CallNextHookEx(IntPtr hook, int code, IntPtr wParam, IntPtr lParam);
        [DllImport("user32.dll")] private static extern bool EnumWindows(EnumWindowsProc fn, IntPtr lParam);
        [DllImport("user32.dll")] private static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint processId);
        [DllImport("user32.dll", CharSet = CharSet.Unicode)] private static extern int GetClassName(IntPtr hWnd, StringBuilder name, int max);
        [DllImport("shell32.dll")] private static extern void DragAcceptFiles(IntPtr hWnd, bool accept);
        [DllImport("shell32.dll", CharSet = CharSet.Unicode)] private static extern uint DragQueryFile(IntPtr hDrop, uint index, StringBuilder file, uint size);
        [DllImport("shell32.dll")] private static extern void DragFinish(IntPtr hDrop);

        // Kept in a static field: the native side holds only a pointer, the GC must not collect it.
        private static HookProc s_Proc;
        private static IntPtr s_Hook = IntPtr.Zero;
        private static IntPtr s_Window = IntPtr.Zero;
        // EnumWindows search state: IL2CPP accepts only static callbacks (no captured locals).
        private static EnumWindowsProc s_Enum;
        private static uint s_Pid;
        private static IntPtr s_Found;

        /// <summary>Makes the player window accept dropped files. Safe to call more than once.</summary>
        public static void Install()
        {
            if (Installed) return;
            s_Pid = (uint)Process.GetCurrentProcess().Id;
            s_Found = IntPtr.Zero;
            s_Enum = FindUnityWindow;
            EnumWindows(s_Enum, IntPtr.Zero);
            IntPtr found = s_Found;
            if (found == IntPtr.Zero) { UnityEngine.Debug.LogWarning("[Launcher] Unity window not found: drag and drop disabled (use Browse)."); return; }
            uint thread = GetWindowThreadProcessId(found, out _);
            s_Proc = Callback;
            // Thread hook in this process: hMod must be null (the procedure is in this process).
            s_Hook = SetWindowsHookEx(WhGetMessage, s_Proc, IntPtr.Zero, thread);
            if (s_Hook == IntPtr.Zero) { UnityEngine.Debug.LogWarning($"[Launcher] SetWindowsHookEx failed ({Marshal.GetLastWin32Error()}): drag and drop disabled."); return; }
            s_Window = found;
            DragAcceptFiles(found, true);
            Installed = true;
        }

        /// <summary>Stops accepting drops (on quit).</summary>
        public static void Uninstall()
        {
            if (!Installed) return;
            DragAcceptFiles(s_Window, false);
            UnhookWindowsHookEx(s_Hook);
            s_Hook = IntPtr.Zero;
            Installed = false;
        }

        [AOT.MonoPInvokeCallback(typeof(EnumWindowsProc))]
        private static bool FindUnityWindow(IntPtr h, IntPtr _)
        {
            GetWindowThreadProcessId(h, out uint owner);
            if (owner != s_Pid) return true;
            var sb = new StringBuilder(64);
            GetClassName(h, sb, sb.Capacity);
            if (sb.ToString() != "UnityWndClass") return true;
            s_Found = h;
            return false; // stop enumerating
        }

        [AOT.MonoPInvokeCallback(typeof(HookProc))]
        private static IntPtr Callback(int code, IntPtr wParam, IntPtr lParam)
        {
            // WH_GETMESSAGE also sees PeekMessage(PM_NOREMOVE): the same message can arrive twice.
            // Handle it only when it is removed from the queue, or DragFinish would free hDrop twice.
            if (code == 0 && wParam.ToInt64() == PmRemove && lParam != IntPtr.Zero)
            {
                var msg = Marshal.PtrToStructure<Msg>(lParam);
                if (msg.message == WmDropFiles)
                {
                    try
                    {
                        uint count = DragQueryFile(msg.wParam, 0xFFFFFFFF, null, 0);
                        var files = new string[count];
                        for (uint i = 0; i < count; i++)
                        {
                            var sb = new StringBuilder((int)DragQueryFile(msg.wParam, i, null, 0) + 1);
                            DragQueryFile(msg.wParam, i, sb, (uint)sb.Capacity);
                            files[i] = sb.ToString();
                        }
                        if (count > 0) s_Dropped.Enqueue(files);
                    }
                    finally
                    {
                        DragFinish(msg.wParam);
                        // hDrop is freed: turn the message into WM_NULL so the window never sees it.
                        Marshal.WriteInt32(lParam, IntPtr.Size, 0);
                    }
                }
            }
            return CallNextHookEx(s_Hook, code, wParam, lParam);
        }
#else
        /// <summary>No-op outside Windows players.</summary>
        public static void Install() { }

        /// <summary>No-op outside Windows players.</summary>
        public static void Uninstall() { }
#endif
    }
}
