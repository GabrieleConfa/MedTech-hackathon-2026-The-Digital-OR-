// -----------------------------------------------------------------------------------------------
// NativeFileDialog.cs  (module: Launcher)
//
// What:  "Browse..." for a video file: Unity's file panel in the Editor, the Windows Open dialog
//        (comdlg32 GetOpenFileNameW) in a Windows player. Other players: not available (the
//        start menu's path field still works).
// Why:   Drag and drop works only in Windows player builds; Browse works everywhere we demo.
// How it connects: StartMenu calls it from Update (not OnGUI: a modal loop inside an OnGUI pass
//        can break the GUILayout state). It is modal and returns the chosen path or null.
// -----------------------------------------------------------------------------------------------
using System;
#if UNITY_STANDALONE_WIN && !UNITY_EDITOR
using System.Runtime.InteropServices;
#endif

namespace DigitalOR.Launcher
{
    /// <summary>Modal "open file" dialog.</summary>
    public static class NativeFileDialog
    {
        /// <summary>True where a dialog can be shown (Editor, Windows player).</summary>
        public static bool Supported =>
#if UNITY_EDITOR || UNITY_STANDALONE_WIN
            true;
#else
            false;
#endif

        /// <summary>Shows the dialog; returns the chosen file or null.</summary>
        /// <param name="title">Window title.</param>
        /// <param name="extensions">Extensions without dots, e.g. "mp4", "mov".</param>
        public static string OpenFile(string title, params string[] extensions)
        {
#if UNITY_EDITOR
            var path = UnityEditor.EditorUtility.OpenFilePanelWithFilters(title, "", new[] { "Video", string.Join(",", extensions), "All files", "*" });
            return string.IsNullOrEmpty(path) ? null : path;
#elif UNITY_STANDALONE_WIN
            return OpenWindows(title, extensions);
#else
            return null;
#endif
        }

#if UNITY_STANDALONE_WIN && !UNITY_EDITOR
        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        private struct OpenFileName
        {
            public int lStructSize; public IntPtr hwndOwner; public IntPtr hInstance;
            public string lpstrFilter; public string lpstrCustomFilter; public int nMaxCustFilter; public int nFilterIndex;
            public IntPtr lpstrFile; public int nMaxFile; public string lpstrFileTitle; public int nMaxFileTitle;
            public string lpstrInitialDir; public string lpstrTitle; public int Flags;
            public short nFileOffset; public short nFileExtension; public string lpstrDefExt;
            public IntPtr lCustData; public IntPtr lpfnHook; public string lpTemplateName;
            public IntPtr pvReserved; public int dwReserved; public int FlagsEx;
        }

        [DllImport("comdlg32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern bool GetOpenFileNameW(ref OpenFileName ofn);

        [DllImport("user32.dll")] private static extern IntPtr GetActiveWindow();

        private const int OfnFileMustExist = 0x1000, OfnPathMustExist = 0x800, OfnNoChangeDir = 0x8, OfnExplorer = 0x80000;
        private const int MaxPath = 4096;

        private static string OpenWindows(string title, string[] extensions)
        {
            var pattern = string.Join(";", Array.ConvertAll(extensions, e => "*." + e));
            var buffer = Marshal.AllocHGlobal(MaxPath * 2);
            try
            {
                Marshal.Copy(new byte[MaxPath * 2], 0, buffer, MaxPath * 2); // empty, null-terminated
                var ofn = new OpenFileName
                {
                    lStructSize = Marshal.SizeOf<OpenFileName>(),
                    // Owned by the app window: modal, and never hidden behind a fullscreen player.
                    hwndOwner = GetActiveWindow(),
                    // Pairs "label\0pattern\0", ended by an extra \0 (the marshaller keeps embedded nulls).
                    lpstrFilter = $"Video ({pattern})\0{pattern}\0All files\0*.*\0\0",
                    nFilterIndex = 1,
                    lpstrFile = buffer,
                    nMaxFile = MaxPath,
                    lpstrTitle = title,
                    // NOCHANGEDIR: the dialog must not change the working directory of the app.
                    Flags = OfnFileMustExist | OfnPathMustExist | OfnNoChangeDir | OfnExplorer,
                };
                return GetOpenFileNameW(ref ofn) ? Marshal.PtrToStringUni(buffer) : null;
            }
            finally { Marshal.FreeHGlobal(buffer); }
        }
#endif
    }
}
