using System;
using System.IO;
using System.Runtime.InteropServices;
using UnityEngine;

public sealed class DigitalORAppShell : MonoBehaviour
{
    private bool exploring;
    private bool robot = true;
    private bool table = true;
    private bool cart = true;
    private string videoPath = "";
    private string prompt = "";
    private string feedback = "";

    private void OnGUI()
    {
        float width = Mathf.Min(Screen.width - 32, 600);
        GUILayout.BeginArea(new Rect(16, 16, width, Screen.height - 32), GUI.skin.box);
        if (exploring)
            DrawExplore();
        else
            DrawCapture();
        GUILayout.EndArea();
    }

    private void DrawCapture()
    {
        GUILayout.Label("Prepare room capture");
        if (GUILayout.Button("Choose video"))
        {
            string selectedPath = PickVideo(out string error);
            if (selectedPath != null)
                videoPath = selectedPath;
            feedback = error ?? "";
        }

        GUILayout.Label(videoPath.Length == 0 ? "No video selected." : Path.GetFileName(videoPath));
        GUILayout.Label("Objects of interest");
        robot = GUILayout.Toggle(robot, "Robot");
        table = GUILayout.Toggle(table, "Operating table");
        cart = GUILayout.Toggle(cart, "Cart");

        bool wasEnabled = GUI.enabled;
        GUI.enabled = wasEnabled && videoPath.Length > 0 && (robot || table || cart);
        if (GUILayout.Button("Continue"))
        {
            if (File.Exists(videoPath))
            {
                exploring = true;
                feedback = "";
            }
            else
            {
                videoPath = "";
                feedback = "The video is unavailable. Choose it again.";
            }
        }
        GUI.enabled = wasEnabled;
        GUILayout.Label(feedback);
    }

    private void DrawExplore()
    {
        GUILayout.Label(Path.GetFileName(videoPath));
        GUILayout.BeginHorizontal();
        if (robot) GUILayout.Label("Robot");
        if (table) GUILayout.Label("Operating table");
        if (cart) GUILayout.Label("Cart");
        GUILayout.EndHorizontal();
        GUILayout.Box("Room view placeholder", GUILayout.ExpandWidth(true),
            GUILayout.Height(Mathf.Clamp(Screen.height * 0.4f, 60, 260)));

        GUILayout.Label("Ask about the room");
        prompt = GUILayout.TextField(prompt, 1000);
        if (GUILayout.Button("Send"))
        {
            feedback = string.IsNullOrWhiteSpace(prompt)
                ? "Enter a command."
                : "Stub received: " + prompt.Trim();
            prompt = "";
        }

        GUILayout.Label(feedback);
        if (GUILayout.Button("Back"))
        {
            exploring = false;
            feedback = "";
        }
    }

    private static string PickVideo(out string error)
    {
        error = null;
#if UNITY_EDITOR_WIN || UNITY_STANDALONE_WIN
        const int capacity = 32768;
        IntPtr file = Marshal.AllocHGlobal(capacity * sizeof(char));
        try
        {
            Marshal.WriteInt16(file, 0);
            var dialog = new OpenFileName
            {
                size = Marshal.SizeOf(typeof(OpenFileName)),
                owner = GetForegroundWindow(),
                filter = "Video files (*.mp4;*.mov;*.avi;*.wmv;*.m4v)\0*.mp4;*.mov;*.avi;*.wmv;*.m4v\0\0",
                filterIndex = 1,
                file = file,
                maxFile = capacity,
                flags = 0x80000 | 0x1000 | 0x800 | 0x8 // Explorer, existing file and path, keep working directory.
            };
            if (GetOpenFileName(ref dialog))
                return Marshal.PtrToStringUni(file);

            if (CommDlgExtendedError() != 0)
                error = "Could not open the Windows file picker.";
        }
        finally
        {
            Marshal.FreeHGlobal(file);
        }
#else
        error = "This prototype uses the Windows file picker.";
#endif
        return null;
    }

#if UNITY_EDITOR_WIN || UNITY_STANDALONE_WIN
    // Field order and sizes match the Win32 OPENFILENAMEW structure.
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct OpenFileName
    {
        public int size;
        public IntPtr owner, instance;
        public string filter;
        public IntPtr customFilter;
        public int maxCustomFilter, filterIndex;
        public IntPtr file;
        public int maxFile;
        public IntPtr fileTitle;
        public int maxFileTitle;
        public string initialDirectory, title;
        public int flags;
        public ushort fileOffset, fileExtension;
        public string defaultExtension;
        public IntPtr customData, hook, templateName, reserved;
        public int reservedValue, extendedFlags;
    }

    [DllImport("comdlg32.dll", EntryPoint = "GetOpenFileNameW", CharSet = CharSet.Unicode, ExactSpelling = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetOpenFileName(ref OpenFileName dialog);

    [DllImport("comdlg32.dll")]
    private static extern uint CommDlgExtendedError();

    [DllImport("user32.dll")]
    private static extern IntPtr GetForegroundWindow();
#endif
}
