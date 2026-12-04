// Prints the Unity Editor console, first line of each entry, separated by " ## ".
// Usage: unity command script eval --project-path <project> --no-banner --file Tools/dev/read_console.cs
// Reads the Editor console entries through UnityEditor.LogEntries (internal API) via reflection.
var asm = typeof(UnityEditor.Editor).Assembly;
var le = asm.GetType("UnityEditor.LogEntries");
var entryType = asm.GetType("UnityEditor.LogEntry");
var flags = System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic;
int count = (int)le.GetMethod("StartGettingEntries", flags).Invoke(null, null);
var sb = new System.Text.StringBuilder();
sb.Append("count=" + count + "\n");
var entry = System.Activator.CreateInstance(entryType);
var getEntry = le.GetMethod("GetEntryInternal", flags);
var msgField = entryType.GetField("message");
var modeField = entryType.GetField("mode");
for (int i = 0; i < count && i < 80; i++)
{
    getEntry.Invoke(null, new object[] { i, entry });
    string msg = (string)msgField.GetValue(entry);
    int mode = (int)modeField.GetValue(entry);
    var first = msg.Split((char)10)[0];
    if (first.Length > 200) first = first.Substring(0, 200);
    sb.Append("[" + i + "] m=" + mode + " " + first + " ## ");
}
le.GetMethod("EndGettingEntries", flags).Invoke(null, null);
return sb.ToString();
