// Offline pick test (Edit mode, no Play needed): builds the pick cloud from the .ply and "clicks" a
// 16x9 grid of pixels (1920x1080, 60 deg vertical FOV) from 5 positions x 4 directions inside the
// room, in file coordinates. Prints the success rate. Edit MINOP / STOP / RINGS to compare settings.
var path = System.IO.Path.Combine(UnityEngine.Application.streamingAssetsPath, "Splats/camera_v3.ply");
float MINOP = 0.01f, STOP = 0.5f; float[] RINGS = new[] { 3f, 6f };
var cloud = DigitalOR.Splat.SplatPickCloud.Build(path, MINOP, 3000000, out var info);
DigitalOR.Splat.PlyPositionStats.TryComputePercentileBox(path, 2, 98, 2000000, out var box, out _);
float tanV = UnityEngine.Mathf.Tan(30f * UnityEngine.Mathf.Deg2Rad), tanH = tanV * 16f / 9f;
float perPixel = 2f * tanV / 1080f;
int ok = 0, total = 0, scattered = 0, none = 0;
var sw = System.Diagnostics.Stopwatch.StartNew();
var offsets = new[] { UnityEngine.Vector3.zero, new UnityEngine.Vector3(0.25f,0,0), new UnityEngine.Vector3(-0.25f,0,0), new UnityEngine.Vector3(0,0,0.25f), new UnityEngine.Vector3(0,0,-0.25f) };
foreach (var o in offsets)
{
  var cam = box.center + UnityEngine.Vector3.Scale(o, box.size);
  for (int yaw = 0; yaw < 360; yaw += 90)
  {
    var rot = UnityEngine.Quaternion.Euler(15f, yaw, 0f);
    for (int gx = 0; gx < 16; gx++) for (int gy = 0; gy < 9; gy++)
    {
      float u = (gx + 0.5f) / 16f * 2f - 1f, v = (gy + 0.5f) / 9f * 2f - 1f;
      var dir = rot * new UnityEngine.Vector3(u * tanH, v * tanV, 1f).normalized;
      total++;
      if (cloud.TryPick(cam, dir, perPixel, STOP, RINGS, 4, 8f, out _, out var why)) ok++;
      else if (why.Contains("transparent")) scattered++; else none++;
    }
  }
}
return $"{info} | box {box.size} | picks ok {ok}/{total} ({100f*ok/total:0}%), too transparent {scattered}, nothing {none} | {sw.ElapsedMilliseconds} ms";
