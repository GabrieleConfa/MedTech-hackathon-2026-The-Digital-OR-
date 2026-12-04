// In Play mode: picks the splat at five screen positions from the current camera and times it.
var cam = UnityEngine.Camera.main;
var sb = new System.Text.StringBuilder();
DigitalOR.Core.Services.TryGet<DigitalOR.Core.ISplatScene>(out var s);
sb.Append("splats=" + s.SplatCount + " bounds=" + s.WorldBounds.size + " cam=" + cam.transform.position + " | ");
float px = DigitalOR.Measurement.PointPicker.PixelAngle(cam);
var sw = System.Diagnostics.Stopwatch.StartNew();
foreach (var f in new[]{ new UnityEngine.Vector2(0.5f,0.5f), new UnityEngine.Vector2(0.3f,0.5f), new UnityEngine.Vector2(0.7f,0.5f), new UnityEngine.Vector2(0.5f,0.2f), new UnityEngine.Vector2(0.5f,0.8f) })
{
  var ray = cam.ViewportPointToRay(new UnityEngine.Vector3(f.x, f.y, 0));
  bool ok = DigitalOR.Measurement.PointPicker.TryPick(ray, px, 6f, out var p, out var id, out var why);
  sb.Append(f + ": " + (ok ? ("hit " + p + " d=" + UnityEngine.Vector3.Distance(cam.transform.position, p).ToString("0.00")) : ("miss " + why)) + " | ");
}
sb.Append("5 picks ms=" + sw.ElapsedMilliseconds);
return sb.ToString();
