// -----------------------------------------------------------------------------------------------
// MeasurementService.cs  (module: Measurement)
//
// What:  Distance queries: point-to-point, object-to-object, object-to-nearest-surface.
//        Implements Core's IMeasurementService.
// Why:   "How far is the robot from the patient table?" is the advanced challenge task. The
//        command layer and the clearance stub ask this service; it decides HOW to measure
//        (proxy colliders when available, registry boxes otherwise) and always formats the
//        result through ISceneScale, so no caller can accidentally show uncalibrated meters.
// How it connects: resolves IObjectRegistry, IProxyGeometry and ISceneScale through Services at
//        call time (all optional except the registry for object queries).
// Extend: a more precise method (e.g. distance between segmented Gaussian point sets with a
//        KD-tree) can be added as another branch; set MeasurementResult.method accordingly so
//        the UI and JSON senders can tell which method produced a number.
//
// Accuracy notes (shown to users through `method`):
//   * "proxy-collider": exact for the proxy shapes, which are themselves approximations of the
//     real geometry (boxes, voxels or an offline mesh).
//   * "bounding-box": distance between oriented boxes. Boxes enclose the object, so this
//     UNDER-estimates the true clearance (conservative), and overlapping boxes report 0.
// -----------------------------------------------------------------------------------------------
using System.Collections.Generic;
using DigitalOR.Core;
using UnityEngine;

namespace DigitalOR.Measurement
{
    /// <summary>Distance queries between points and registry objects; implements <see cref="IMeasurementService"/>.</summary>
    [DefaultExecutionOrder(-440)]
    public sealed class MeasurementService : MonoBehaviour, IMeasurementService
    {
        /// <summary>Ignored tags for nearest-surface queries.</summary>
        [SerializeField] private MeasurementConfig config;

        private void Awake()
        {
            if (config == null) config = ScriptableObject.CreateInstance<MeasurementConfig>();
            Services.Register<IMeasurementService>(this);
        }

        private void OnDestroy() => Services.Unregister<IMeasurementService>(this);

        /// <inheritdoc />
        public MeasurementResult MeasurePoints(Vector3 a, Vector3 b) => Build(a, b, "points");

        /// <inheritdoc />
        public bool TryMeasureObjects(string fromId, string toId, out MeasurementResult result, out string error)
        {
            result = default;
            if (!TryResolvePair(fromId, toId, out var a, out var b, out error)) return false;

            // Prefer proxies: they follow the shape more closely than the enclosing boxes.
            if (Services.TryGet<IProxyGeometry>(out var proxy) && proxy.HasProxyFor(a.id) && proxy.HasProxyFor(b.id) &&
                proxy.TryClosestPair(a.id, other => other == b.id, out var pa, out var pb, out _))
            {
                result = Build(pa, pb, "proxy-collider");
                return true;
            }

            BoxMath.ClosestPair(a, b, out var qa, out var qb);
            result = Build(qa, qb, "bounding-box");
            return true;
        }

        /// <inheritdoc />
        public bool TryMeasureToNearestSurface(string objectId, out MeasurementResult result, out string nearestObjectId, out string error)
        {
            result = default;
            nearestObjectId = null;
            if (!Services.TryGet<IObjectRegistry>(out var reg)) { error = "No object registry in the scene."; return false; }
            if (!reg.TryResolve(objectId, out var a)) { error = UnknownObject(reg, objectId); return false; }

            // Proxy path: closest foreign collider, skipping ignored-tag objects (floor, walls).
            if (Services.TryGet<IProxyGeometry>(out var proxy) && proxy.HasProxyFor(a.id) &&
                proxy.TryClosestPair(a.id, other => !IsIgnored(reg, other), out var pa, out var pb, out var otherId))
            {
                nearestObjectId = otherId;
                result = Build(pa, pb, "proxy-collider");
                error = null;
                return true;
            }

            // Box path: nearest other registry object.
            float best = float.PositiveInfinity;
            foreach (var o in reg.All)
            {
                if (o.id == a.id || IsIgnored(reg, o.id)) continue;
                float d = BoxMath.ClosestPair(a, o, out var qa, out var qb);
                if (d < best)
                {
                    best = d;
                    nearestObjectId = o.id;
                    result = Build(qa, qb, "bounding-box");
                }
            }
            if (nearestObjectId == null)
            {
                error = "There is no other (non-ignored) object or proxy surface to measure against.";
                return false;
            }
            error = null;
            return true;
        }

        // ------------------------------------------------------------------ helpers -------------

        private bool IsIgnored(IObjectRegistry reg, string otherId)
        {
            if (otherId == null) return false; // unlabeled geometry (e.g. voxels) counts as a surface
            if (!reg.TryResolve(otherId, out var o) || o.tags == null) return false;
            foreach (var t in config.nearestSurfaceIgnoredTags)
                if (o.tags.Contains(t)) return true;
            return false;
        }

        private static bool TryResolvePair(string fromId, string toId, out SceneObjectInfo a, out SceneObjectInfo b, out string error)
        {
            a = b = null;
            if (!Services.TryGet<IObjectRegistry>(out var reg)) { error = "No object registry in the scene."; return false; }
            if (!reg.TryResolve(fromId, out a)) { error = UnknownObject(reg, fromId); return false; }
            if (!reg.TryResolve(toId, out b)) { error = UnknownObject(reg, toId); return false; }
            if (a.id == b.id) { error = $"'{fromId}' and '{toId}' are the same object."; return false; }
            error = null;
            return true;
        }

        private static string UnknownObject(IObjectRegistry reg, string name)
        {
            var ids = new List<string>();
            foreach (var o in reg.All) ids.Add(o.id);
            return $"Unknown object '{name}'. Known objects: {string.Join(", ", ids)}.";
        }

        // Every result passes through ISceneScale, so meters are reported only when calibrated.
        private static MeasurementResult Build(Vector3 a, Vector3 b, string method)
        {
            float units = Vector3.Distance(a, b);
            var r = new MeasurementResult { pointA = a, pointB = b, sceneUnits = units, method = method, meters = float.NaN };
            if (Services.TryGet<ISceneScale>(out var scale))
            {
                r.metersValid = scale.IsCalibrated;
                if (r.metersValid) r.meters = scale.ToMeters(units);
                r.display = scale.FormatDistance(units);
            }
            else
            {
                r.display = $"{units:0.###} units (no scale component)";
            }
            return r;
        }
    }
}
