// -----------------------------------------------------------------------------------------------
// BoxMath.cs  (module: Core)
//
// What:  Pure geometry helpers for oriented boxes (the shape every registry object has):
//        closest point on a box, ray-box intersection, and closest points between two boxes.
// Why:   Measurement (distances before proxy colliders exist), point picking (clicking registry
//        boxes when there is no collider) and the clearance stub all need the same math. Pure
//        static functions are easy to unit test and have no Unity scene dependencies.
// Extend: add more shapes (capsule, sphere) here when the registry supports them.
//
// Math, step by step:
//  * An oriented box = centre c, rotation R, half-size h. A world point p in the box's local
//    frame is q = R^-1 (p - c). In that frame the box is axis-aligned: |q.x|<=h.x, etc.
//  * Closest point on the (solid) box to p: clamp q to [-h, h] per axis, transform back:
//    c + R * clamp(q). If p is inside, the clamp changes nothing and the distance is 0.
//  * Ray-box ("slab" test): in local space, intersect the ray with each pair of parallel planes
//    (slabs) x = +-h.x, ... Each slab gives an entry and exit distance; the ray hits the box
//    when the largest entry is <= the smallest exit.
//  * Box-box closest points: alternate projections. Start from A's centre, project onto B,
//    project that onto A, and so on. For two convex sets this converges to a closest pair
//    (or to a common point when they overlap, giving distance 0). 32 iterations are plenty
//    for boxes, which converge in a handful of steps in practice.
// -----------------------------------------------------------------------------------------------
using UnityEngine;

namespace DigitalOR.Core
{
    /// <summary>Geometry helpers for oriented boxes (centre, full size, rotation).</summary>
    public static class BoxMath
    {
        /// <summary>Closest point on (or inside) a solid oriented box to <paramref name="p"/>.</summary>
        /// <param name="center">Box centre.</param>
        /// <param name="size">Full box edge lengths.</param>
        /// <param name="rotation">Box orientation.</param>
        /// <param name="p">Query point.</param>
        /// <returns>The closest point (equals p when p is inside the box).</returns>
        public static Vector3 ClosestPoint(Vector3 center, Vector3 size, Quaternion rotation, Vector3 p)
        {
            var half = size * 0.5f;
            var q = Quaternion.Inverse(rotation) * (p - center);
            q = new Vector3(Mathf.Clamp(q.x, -half.x, half.x), Mathf.Clamp(q.y, -half.y, half.y), Mathf.Clamp(q.z, -half.z, half.z));
            return center + rotation * q;
        }

        /// <summary>Closest point on a registry object's box.</summary>
        /// <param name="o">The object.</param>
        /// <param name="p">Query point.</param>
        /// <returns>The closest point.</returns>
        public static Vector3 ClosestPoint(SceneObjectInfo o, Vector3 p) => ClosestPoint(o.center, o.size, o.rotation, p);

        /// <summary>Intersects a ray with an oriented box (slab test in box-local space).</summary>
        /// <param name="ray">World-space ray (direction need not be normalized).</param>
        /// <param name="center">Box centre.</param>
        /// <param name="size">Full box edge lengths.</param>
        /// <param name="rotation">Box orientation.</param>
        /// <param name="distance">Distance along the normalized ray to the entry point (0 if the origin is inside).</param>
        /// <returns>True when the ray hits the box in front of its origin.</returns>
        public static bool RayIntersect(Ray ray, Vector3 center, Vector3 size, Quaternion rotation, out float distance)
        {
            var inv = Quaternion.Inverse(rotation);
            var o = inv * (ray.origin - center);
            var d = inv * ray.direction.normalized;
            var half = size * 0.5f;
            float tMin = float.NegativeInfinity, tMax = float.PositiveInfinity;
            for (int axis = 0; axis < 3; axis++)
            {
                float oa = o[axis], da = d[axis], ha = half[axis];
                if (Mathf.Abs(da) < 1e-8f)
                {
                    // Ray parallel to this slab: it either always or never lies between the planes.
                    if (oa < -ha || oa > ha) { distance = 0; return false; }
                    continue;
                }
                float t1 = (-ha - oa) / da, t2 = (ha - oa) / da;
                if (t1 > t2) (t1, t2) = (t2, t1);
                tMin = Mathf.Max(tMin, t1);
                tMax = Mathf.Min(tMax, t2);
                if (tMin > tMax) { distance = 0; return false; }
            }
            if (tMax < 0) { distance = 0; return false; } // box entirely behind the ray
            distance = Mathf.Max(0f, tMin);
            return true;
        }

        /// <summary>Approximate closest pair of points between two oriented boxes (alternating projections).</summary>
        /// <param name="a">First object.</param>
        /// <param name="b">Second object.</param>
        /// <param name="onA">Closest point on A.</param>
        /// <param name="onB">Closest point on B.</param>
        /// <returns>Distance between the points (0 when the boxes overlap).</returns>
        public static float ClosestPair(SceneObjectInfo a, SceneObjectInfo b, out Vector3 onA, out Vector3 onB)
        {
            onA = a.center;
            onB = ClosestPoint(b, onA);
            for (int i = 0; i < 32; i++)
            {
                var nextA = ClosestPoint(a, onB);
                var nextB = ClosestPoint(b, nextA);
                bool converged = (nextA - onA).sqrMagnitude < 1e-12f && (nextB - onB).sqrMagnitude < 1e-12f;
                onA = nextA;
                onB = nextB;
                if (converged) break;
            }
            return Vector3.Distance(onA, onB);
        }
    }
}
