// -----------------------------------------------------------------------------------------------
// SplatPickCloud.cs  (module: Splat)
//
// What:  The Gaussians of a .ply file (position, rotation, size, opacity), kept in memory so that a
//        mouse ray can pick the 3D point the user sees under the cursor.
// Why:   Measuring, calibrating and checking lengths need points ON the room. The splat package
//        renders on the GPU and offers no picking, so the Gaussians are read again from the file
//        (the package's source is not modified).
// How it connects: SplatSceneHost builds it on a worker thread after a .ply has loaded and answers
//        ISplatScene.TryPickSplat with it. PointPicker (Measurement) calls that for clicks and for
//        the hover marker.
// Extend: a spatial grid would make a pick O(hits) instead of O(Gaussians); not needed so far
//        (a few ms per ray for 700k Gaussians).
//
// How a pick works ("ray marching through the Gaussians", like the renderer computes depth):
//   1. Every Gaussian is an ellipsoid: centre mu, rotation R, standard deviations s (per axis).
//      Along a ray x(t) = o + t d its density peaks where the Mahalanobis distance is smallest.
//      In the Gaussian's own scaled frame (o' = S^-1 R^T (o - mu), d' = S^-1 R^T d) that is
//      t* = -(o'.d') / (d'.d'), with squared distance m2 = o'.o' - (o'.d')^2 / (d'.d').
//      Its contribution to the pixel is alpha = opacity * exp(-m2 / 2).
//   2. Sort the hits by t* and composite front to back: transmittance T *= (1 - alpha). The
//      picked depth is where T first drops below 1 - stopOpacity (0.5 = half opaque): the surface
//      that the rendered image shows at that pixel.
//   3. Cheap pre-filter first: skip a Gaussian when the ray passes farther than 3 sigma_max from
//      its centre (alpha there is below 1.2 % of its opacity).
//   4. If the exact pixel does not become opaque enough (a gap in the splat), retry with rays a
//      few pixels around it and take the nearest hit, so small holes do not block a click.
// Files without scale/rotation properties fall back to the nearest cluster of splat centres.
// ACCURACY: the depth where the pixel becomes half opaque is close to the real surface when the
// reconstruction is sharp there; on blurry areas it can be in front of or behind it. The
// check-length assessment measures the resulting error.
// Thread safety: Build runs on a worker thread (no Unity objects); TryPick runs on the main thread
// and only reads arrays that are never changed after Build. TryPick is not reentrant (it reuses a
// scratch list), which is fine because it is only called from the main thread.
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using UnityEngine;

namespace DigitalOR.Splat
{
    /// <summary>Gaussians in the reconstruction's local frame, for ray picking.</summary>
    public sealed class SplatPickCloud
    {
        private static readonly string[] s_Props =
            { "x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3" };

        private readonly float[] m_Pos;      // x, y, z per Gaussian
        private readonly float[] m_Rot;      // normalized quaternion w, x, y, z per Gaussian (null = centres only)
        private readonly float[] m_InvScale; // 1 / sigma per local axis
        private readonly float[] m_Opacity;  // 0..1
        private readonly float[] m_Reach;    // 3 * sigma_max: pre-filter radius
        private readonly List<(float t, float alpha, int index)> m_Hits = new();

        /// <summary>Number of Gaussians kept.</summary>
        public int Count { get; }

        /// <summary>True when the file had scale/rotation data (ray marching); false = centres only.</summary>
        public bool HasShapes => m_Rot != null;

        private SplatPickCloud(int count, float[] pos, float[] rot, float[] invScale, float[] opacity, float[] reach)
        {
            Count = count;
            m_Pos = pos; m_Rot = rot; m_InvScale = invScale; m_Opacity = opacity; m_Reach = reach;
        }

        /// <summary>Reads the Gaussians of a binary .ply and keeps those at least minOpacity opaque.</summary>
        /// <param name="path">Absolute path of the .ply file.</param>
        /// <param name="minOpacity">Ignore Gaussians below this opacity (after sigmoid), 0..1.</param>
        /// <param name="maxPoints">Read at most this many Gaussians (evenly spaced) before filtering.</param>
        /// <param name="summary">What was kept, or the error.</param>
        /// <returns>The cloud, or null on failure. Never throws.</returns>
        public static SplatPickCloud Build(string path, float minOpacity, int maxPoints, out string summary)
        {
            try
            {
                if (PlyPositionStats.ReadProperties(path, s_Props, maxPoints, out var c, out long total, out var err))
                    return BuildShapes(c, total, minOpacity, out summary);

                // Plain point cloud (no 3DGS shape data): keep centres only.
                if (!PlyPositionStats.ReadPositions(path, maxPoints, true, out var xs, out var ys, out var zs, out var op, out total, out summary))
                    return null;
                var pos = new float[xs.Count * 3];
                var opa = new float[xs.Count];
                int n = 0;
                for (int i = 0; i < xs.Count; i++)
                {
                    float o = op != null ? op[i] : 1f;
                    if (o < minOpacity) continue;
                    pos[n * 3] = xs[i]; pos[n * 3 + 1] = ys[i]; pos[n * 3 + 2] = zs[i];
                    opa[n] = o;
                    n++;
                }
                if (n == 0) { summary = $"no point has opacity >= {minOpacity:0.###}"; return null; }
                summary = $"{n:N0} of {total:N0} points, centres only ({err}); picking uses point clusters";
                return new SplatPickCloud(n, pos, null, null, opa, null);
            }
            catch (Exception e)
            {
                summary = "reading Gaussians for picking failed: " + e.Message;
                return null;
            }
        }

        private static SplatPickCloud BuildShapes(float[][] c, long total, float minOpacity, out string summary)
        {
            int len = c[0].Length;
            var pos = new float[len * 3];
            var rot = new float[len * 4];
            var inv = new float[len * 3];
            var opa = new float[len];
            var reach = new float[len];
            int n = 0;
            for (int i = 0; i < len; i++)
            {
                float o = 1f / (1f + MathF.Exp(-c[3][i])); // stored as a logit
                if (o < minOpacity) continue;
                float qw = c[7][i], qx = c[8][i], qy = c[9][i], qz = c[10][i];
                float qn = MathF.Sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
                if (qn < 1e-8f) continue;
                // Scales are stored as logs. Clamp tiny sigmas so 1/sigma stays finite.
                float s0 = MathF.Max(MathF.Exp(c[4][i]), 1e-7f), s1 = MathF.Max(MathF.Exp(c[5][i]), 1e-7f), s2 = MathF.Max(MathF.Exp(c[6][i]), 1e-7f);

                pos[n * 3] = c[0][i]; pos[n * 3 + 1] = c[1][i]; pos[n * 3 + 2] = c[2][i];
                rot[n * 4] = qw / qn; rot[n * 4 + 1] = qx / qn; rot[n * 4 + 2] = qy / qn; rot[n * 4 + 3] = qz / qn;
                inv[n * 3] = 1f / s0; inv[n * 3 + 1] = 1f / s1; inv[n * 3 + 2] = 1f / s2;
                opa[n] = o;
                reach[n] = 3f * MathF.Max(s0, MathF.Max(s1, s2));
                n++;
            }
            if (n == 0) { summary = $"no Gaussian has opacity >= {minOpacity:0.###}; lower SplatConfig.pickMinOpacity"; return null; }
            Array.Resize(ref pos, n * 3); Array.Resize(ref rot, n * 4); Array.Resize(ref inv, n * 3);
            Array.Resize(ref opa, n); Array.Resize(ref reach, n);
            summary = $"{n:N0} of {total:N0} Gaussians with opacity >= {minOpacity:0.###} (ray marching through their shapes)";
            return new SplatPickCloud(n, pos, rot, inv, opa, reach);
        }

        /// <summary>
        /// Picks the visible surface along a ray; retries around it if the exact pixel finds nothing.
        /// All values are in the local (file) frame.
        /// </summary>
        /// <param name="origin">Ray origin.</param>
        /// <param name="direction">Ray direction (normalized here).</param>
        /// <param name="pixelTan">Size of one pixel as a tangent (radians per pixel, small-angle).</param>
        /// <param name="stopOpacity">Accumulated opacity that counts as "surface reached" (e.g. 0.5).</param>
        /// <param name="retryRadiusPixels">Retry rays at these pixel radii if the exact pixel fails (e.g. 3, 6).</param>
        /// <param name="clusterSize">Centres-only fallback: points needed at one depth.</param>
        /// <param name="depthWindowFactor">Centres-only fallback: depth window in cone radii.</param>
        /// <param name="point">The picked point.</param>
        /// <param name="info">Diagnostics, or why nothing was picked.</param>
        /// <returns>True when a point was picked.</returns>
        public bool TryPick(Vector3 origin, Vector3 direction, float pixelTan, float stopOpacity, float[] retryRadiusPixels,
                            int clusterSize, float depthWindowFactor, out Vector3 point, out string info)
        {
            var d = direction.normalized;
            if (!HasShapes)
            {
                bool ok = TryPickCentres(origin, d, pixelTan * 6f, clusterSize, depthWindowFactor, out point, out int cand);
                info = ok ? $"centre cluster ({cand} points in the cone)"
                          : cand == 0 ? "no splat points under the cursor" : $"only scattered splat points under the cursor ({cand})";
                return ok;
            }

            if (MarchRay(origin, d, stopOpacity, out float t, out float reached))
            {
                point = origin + d * t;
                info = "exact pixel";
                return true;
            }

            // Retry around the pixel: 8 rays per ring, nearest hit wins (the closest visible
            // surface near the cursor, e.g. the door frame rather than the wall behind it).
            var right = Vector3.Cross(d, Mathf.Abs(d.y) < 0.99f ? Vector3.up : Vector3.right).normalized;
            var up = Vector3.Cross(right, d);
            if (retryRadiusPixels != null)
            {
                foreach (float rp in retryRadiusPixels)
                {
                    float best = float.PositiveInfinity;
                    Vector3 bestDir = d;
                    for (int k = 0; k < 8; k++)
                    {
                        float ang = k * Mathf.PI / 4f;
                        var dk = (d + (right * Mathf.Cos(ang) + up * Mathf.Sin(ang)) * (rp * pixelTan)).normalized;
                        if (MarchRay(origin, dk, stopOpacity, out float tk, out _) && tk < best) { best = tk; bestDir = dk; }
                    }
                    if (best < float.PositiveInfinity)
                    {
                        point = origin + bestDir * best;
                        info = $"nearest hit within {rp:0} px";
                        return true;
                    }
                }
            }
            point = default;
            info = reached > 0.05f
                ? $"the splat is too transparent under the cursor (reaches {reached * 100f:0} % opacity, needs {stopOpacity * 100f:0} %)"
                : "no splat under the cursor";
            return false;
        }

        // Front-to-back compositing along one ray; true when the accumulated opacity reaches stopOpacity.
        private bool MarchRay(Vector3 o, Vector3 d, float stopOpacity, out float tHit, out float reached)
        {
            tHit = 0f;
            reached = 0f;
            m_Hits.Clear();
            for (int i = 0; i < Count; i++)
            {
                int i3 = i * 3;
                float px = m_Pos[i3] - o.x, py = m_Pos[i3 + 1] - o.y, pz = m_Pos[i3 + 2] - o.z;
                float t = px * d.x + py * d.y + pz * d.z;
                float r = m_Reach[i];
                if (t < -r) continue; // entirely behind the camera
                float perp2 = px * px + py * py + pz * pz - t * t;
                if (perp2 > r * r) continue; // ray passes outside 3 sigma_max

                // Into the Gaussian's frame: rotate by the conjugate quaternion (R^T), then scale by 1/sigma.
                int i4 = i * 4;
                float qw = m_Rot[i4], qx = -m_Rot[i4 + 1], qy = -m_Rot[i4 + 2], qz = -m_Rot[i4 + 3];
                Rotate(qw, qx, qy, qz, -px, -py, -pz, out float lox, out float loy, out float loz); // o - mu
                Rotate(qw, qx, qy, qz, d.x, d.y, d.z, out float ldx, out float ldy, out float ldz);
                float ix = m_InvScale[i3], iy = m_InvScale[i3 + 1], iz = m_InvScale[i3 + 2];
                lox *= ix; loy *= iy; loz *= iz;
                ldx *= ix; ldy *= iy; ldz *= iz;
                float dd = ldx * ldx + ldy * ldy + ldz * ldz;
                if (dd < 1e-20f) continue;
                float od = lox * ldx + loy * ldy + loz * ldz;
                float tStar = -od / dd;
                if (tStar <= 0f) continue; // density peak behind the camera
                float m2 = lox * lox + loy * loy + loz * loz - od * od / dd;
                float alpha = m_Opacity[i] * MathF.Exp(-0.5f * m2);
                if (alpha < 1f / 255f) continue; // the renderer skips such contributions too
                m_Hits.Add((tStar, MathF.Min(alpha, 0.99f), i));
            }
            if (m_Hits.Count == 0) return false;

            m_Hits.Sort((a, b) => a.t.CompareTo(b.t));
            float transmittance = 1f;
            foreach (var h in m_Hits)
            {
                transmittance *= 1f - h.alpha;
                if (1f - transmittance >= stopOpacity)
                {
                    tHit = h.t;
                    reached = 1f - transmittance;
                    return true;
                }
            }
            reached = 1f - transmittance;
            return false;
        }

        // v' = v + 2w (q x v) + 2 q x (q x v) for a unit quaternion (w, q).
        private static void Rotate(float w, float x, float y, float z, float vx, float vy, float vz, out float rx, out float ry, out float rz)
        {
            float cx = y * vz - z * vy, cy = z * vx - x * vz, cz = x * vy - y * vx;          // q x v
            float ccx = y * cz - z * cy, ccy = z * cx - x * cz, ccz = x * cy - y * cx;       // q x (q x v)
            rx = vx + 2f * (w * cx + ccx);
            ry = vy + 2f * (w * cy + ccy);
            rz = vz + 2f * (w * cz + ccz);
        }

        // Fallback for plain point clouds: nearest cluster of centres inside a cone around the ray.
        private bool TryPickCentres(Vector3 origin, Vector3 d, float tanCone, int clusterSize, float depthWindowFactor,
                                    out Vector3 point, out int candidates)
        {
            point = default;
            float tan2 = tanCone * tanCone;
            m_Hits.Clear();
            for (int i = 0; i < Count; i++)
            {
                float px = m_Pos[i * 3] - origin.x, py = m_Pos[i * 3 + 1] - origin.y, pz = m_Pos[i * 3 + 2] - origin.z;
                float t = px * d.x + py * d.y + pz * d.z;
                if (t <= 0f) continue;
                float perp2 = px * px + py * py + pz * pz - t * t;
                if (perp2 <= t * t * tan2) m_Hits.Add((t, 1f, i));
            }
            candidates = m_Hits.Count;
            int k = Mathf.Max(1, clusterSize);
            if (m_Hits.Count < k) return false;
            m_Hits.Sort((a, b) => a.t.CompareTo(b.t));
            for (int s = 0; s + k - 1 < m_Hits.Count; s++)
            {
                float t0 = m_Hits[s].t;
                if (m_Hits[s + k - 1].t - t0 > Mathf.Max(1e-6f, t0 * tanCone * depthWindowFactor)) continue;
                var sum = Vector3.zero;
                for (int j = s; j < s + k; j++)
                {
                    int i = m_Hits[j].index;
                    sum += new Vector3(m_Pos[i * 3], m_Pos[i * 3 + 1], m_Pos[i * 3 + 2]);
                }
                point = sum / k;
                return true;
            }
            return false;
        }
    }
}
