// -----------------------------------------------------------------------------------------------
// SplatOrientation.cs  (module: Splat)
//
// What:  Estimates from a 3DGS .ply which direction is "up" in the room (and the directions of the
//        walls), so the reconstruction can be turned upright and levelled automatically.
// Why:   Every reconstruction comes out in its own arbitrary frame. Seen on real data: one file
//        needed no flip, the next one had to be flipped, and both were tilted by 9-15 degrees. A
//        fixed setting (flipYDown) cannot fit every file; the room itself tells which way is up.
// How it connects: SplatSceneHost runs TryEstimate on a worker thread after a .ply has loaded
//        (SplatConfig.orientationMode = Auto) and turns the result into the rotation of the
//        "Reconstruction" transform: by default only the up/down flip along the hint axis; the
//        full levelling and wall alignment only with SplatConfig.autoLevelAndAlignWalls. Manual
//        settings stay available as the fallback.
// Extend: a camera-pose file (COLMAP images.txt) would give "up" more reliably than room
//        geometry: the mean camera up vector. Add it as a first choice when such a file exists.
//
// Method (all in the file's own coordinates):
//   1. Surface normals without neighbour search: a Gaussian lying on a surface is flat, and its
//      thinnest axis is the surface normal. For flat, opaque Gaussians inside the robust box:
//      normal = rotation (rot_0..3, w x y z) applied to the axis of the smallest scale.
//   2. Rooms are mostly made of three perpendicular plane directions (floor/ceiling and two
//      wall directions). The eigenvectors of the area-weighted scatter matrix sum(w * n n^T) are
//      those three directions.
//   3. Which of the three is vertical: the one closest to the hint axis (file Y by default). The
//      trainers seen so far write files roughly Y-up or Y-down, so this only has to choose among
//      directions 90 degrees apart, while the eigenvector itself gives the exact (levelled) axis.
//   4. Which way along it is up: furniture, the bed and the floor itself put most splats near
//      the floor, so the median of the positions along the axis lies on the floor side of the
//      middle of the room. Up points away from it. If the asymmetry is too small to trust, the
//      hint's positive direction is used and the summary says so.
//   5. Forward: the wall direction closest to the file's +Z, so the yaw changes as little as
//      possible (and the walls end up aligned with the world axes).
// Verified on two real files (or_scene.ply, camera_v3.ply): both gave "up" near +Y with a clear
// asymmetry (-0.15 and -0.25), consistent with how they look upright. Heuristic: a scene that is
// not a room, or a ceiling scanned more densely than the floor, can fool step 4; then use Manual.
// Thread safety: pure math on arrays, no Unity objects and no native Unity calls.
// -----------------------------------------------------------------------------------------------
using System;
using UnityEngine;

namespace DigitalOR.Splat
{
    /// <summary>Which file axis is roughly vertical (only used to pick among the room's main directions).</summary>
    public enum UpAxisHint
    {
        /// <summary>File Y (most 3DGS trainers / COLMAP-based exports).</summary>
        Y,
        /// <summary>File Z (Z-up exports, e.g. some photogrammetry tools).</summary>
        Z,
        /// <summary>File X.</summary>
        X,
    }

    /// <summary>Result of <see cref="SplatOrientation.TryEstimate"/>, in file coordinates.</summary>
    public struct OrientationEstimate
    {
        /// <summary>Unit vector pointing up in the room.</summary>
        public Vector3 up;
        /// <summary>Unit vector along a wall direction, perpendicular to up (becomes world +Z).</summary>
        public Vector3 forward;
        /// <summary>Angle between up and the hint axis, degrees (the tilt that gets levelled).</summary>
        public float tiltDegrees;
        /// <summary>Signed asymmetry used for the up/down decision; |value| below the threshold = unsure.</summary>
        public float asymmetry;
        /// <summary>True when the up/down decision fell back to the hint direction.</summary>
        public bool signFromHint;
    }

    /// <summary>Estimates the room's up and forward directions from the Gaussians of a .ply.</summary>
    public static class SplatOrientation
    {
        private static readonly string[] s_Props =
            { "x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3" };

        // Below this |asymmetry| the up/down decision is not trusted (fraction of the room height).
        private const float MinAsymmetry = 0.03f;

        /// <summary>Estimates up and forward directions.</summary>
        /// <param name="path">Absolute path of a 3DGS binary .ply (needs opacity, scale_*, rot_*).</param>
        /// <param name="hint">Roughly vertical file axis.</param>
        /// <param name="maxSamples">Read at most this many Gaussians (evenly spaced).</param>
        /// <param name="result">The estimate (file coordinates).</param>
        /// <param name="summary">Human-readable result, or the reason for failure.</param>
        /// <returns>False when the file lacks the needed properties or has too few flat Gaussians. Never throws.</returns>
        public static bool TryEstimate(string path, UpAxisHint hint, int maxSamples, out OrientationEstimate result, out string summary)
        {
            result = default;
            try
            {
                if (!PlyPositionStats.ReadProperties(path, s_Props, maxSamples, out var c, out _, out var err))
                {
                    summary = err;
                    return false;
                }
                int n = c[0].Length;
                if (n < 100) { summary = $"too few Gaussians ({n})"; return false; }

                // Robust box (2-98 percentile per axis) to ignore floaters, as for the scene bounds.
                var lo = new float[3];
                var hi = new float[3];
                for (int a = 0; a < 3; a++)
                {
                    var sorted = (float[])c[a].Clone();
                    Array.Sort(sorted);
                    lo[a] = sorted[(int)(0.02 * (n - 1))];
                    hi[a] = sorted[(int)(0.98 * (n - 1))];
                }

                // Step 1+2: area-weighted scatter matrix of the normals of flat, opaque Gaussians.
                double m00 = 0, m01 = 0, m02 = 0, m11 = 0, m12 = 0, m22 = 0;
                var inside = new bool[n];
                int used = 0;
                for (int i = 0; i < n; i++)
                {
                    float x = c[0][i], y = c[1][i], z = c[2][i];
                    if (x < lo[0] || x > hi[0] || y < lo[1] || y > hi[1] || z < lo[2] || z > hi[2]) continue;
                    float op = 1f / (1f + MathF.Exp(-c[3][i]));
                    if (op < 0.1f) continue;
                    inside[i] = true;

                    // Scales are stored as logs; sort the three to find the thinnest axis.
                    float s0 = MathF.Exp(c[4][i]), s1 = MathF.Exp(c[5][i]), s2 = MathF.Exp(c[6][i]);
                    int k = s0 <= s1 ? (s0 <= s2 ? 0 : 2) : (s1 <= s2 ? 1 : 2);
                    float smin = k == 0 ? s0 : k == 1 ? s1 : s2;
                    float smax = MathF.Max(s0, MathF.Max(s1, s2));
                    float smid = s0 + s1 + s2 - smin - smax;
                    if (smid <= 0f || smin / smid > 0.3f) continue; // not flat enough to have a clear normal

                    // Column k of the rotation matrix of the (normalized) quaternion w, x, y, z.
                    float qw = c[7][i], qx = c[8][i], qy = c[9][i], qz = c[10][i];
                    float qn = MathF.Sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
                    if (qn < 1e-8f) continue;
                    qw /= qn; qx /= qn; qy /= qn; qz /= qn;
                    float nx, ny, nz;
                    switch (k)
                    {
                        case 0: nx = 1 - 2 * (qy * qy + qz * qz); ny = 2 * (qx * qy + qz * qw); nz = 2 * (qx * qz - qy * qw); break;
                        case 1: nx = 2 * (qx * qy - qz * qw); ny = 1 - 2 * (qx * qx + qz * qz); nz = 2 * (qy * qz + qx * qw); break;
                        default: nx = 2 * (qx * qz + qy * qw); ny = 2 * (qy * qz - qx * qw); nz = 1 - 2 * (qx * qx + qy * qy); break;
                    }
                    double w = op * smid * smax; // opacity x area of the flat ellipse
                    m00 += w * nx * nx; m01 += w * nx * ny; m02 += w * nx * nz;
                    m11 += w * ny * ny; m12 += w * ny * nz; m22 += w * nz * nz;
                    used++;
                }
                if (used < 200) { summary = $"too few flat Gaussians to find the room's planes ({used})"; return false; }

                var mat = new double[3, 3] { { m00, m01, m02 }, { m01, m11, m12 }, { m02, m12, m22 } };
                JacobiEigen(mat, out var evals, out var evecs);

                // Step 3: vertical = eigenvector closest to the hint axis.
                int h = hint == UpAxisHint.Y ? 1 : hint == UpAxisHint.Z ? 2 : 0;
                int vi = 0;
                for (int e = 1; e < 3; e++) if (Math.Abs(evecs[h, e]) > Math.Abs(evecs[h, vi])) vi = e;
                var up = Column(evecs, vi);
                if (up[h] < 0) up = -up; // point it towards +hint for now
                float tilt = Mathf.Acos(Mathf.Clamp01(Mathf.Abs(up[h]))) * Mathf.Rad2Deg;

                // Step 4: median of the positions along "up" versus the middle of their range.
                var t = new float[n];
                int m = 0;
                for (int i = 0; i < n; i++)
                    if (inside[i]) t[m++] = c[0][i] * up.x + c[1][i] * up.y + c[2][i] * up.z;
                Array.Sort(t, 0, m);
                float p2 = t[(int)(0.02 * (m - 1))], p98 = t[(int)(0.98 * (m - 1))], med = t[(m - 1) / 2];
                float asym = (p98 - p2) > 1e-9f ? (med - 0.5f * (p2 + p98)) / (p98 - p2) : 0f;
                bool fromHint = Mathf.Abs(asym) < MinAsymmetry;
                if (!fromHint && asym > 0f) up = -up; // mass above the middle: the floor is on the + side

                // Step 5: forward = the other eigenvector closest to file +Z (or +Y when the hint is Z).
                int f = h == 2 ? 1 : 2;
                int fi = -1;
                for (int e = 0; e < 3; e++)
                    if (e != vi && (fi < 0 || Math.Abs(evecs[f, e]) > Math.Abs(evecs[f, fi]))) fi = e;
                var fwd = Column(evecs, fi);
                fwd = (fwd - Vector3.Dot(fwd, up) * up).normalized; // exactly perpendicular to up
                if (fwd[f] < 0) fwd = -fwd;

                result = new OrientationEstimate { up = up, forward = fwd, tiltDegrees = tilt, asymmetry = asym, signFromHint = fromHint };
                summary = $"up = ({up.x:0.###}, {up.y:0.###}, {up.z:0.###}) in file coordinates, {tilt:0.#} deg from the {hint} axis, " +
                          (fromHint ? $"up/down UNSURE (asymmetry {asym:0.###}), assumed +{hint}" : $"up/down from the splat distribution (asymmetry {asym:0.###})") +
                          $"; {used:N0} flat Gaussians, plane weights {evals[0]:0.#}/{evals[1]:0.#}/{evals[2]:0.#}";
                return true;
            }
            catch (Exception e)
            {
                summary = "orientation estimate failed: " + e.Message;
                return false;
            }
        }

        internal static Vector3 Column(double[,] v, int col) =>
            new Vector3((float)v[0, col], (float)v[1, col], (float)v[2, col]).normalized;

        // Cyclic Jacobi eigenvalue method for a symmetric 3x3 matrix: repeatedly zero the largest
        // off-diagonal element with a plane rotation; the accumulated rotations are the
        // eigenvectors (columns of v), the final diagonal the eigenvalues. Converges in a few sweeps.
        internal static void JacobiEigen(double[,] a, out double[] evals, out double[,] v)
        {
            v = new double[3, 3] { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } };
            for (int sweep = 0; sweep < 50; sweep++)
            {
                int p = 0, q = 1;
                if (Math.Abs(a[0, 2]) > Math.Abs(a[p, q])) { p = 0; q = 2; }
                if (Math.Abs(a[1, 2]) > Math.Abs(a[p, q])) { p = 1; q = 2; }
                if (Math.Abs(a[p, q]) < 1e-12 * (Math.Abs(a[0, 0]) + Math.Abs(a[1, 1]) + Math.Abs(a[2, 2]) + 1e-30)) break;

                double theta = 0.5 * Math.Atan2(2 * a[p, q], a[q, q] - a[p, p]);
                double cs = Math.Cos(theta), sn = Math.Sin(theta);
                for (int k = 0; k < 3; k++) // A = A * J
                {
                    double akp = a[k, p], akq = a[k, q];
                    a[k, p] = cs * akp - sn * akq;
                    a[k, q] = sn * akp + cs * akq;
                }
                for (int k = 0; k < 3; k++) // A = J^T * A
                {
                    double apk = a[p, k], aqk = a[q, k];
                    a[p, k] = cs * apk - sn * aqk;
                    a[q, k] = sn * apk + cs * aqk;
                }
                for (int k = 0; k < 3; k++) // V = V * J
                {
                    double vkp = v[k, p], vkq = v[k, q];
                    v[k, p] = cs * vkp - sn * vkq;
                    v[k, q] = sn * vkp + cs * vkq;
                }
            }
            evals = new[] { a[0, 0], a[1, 1], a[2, 2] };
        }
    }
}
