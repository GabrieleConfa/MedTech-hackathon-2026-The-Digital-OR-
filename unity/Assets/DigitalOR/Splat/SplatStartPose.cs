// -----------------------------------------------------------------------------------------------
// SplatStartPose.cs  (module: Splat)
//
// What:  Estimates where the camera should start so it is INSIDE the room: a point in empty space
//        near the middle, plus a point to look at (where most of the visible Gaussians are).
// Why:   Framing the whole robust box puts the camera outside the walls, and the user had to fly
//        in by hand every time.
// How:   1. First guess: the origin of the reconstruction (file coordinates 0, 0, 0). COLMAP and
//           gsplat recentre the scene on the mean camera position when they normalize it, and the
//           video is filmed from inside the room, so the origin is normally inside, in free space,
//           at about hand height. Measured on the first two real files: origin near the box
//           middle, nearest visible Gaussian 2.2 and 1.6 units away (room diagonal 19 and 17).
//           This is a property of the pipeline, not a guarantee, so the guess is checked: the
//           origin must be inside the robust box and at least minClearanceFraction x box
//           diagonal away from the nearest visible Gaussian.
//        2. Fallback: an occupancy grid over the robust box, a breadth-first distance transform
//           (distance of every empty cell to the nearest occupied one), and the empty cell in the
//           inner part of the box with the best score = clearance - 0.5 x distance from the box
//           centre (free AND central).
//        3. Look target: per-axis median of the visible Gaussians (the furniture side of the room).
// How it connects: SplatSceneHost runs TryEstimate on its analysis worker thread after a local
//        .ply loads and exposes the result through ISplatScene.TryGetStartPose (world space);
//        CameraNavigator uses it as the initial camera pose.
// Extend: training camera poses (cameras.json / COLMAP images.txt), when they ship with the .ply,
//        would be an even better first guess; add them as step 0.
// Thread safety: pure function of the file contents; no Unity API except Vector3/Mathf.
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using UnityEngine;

namespace DigitalOR.Splat
{
    /// <summary>A start pose in the file's own coordinate frame.</summary>
    public struct StartPoseEstimate
    {
        /// <summary>Camera position (file coordinates).</summary>
        public Vector3 position;
        /// <summary>Point to look at (file coordinates).</summary>
        public Vector3 lookTarget;
        /// <summary>True when the origin passed the check; false when the grid fallback was used.</summary>
        public bool fromOrigin;
        /// <summary>Distance from <see cref="position"/> to the nearest visible Gaussian (file units).</summary>
        public float clearance;
    }

    /// <summary>Finds a camera start pose inside the reconstructed room (see file header).</summary>
    public static class SplatStartPose
    {
        // Score weight of the distance from the box centre in the fallback (scene units per scene unit).
        private const float CentrePenalty = 0.5f;
        // Fallback candidates must lie in the inner part of the box: 20 %..80 % of each axis.
        private const float InnerLo = 0.2f, InnerHi = 0.8f;
        // Cells along the longest box axis in the fallback grid.
        private const int GridCellsLongest = 48;

        /// <summary>
        /// Estimates the start pose from a binary 3DGS .ply.
        /// </summary>
        /// <param name="path">Absolute path of the .ply.</param>
        /// <param name="minOpacity">Gaussians below this opacity (0..1) count as empty space.</param>
        /// <param name="maxSamples">Read at most this many Gaussians (evenly spaced).</param>
        /// <param name="lowerPercentile">Lower percentile of the robust box (e.g. 2).</param>
        /// <param name="upperPercentile">Upper percentile of the robust box (e.g. 98).</param>
        /// <param name="minClearanceFraction">Required free radius around the origin, as a fraction of the box diagonal.</param>
        /// <param name="result">The pose in file coordinates.</param>
        /// <param name="summary">What was chosen and why, or the error.</param>
        /// <returns>False on any problem (unreadable file, too few visible Gaussians); never throws.</returns>
        public static bool TryEstimate(string path, float minOpacity, int maxSamples, float lowerPercentile, float upperPercentile,
                                       float minClearanceFraction, out StartPoseEstimate result, out string summary)
        {
            result = default;
            try
            {
                if (!PlyPositionStats.ReadPositions(path, maxSamples, true, out var xs, out var ys, out var zs, out var ops, out _, out var error))
                {
                    summary = error;
                    return false;
                }
                // Keep only visible Gaussians: nearly transparent ones are the haze that fills the
                // room (about 80 % of them in camera_v3) and must not count as obstacles.
                var pts = new List<Vector3>(xs.Count);
                for (int i = 0; i < xs.Count; i++)
                    if (ops == null || ops[i] >= minOpacity) pts.Add(new Vector3(xs[i], ys[i], zs[i]));
                if (pts.Count < 100) { summary = $"too few visible Gaussians ({pts.Count})"; return false; }

                var min = new Vector3(Percentile(pts, 0, lowerPercentile), Percentile(pts, 1, lowerPercentile), Percentile(pts, 2, lowerPercentile));
                var max = new Vector3(Percentile(pts, 0, upperPercentile), Percentile(pts, 1, upperPercentile), Percentile(pts, 2, upperPercentile));
                var median = new Vector3(Percentile(pts, 0, 50f), Percentile(pts, 1, 50f), Percentile(pts, 2, 50f));
                float diagonal = (max - min).magnitude;
                if (!(diagonal > 0f)) { summary = "degenerate box"; return false; }
                float needed = Mathf.Max(0f, minClearanceFraction) * diagonal;

                // Step 1: the origin.
                var origin = Vector3.zero;
                bool inside = origin.x >= min.x && origin.y >= min.y && origin.z >= min.z &&
                              origin.x <= max.x && origin.y <= max.y && origin.z <= max.z;
                float originClear = NearestDistance(pts, origin);
                result.lookTarget = median;
                if (inside && originClear >= needed)
                {
                    result.position = origin;
                    result.fromOrigin = true;
                    result.clearance = originClear;
                    summary = $"origin of the reconstruction, nearest visible Gaussian {originClear:0.##} units " +
                              $"({100f * originClear / diagonal:0.#} % of the box diagonal, needed {100f * minClearanceFraction:0.#} %)";
                    return true;
                }

                // Step 2: the freest central cell of an occupancy grid.
                string why = inside ? $"origin too close to the scene ({originClear:0.##} < {needed:0.##} units)" : "origin outside the robust box";
                if (!TryGridSearch(pts, min, max, out var best))
                {
                    // Nothing empty in the inner box (should not happen in a room): use the box centre.
                    best = (min + max) * 0.5f;
                    why += "; no free cell found, using the box centre";
                }
                result.position = best;
                result.fromOrigin = false;
                result.clearance = NearestDistance(pts, best);
                summary = $"{why}; free-space search chose {best} (nearest visible Gaussian {result.clearance:0.##} units)";
                return true;
            }
            catch (Exception e)
            {
                summary = "start pose estimate failed: " + e.Message;
                return false;
            }
        }

        // Brute force over all points: about 150,000 points, run once or a few times per load.
        private static float NearestDistance(List<Vector3> pts, Vector3 p)
        {
            float best = float.MaxValue;
            for (int i = 0; i < pts.Count; i++)
            {
                float d = (pts[i] - p).sqrMagnitude;
                if (d < best) best = d;
            }
            return Mathf.Sqrt(best);
        }

        private static bool TryGridSearch(List<Vector3> pts, Vector3 min, Vector3 max, out Vector3 best)
        {
            best = default;
            var size = max - min;
            float cell = Mathf.Max(size.x, Mathf.Max(size.y, size.z)) / GridCellsLongest;
            int nx = Mathf.Max(1, Mathf.CeilToInt(size.x / cell));
            int ny = Mathf.Max(1, Mathf.CeilToInt(size.y / cell));
            int nz = Mathf.Max(1, Mathf.CeilToInt(size.z / cell));
            int Index(int x, int y, int z) => (z * ny + y) * nx + x;

            // Distance in cells to the nearest occupied cell; -1 = not reached yet.
            var dist = new int[nx * ny * nz];
            Array.Fill(dist, -1);
            var queue = new Queue<int>();
            foreach (var p in pts)
            {
                var c = (p - min) / cell;
                int x = (int)c.x, y = (int)c.y, z = (int)c.z;
                if (x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz) continue; // outside the robust box
                int i = Index(x, y, z);
                if (dist[i] == 0) continue;
                dist[i] = 0;
                queue.Enqueue(i);
            }
            if (queue.Count == 0) return false;

            // Multi-source breadth-first search over the 6 face neighbours: city-block distance in
            // cells, a cheap and good-enough stand-in for the Euclidean distance at this resolution.
            while (queue.Count > 0)
            {
                int i = queue.Dequeue();
                int x = i % nx, y = i / nx % ny, z = i / (nx * ny);
                int d = dist[i] + 1;
                void Visit(int xx, int yy, int zz)
                {
                    if (xx < 0 || yy < 0 || zz < 0 || xx >= nx || yy >= ny || zz >= nz) return;
                    int j = Index(xx, yy, zz);
                    if (dist[j] >= 0) return;
                    dist[j] = d;
                    queue.Enqueue(j);
                }
                Visit(x - 1, y, z); Visit(x + 1, y, z);
                Visit(x, y - 1, z); Visit(x, y + 1, z);
                Visit(x, y, z - 1); Visit(x, y, z + 1);
            }

            var centre = (min + max) * 0.5f;
            float bestScore = float.MinValue;
            bool found = false;
            for (int z = 0; z < nz; z++)
            for (int y = 0; y < ny; y++)
            for (int x = 0; x < nx; x++)
            {
                int d = dist[Index(x, y, z)];
                if (d <= 0) continue; // occupied
                var p = min + new Vector3(x + 0.5f, y + 0.5f, z + 0.5f) * cell;
                var u = new Vector3((p.x - min.x) / size.x, (p.y - min.y) / size.y, (p.z - min.z) / size.z);
                if (u.x < InnerLo || u.x > InnerHi || u.y < InnerLo || u.y > InnerHi || u.z < InnerLo || u.z > InnerHi) continue;
                float score = d * cell - CentrePenalty * (p - centre).magnitude;
                if (score > bestScore) { bestScore = score; best = p; found = true; }
            }
            return found;
        }

        // Percentile of one coordinate (0 = x, 1 = y, 2 = z); copies the values, so pts keeps its order.
        private static float Percentile(List<Vector3> pts, int axis, float p)
        {
            var v = new float[pts.Count];
            for (int i = 0; i < v.Length; i++) v[i] = pts[i][axis];
            Array.Sort(v);
            int index = (int)Math.Round(Mathf.Clamp(p, 0f, 100f) / 100.0 * (v.Length - 1));
            return v[Mathf.Clamp(index, 0, v.Length - 1)];
        }
    }
}
