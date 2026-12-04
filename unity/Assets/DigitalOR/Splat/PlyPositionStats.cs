// -----------------------------------------------------------------------------------------------
// PlyPositionStats.cs  (module: Splat)
//
// What:  Reads only the x, y, z positions from a binary .ply file and returns a "robust" box: per
//        axis, the range between a lower and an upper percentile of the positions.
// Why:   3DGS reconstructions contain floaters, stray Gaussians far outside the room. A handful of
//        them is enough to make the min/max bounding box thousands of times larger than the room
//        (seen on real data: room ~20 units, raw box ~100,000 units). Camera framing, overview and
//        fly speed need the extent of the room, not of the floaters. The splat package only exposes
//        the raw min/max box, so this class reads the positions itself (the package's source is
//        not modified).
// How it connects: SplatSceneHost runs it on a worker thread after a .ply finished loading and
//        uses the result as ISplatScene.WorldBounds. The positions are in the same local space as
//        the package's own bounds: the package uses the PLY x, y, z values unchanged
//        (GaussianSplatReader: position = (x, y, z)).
//        SplatPickCloud uses ReadPositions with opacity to pick points on the splat;
//        SplatOrientation uses ReadProperties (positions, opacity, scales, rotations).
// Extend: other statistics (e.g. a density grid for voxel proxies) can reuse ReadPositions.
//
// Format notes (PLY): an ASCII header ending with "end_header\n", then the data. Each "element"
// line declares a name and a row count; the following "property <type> <name>" lines declare the
// row layout. Rows of an element are stored back to back, elements in header order. Only binary
// formats are supported (3DGS trainers write binary_little_endian); "property list" makes rows
// variable-sized, which is supported only for elements AFTER the vertex element.
// Thread safety: pure function of the file contents, safe to call from any thread. No Unity API
// is used except the Vector3/Bounds structs.
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using UnityEngine;

namespace DigitalOR.Splat
{
    /// <summary>Position statistics read directly from a binary .ply file.</summary>
    public static class PlyPositionStats
    {
        private sealed class Element
        {
            public string name;
            public long count;
            public int rowSize;          // bytes per row; -1 when the element has list properties
            public int xOffset = -1, yOffset = -1, zOffset = -1;
            public bool xyzDouble;
            public int opacityOffset = -1;  // float property "opacity" (3DGS: stored as a logit)
            public bool opacityDouble;
            // Every float/double property by name: (byte offset in the row, is double).
            public readonly Dictionary<string, (int offset, bool isDouble)> floatProps = new();
        }

        /// <summary>
        /// Computes the per-axis percentile box of the vertex positions.
        /// </summary>
        /// <param name="path">Absolute path of a binary .ply file.</param>
        /// <param name="lowerPercentile">Lower percentile, 0..50 (e.g. 2).</param>
        /// <param name="upperPercentile">Upper percentile, 50..100 (e.g. 98).</param>
        /// <param name="maxSamples">Read at most this many points (evenly spaced) to bound time and memory.</param>
        /// <param name="box">The box in the file's coordinate frame.</param>
        /// <param name="summary">Short human-readable summary (points used, box size), or the error.</param>
        /// <returns>False on any problem (unsupported format, IO error); never throws.</returns>
        public static bool TryComputePercentileBox(string path, float lowerPercentile, float upperPercentile, int maxSamples,
                                                   out Bounds box, out string summary) =>
            TryComputePercentileBox(path, lowerPercentile, upperPercentile, maxSamples, Vector3.right, Vector3.up, Vector3.forward, out box, out summary);

        /// <summary>
        /// Same, but the percentiles are taken along three given orthonormal axes (file
        /// coordinates), e.g. the upright room axes from SplatOrientation. The box is then
        /// axis-aligned in that frame: box coordinate i = dot(position, axis i). A box measured
        /// along the room's own axes stays tight after the room is turned upright.
        /// </summary>
        /// <param name="path">Absolute path of a binary .ply file.</param>
        /// <param name="lowerPercentile">Lower percentile, 0..50.</param>
        /// <param name="upperPercentile">Upper percentile, 50..100.</param>
        /// <param name="maxSamples">Read at most this many points.</param>
        /// <param name="axisX">First axis (unit length).</param>
        /// <param name="axisY">Second axis (unit length).</param>
        /// <param name="axisZ">Third axis (unit length).</param>
        /// <param name="box">The box, in the frame of the three axes.</param>
        /// <param name="summary">Summary or error.</param>
        /// <returns>False on any problem; never throws.</returns>
        public static bool TryComputePercentileBox(string path, float lowerPercentile, float upperPercentile, int maxSamples,
                                                   Vector3 axisX, Vector3 axisY, Vector3 axisZ, out Bounds box, out string summary)
        {
            box = default;
            try
            {
                if (!ReadPositions(path, maxSamples, out var xs, out var ys, out var zs, out var total, out summary))
                    return false;
                if (xs.Count < 8) { summary = $"too few valid positions ({xs.Count})"; return false; }
                if (axisX != Vector3.right || axisY != Vector3.up || axisZ != Vector3.forward)
                {
                    // Project onto the given axes (dot products; managed math, safe off the main thread).
                    for (int i = 0; i < xs.Count; i++)
                    {
                        var p = new Vector3(xs[i], ys[i], zs[i]);
                        xs[i] = Vector3.Dot(p, axisX); ys[i] = Vector3.Dot(p, axisY); zs[i] = Vector3.Dot(p, axisZ);
                    }
                }

                float lo = Mathf.Clamp(lowerPercentile, 0f, 50f), hi = Mathf.Clamp(upperPercentile, 50f, 100f);
                var min = new Vector3(Percentile(xs, lo), Percentile(ys, lo), Percentile(zs, lo));
                var max = new Vector3(Percentile(xs, hi), Percentile(ys, hi), Percentile(zs, hi));
                box = new Bounds((min + max) * 0.5f, max - min);
                summary = $"{lo:0.#}-{hi:0.#} percentile box from {xs.Count:N0} of {total:N0} points: size {box.size}";
                return true;
            }
            catch (Exception e)
            {
                summary = "PLY position read failed: " + e.Message;
                return false;
            }
        }

        // Sorts the list in place, then picks the value at the percentile's rank.
        // Rank = p/100 * (n-1), rounded: p=0 gives the minimum, p=100 the maximum.
        private static float Percentile(List<float> values, float p)
        {
            values.Sort();
            int index = (int)Math.Round(p / 100.0 * (values.Count - 1));
            return values[Mathf.Clamp(index, 0, values.Count - 1)];
        }

        /// <summary>Reads (a subsample of) the vertex positions, skipping non-finite ones.</summary>
        /// <param name="path">Absolute path of a binary .ply file.</param>
        /// <param name="maxSamples">Maximum number of points returned (evenly spaced over the file).</param>
        /// <param name="xs">X coordinates.</param>
        /// <param name="ys">Y coordinates.</param>
        /// <param name="zs">Z coordinates.</param>
        /// <param name="total">Number of vertices declared in the file.</param>
        /// <param name="error">Error description when false.</param>
        /// <returns>True on success.</returns>
        public static bool ReadPositions(string path, int maxSamples, out List<float> xs, out List<float> ys, out List<float> zs,
                                         out long total, out string error) =>
            ReadPositions(path, maxSamples, false, out xs, out ys, out zs, out _, out total, out error);

        /// <summary>
        /// Like <see cref="ReadPositions(string,int,out List{float},out List{float},out List{float},out long,out string)"/>,
        /// optionally also returning each point's opacity in 0..1. 3DGS trainers store opacity as a
        /// logit (inverse sigmoid), so the value is passed through sigmoid(v) = 1 / (1 + e^-v).
        /// </summary>
        /// <param name="path">Absolute path of a binary .ply file.</param>
        /// <param name="maxSamples">Maximum number of points returned (evenly spaced over the file).</param>
        /// <param name="withOpacity">Also read the "opacity" property.</param>
        /// <param name="xs">X coordinates.</param>
        /// <param name="ys">Y coordinates.</param>
        /// <param name="zs">Z coordinates.</param>
        /// <param name="opacities">Opacity per point (0..1); null when not requested or the file has no "opacity" property.</param>
        /// <param name="total">Number of vertices declared in the file.</param>
        /// <param name="error">Error description when false.</param>
        /// <returns>True on success.</returns>
        public static bool ReadPositions(string path, int maxSamples, bool withOpacity, out List<float> xs, out List<float> ys, out List<float> zs,
                                         out List<float> opacities, out long total, out string error)
        {
            xs = new List<float>(); ys = new List<float>(); zs = new List<float>();
            opacities = null;
            total = 0;
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 16);
            if (!ParseHeader(stream, out var elements, out bool littleEndian, out long dataStart, out error)) return false;

            // Byte offset of the vertex element = sum of the sizes of the elements before it.
            long offset = dataStart;
            Element vertex = null;
            foreach (var el in elements)
            {
                if (el.name == "vertex") { vertex = el; break; }
                if (el.rowSize < 0) { error = $"element '{el.name}' before 'vertex' has variable-size rows (lists); unsupported"; return false; }
                offset += el.count * el.rowSize;
            }
            if (vertex == null) { error = "no 'vertex' element"; return false; }
            if (vertex.rowSize < 0) { error = "the vertex element has list properties; unsupported"; return false; }
            if (vertex.xOffset < 0 || vertex.yOffset < 0 || vertex.zOffset < 0) { error = "vertex element has no x/y/z properties"; return false; }

            total = vertex.count;
            if (total <= 0) { error = "the file declares 0 vertices"; return false; }
            long stride = Math.Max(1, total / Math.Max(1, maxSamples)); // read every stride-th row
            int capacity = (int)Math.Min(int.MaxValue, total / stride + 1);
            xs.Capacity = ys.Capacity = zs.Capacity = capacity;
            bool readOpacity = withOpacity && vertex.opacityOffset >= 0;
            if (readOpacity) opacities = new List<float>(capacity);

            // Read rows in chunks. With stride > 1 most rows are skipped, but reading contiguously
            // is still faster than seeking per row for files of a few hundred MB.
            int row = vertex.rowSize;
            const int RowsPerChunk = 8192;
            var buffer = new byte[row * RowsPerChunk];
            stream.Position = offset;
            long rowIndex = 0;
            while (rowIndex < total)
            {
                int rows = (int)Math.Min(RowsPerChunk, total - rowIndex);
                int need = rows * row, got = 0;
                while (got < need)
                {
                    int n = stream.Read(buffer, got, need - got);
                    if (n <= 0) { error = $"file ends early (vertex row {rowIndex + got / row} of {total})"; return xs.Count > 0; }
                    got += n;
                }
                for (int r = 0; r < rows; r++, rowIndex++)
                {
                    if (rowIndex % stride != 0) continue;
                    int b = r * row;
                    float x = ReadCoord(buffer, b + vertex.xOffset, vertex.xyzDouble, littleEndian);
                    float y = ReadCoord(buffer, b + vertex.yOffset, vertex.xyzDouble, littleEndian);
                    float z = ReadCoord(buffer, b + vertex.zOffset, vertex.xyzDouble, littleEndian);
                    if (!float.IsFinite(x) || !float.IsFinite(y) || !float.IsFinite(z)) continue;
                    if (readOpacity)
                    {
                        float logit = ReadCoord(buffer, b + vertex.opacityOffset, vertex.opacityDouble, littleEndian);
                        opacities.Add(float.IsFinite(logit) ? 1f / (1f + MathF.Exp(-logit)) : 0f);
                    }
                    xs.Add(x); ys.Add(y); zs.Add(z);
                }
            }
            error = null;
            return true;
        }

        /// <summary>
        /// Reads (a subsample of) any float/double vertex properties by name, e.g. "x", "opacity",
        /// "scale_0", "rot_0". Values are returned raw (no sigmoid/exp). Rows with a non-finite
        /// value in any requested property are skipped, so all columns stay aligned.
        /// </summary>
        /// <param name="path">Absolute path of a binary .ply file.</param>
        /// <param name="names">Property names to read; all must exist as float/double properties.</param>
        /// <param name="maxSamples">Maximum number of rows returned (evenly spaced over the file).</param>
        /// <param name="columns">One array per requested name, same length.</param>
        /// <param name="total">Number of vertices declared in the file.</param>
        /// <param name="error">Error description when false.</param>
        /// <returns>True on success. Never throws.</returns>
        public static bool ReadProperties(string path, string[] names, int maxSamples, out float[][] columns, out long total, out string error)
        {
            columns = null;
            total = 0;
            try
            {
                using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 16);
                if (!ParseHeader(stream, out var elements, out bool littleEndian, out long dataStart, out error)) return false;

                long offset = dataStart;
                Element vertex = null;
                foreach (var el in elements)
                {
                    if (el.name == "vertex") { vertex = el; break; }
                    if (el.rowSize < 0) { error = $"element '{el.name}' before 'vertex' has variable-size rows (lists); unsupported"; return false; }
                    offset += el.count * el.rowSize;
                }
                if (vertex == null) { error = "no 'vertex' element"; return false; }
                if (vertex.rowSize < 0) { error = "the vertex element has list properties; unsupported"; return false; }

                var props = new (int offset, bool isDouble)[names.Length];
                for (int p = 0; p < names.Length; p++)
                {
                    if (!vertex.floatProps.TryGetValue(names[p], out props[p])) { error = $"the file has no float property '{names[p]}'"; return false; }
                }

                total = vertex.count;
                if (total <= 0) { error = "the file declares 0 vertices"; return false; }
                long stride = Math.Max(1, total / Math.Max(1, maxSamples));
                int capacity = (int)Math.Min(int.MaxValue, total / stride + 1);
                var lists = new List<float>[names.Length];
                for (int p = 0; p < names.Length; p++) lists[p] = new List<float>(capacity);

                int row = vertex.rowSize;
                const int RowsPerChunk = 8192;
                var buffer = new byte[row * RowsPerChunk];
                var values = new float[names.Length];
                stream.Position = offset;
                long rowIndex = 0;
                while (rowIndex < total)
                {
                    int rows = (int)Math.Min(RowsPerChunk, total - rowIndex);
                    int need = rows * row, got = 0;
                    while (got < need)
                    {
                        int n = stream.Read(buffer, got, need - got);
                        if (n <= 0) { error = $"file ends early (vertex row {rowIndex + got / row} of {total})"; return false; }
                        got += n;
                    }
                    for (int r = 0; r < rows; r++, rowIndex++)
                    {
                        if (rowIndex % stride != 0) continue;
                        int b = r * row;
                        bool finite = true;
                        for (int p = 0; p < names.Length && finite; p++)
                        {
                            values[p] = ReadCoord(buffer, b + props[p].offset, props[p].isDouble, littleEndian);
                            finite = float.IsFinite(values[p]);
                        }
                        if (!finite) continue;
                        for (int p = 0; p < names.Length; p++) lists[p].Add(values[p]);
                    }
                }
                columns = new float[names.Length][];
                for (int p = 0; p < names.Length; p++) columns[p] = lists[p].ToArray();
                error = null;
                return true;
            }
            catch (Exception e)
            {
                error = "PLY read failed: " + e.Message;
                return false;
            }
        }

        /// <summary>
        /// Reads float properties of the selected vertex rows only, keeping the row numbers (unlike
        /// ReadProperties, which samples and skips non-finite rows, so its indices are not row numbers).
        /// </summary>
        /// <param name="path">Binary .ply file.</param>
        /// <param name="names">Property names; all must exist as float/double properties.</param>
        /// <param name="select">One byte per vertex row; rows with a non-zero byte are read.</param>
        /// <param name="columns">One array per requested name, one value per returned row.</param>
        /// <param name="rows">Row number of each returned value (rows with a non-finite value are left out).</param>
        /// <param name="error">Error description when false.</param>
        /// <returns>True on success. Never throws.</returns>
        public static bool ReadSelectedRows(string path, string[] names, byte[] select, out float[][] columns, out int[] rows, out string error)
        {
            columns = null;
            rows = null;
            try
            {
                using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 16);
                if (!ParseHeader(stream, out var elements, out bool littleEndian, out long dataStart, out error)) return false;
                long offset = dataStart;
                Element vertex = null;
                foreach (var el in elements)
                {
                    if (el.name == "vertex") { vertex = el; break; }
                    if (el.rowSize < 0) { error = $"element '{el.name}' before 'vertex' has variable-size rows (lists); unsupported"; return false; }
                    offset += el.count * el.rowSize;
                }
                if (vertex == null) { error = "no 'vertex' element"; return false; }
                if (vertex.rowSize < 0) { error = "the vertex element has list properties; unsupported"; return false; }
                if (select == null || select.Length != vertex.count) { error = $"selection has {select?.Length ?? 0} entries for {vertex.count} rows"; return false; }
                var props = new (int offset, bool isDouble)[names.Length];
                for (int p = 0; p < names.Length; p++)
                    if (!vertex.floatProps.TryGetValue(names[p], out props[p])) { error = $"the file has no float property '{names[p]}'"; return false; }

                var lists = new List<float>[names.Length];
                for (int p = 0; p < names.Length; p++) lists[p] = new List<float>();
                var rowList = new List<int>();
                int row = vertex.rowSize;
                const int RowsPerChunk = 8192;
                var buffer = new byte[row * RowsPerChunk];
                var values = new float[names.Length];
                stream.Position = offset;
                long total = vertex.count, rowIndex = 0;
                while (rowIndex < total)
                {
                    int n = (int)Math.Min(RowsPerChunk, total - rowIndex);
                    int need = n * row, got = 0;
                    while (got < need)
                    {
                        int k = stream.Read(buffer, got, need - got);
                        if (k <= 0) { error = $"file ends early (vertex row {rowIndex + got / row} of {total})"; return false; }
                        got += k;
                    }
                    for (int r = 0; r < n; r++, rowIndex++)
                    {
                        if (select[rowIndex] == 0) continue;
                        int b = r * row;
                        bool finite = true;
                        for (int p = 0; p < names.Length && finite; p++)
                        {
                            values[p] = ReadCoord(buffer, b + props[p].offset, props[p].isDouble, littleEndian);
                            finite = float.IsFinite(values[p]);
                        }
                        if (!finite) continue;
                        for (int p = 0; p < names.Length; p++) lists[p].Add(values[p]);
                        rowList.Add((int)rowIndex);
                    }
                }
                columns = new float[names.Length][];
                for (int p = 0; p < names.Length; p++) columns[p] = lists[p].ToArray();
                rows = rowList.ToArray();
                error = null;
                return true;
            }
            catch (Exception e)
            {
                error = "PLY read failed: " + e.Message;
                return false;
            }
        }

        private static float ReadCoord(byte[] buf, int at, bool isDouble, bool littleEndian)
        {
            // BitConverter uses the machine's byte order (little-endian on every platform Unity
            // targets), so big-endian files need their bytes reversed first.
            if (isDouble)
            {
                if (littleEndian == BitConverter.IsLittleEndian) return (float)BitConverter.ToDouble(buf, at);
                var tmp = new byte[8]; Array.Copy(buf, at, tmp, 0, 8); Array.Reverse(tmp);
                return (float)BitConverter.ToDouble(tmp, 0);
            }
            if (littleEndian == BitConverter.IsLittleEndian) return BitConverter.ToSingle(buf, at);
            var t4 = new byte[4]; Array.Copy(buf, at, t4, 0, 4); Array.Reverse(t4);
            return BitConverter.ToSingle(t4, 0);
        }

        private static int TypeSize(string type) => type switch
        {
            "char" or "int8" or "uchar" or "uint8" => 1,
            "short" or "int16" or "ushort" or "uint16" => 2,
            "int" or "int32" or "uint" or "uint32" or "float" or "float32" => 4,
            "double" or "float64" => 8,
            _ => -1,
        };

        private static bool ParseHeader(Stream stream, out List<Element> elements, out bool littleEndian, out long dataStart, out string error)
        {
            elements = new List<Element>();
            littleEndian = true;
            dataStart = 0;
            error = null;

            // Read header lines byte by byte (the header is ASCII and small; the binary data that
            // follows must not be consumed by a buffered text reader).
            var line = new StringBuilder();
            bool first = true, formatSeen = false;
            Element current = null;
            while (true)
            {
                int c = stream.ReadByte();
                if (c < 0) { error = "unexpected end of file inside the header"; return false; }
                if (stream.Position > 1 << 20) { error = "header longer than 1 MB; not a PLY file?"; return false; }
                if (c == '\r') continue;
                if (c != '\n') { line.Append((char)c); continue; }

                var text = line.ToString().Trim();
                line.Clear();
                if (first)
                {
                    if (text != "ply") { error = "not a PLY file (missing 'ply' magic)"; return false; }
                    first = false;
                    continue;
                }
                var parts = text.Split((char[])null, StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length == 0) continue;
                switch (parts[0])
                {
                    case "format":
                        formatSeen = true;
                        if (parts.Length < 2) { error = "malformed format line"; return false; }
                        if (parts[1] == "binary_little_endian") littleEndian = true;
                        else if (parts[1] == "binary_big_endian") littleEndian = false;
                        else { error = $"PLY format '{parts[1]}' is not supported (binary only)"; return false; }
                        break;
                    case "element":
                        if (parts.Length < 3 || !long.TryParse(parts[2], out long count)) { error = "malformed element line: " + text; return false; }
                        current = new Element { name = parts[1], count = count, rowSize = 0 };
                        elements.Add(current);
                        break;
                    case "property":
                        if (current == null) { error = "property before any element"; return false; }
                        if (parts.Length >= 2 && parts[1] == "list") { current.rowSize = -1; break; }
                        if (parts.Length < 3) { error = "malformed property line: " + text; return false; }
                        int size = TypeSize(parts[1]);
                        if (size < 0) { error = $"unknown property type '{parts[1]}'"; return false; }
                        if (current.rowSize < 0) break; // already variable-size; offsets are meaningless
                        string name = parts[2];
                        bool coordType = parts[1] is "float" or "float32" or "double" or "float64";
                        if (coordType) current.floatProps[name] = (current.rowSize, size == 8);
                        if (name is "x" or "y" or "z")
                        {
                            if (!coordType) { error = $"coordinate '{name}' has type '{parts[1]}'; only float/double supported"; return false; }
                            current.xyzDouble = size == 8;
                            if (name == "x") current.xOffset = current.rowSize;
                            else if (name == "y") current.yOffset = current.rowSize;
                            else current.zOffset = current.rowSize;
                        }
                        else if (name == "opacity" && coordType)
                        {
                            current.opacityOffset = current.rowSize;
                            current.opacityDouble = size == 8;
                        }
                        current.rowSize += size;
                        break;
                    case "end_header":
                        if (!formatSeen) { error = "header has no format line"; return false; }
                        dataStart = stream.Position;
                        return true;
                    // "comment" and "obj_info" lines are ignored.
                }
            }
        }
    }
}
