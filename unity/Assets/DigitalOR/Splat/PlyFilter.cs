// -----------------------------------------------------------------------------------------------
// PlyFilter.cs  (module: Splat)
//
// What:  Writes a copy of a binary 3DGS .ply that keeps only the Gaussians at or above an opacity
//        threshold AND inside every barrier plane (room walls, SplatWalls). Every kept row is
//        copied byte for byte; only the vertex count in the header changes.
// Why:   The splat package (never modified) has no runtime opacity cutoff and loads only from a
//        file path, so runtime cleaning (SplatCleaning) renders a filtered copy instead.
// How it connects: SplatCleaning calls it on a worker thread; the output goes to the cache folder.
//        Offline, delete-only cleanup is digital-or/tools/splat_cleanup/clean_cpu.py.
// Barriers: plane (n, d) with n pointing into the room; a Gaussian centre p is kept only if
//        dot(n, p) + d > margin for every plane, i.e. on-the-wall and outside Gaussians go.
// Highlights: an optional Recolor paints chosen rows (segmented objects, SplatHighlights): the
//        base colour f_dc_* is set to the object's colour and f_rest_* to 0 (no view-dependent
//        tint), so the object shows in that colour from every side. Opacity and shape stay.
// Extend: more row filters (scale, box) can be added to the row loop.
// Format notes: the vertex element must come first and have fixed-size rows (no lists); elements
//        after it are copied unchanged. Opacity is stored as a logit, so the comparison is done
//        on logits: sigmoid(v) >= t  <=>  v >= ln(t / (1 - t)).
// Thread safety: pure file IO, no Unity API.
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using UnityEngine;

namespace DigitalOR.Splat
{
    /// <summary>Opacity filter for binary little-endian 3DGS .ply files.</summary>
    public static class PlyFilter
    {
        /// <summary>Rows to paint: per source row an object number, per object the f_dc values.</summary>
        public sealed class Recolor
        {
            /// <summary>Per source row: 0 = keep, k = paint with <see cref="Dc"/>[k].</summary>
            public readonly byte[] Index;
            /// <summary>Per object number: f_dc_0..2, or null = do not paint that object.</summary>
            public readonly float[][] Dc;

            /// <summary>Creates a recolour table.</summary>
            public Recolor(byte[] index, float[][] dc) { Index = index; Dc = dc; }
        }

        /// <summary>
        /// Copies <paramref name="src"/> to <paramref name="dst"/>, keeping only Gaussians with
        /// opacity &gt;= <paramref name="minOpacity"/> that lie inside every barrier plane.
        /// </summary>
        /// <param name="src">Source .ply (binary little endian, float "opacity" property).</param>
        /// <param name="dst">Output path (overwritten; written to a .tmp first, then renamed).</param>
        /// <param name="minOpacity">Threshold in 0..1 (0 = no opacity filter).</param>
        /// <param name="planes">Barriers (nx, ny, nz, d) in file coordinates, normal pointing inside; may be null.</param>
        /// <param name="margin">Barrier thickness: kept only if dot(n, p) + d &gt; margin for every plane.</param>
        /// <param name="recolor">Rows to paint (segmented objects); null = no painting.</param>
        /// <param name="kept">Gaussians written.</param>
        /// <param name="total">Gaussians in the source.</param>
        /// <param name="error">Why it failed.</param>
        /// <returns>True on success; never throws.</returns>
        public static bool TryWriteFiltered(string src, string dst, float minOpacity, IReadOnlyList<Vector4> planes, float margin,
                                            Recolor recolor, out long kept, out long total, out string error)
        {
            kept = total = 0;
            string tmp = dst + ".tmp";
            try
            {
                using (var input = new FileStream(src, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20))
                {
                    if (!ReadHeader(input, out var lines, out error)) return false;
                    if (!ParseLayout(lines, out int vertexLine, out total, out int rowSize, out int opacityOffset, out bool opacityDouble,
                                     out int xOff, out int yOff, out int zOff, out var dcOff, out var restOff, out error)) return false;
                    if (recolor != null)
                    {
                        if (recolor.Index == null || recolor.Index.LongLength != total) { error = $"highlight labels ({recolor.Index?.Length ?? 0}) do not match the {total} Gaussians"; return false; }
                        if (dcOff[0] < 0 || dcOff[1] < 0 || dcOff[2] < 0) { error = "painting needs float f_dc_0..2 properties"; return false; }
                    }
                    var paintRow = new byte[rowSize];
                    int planeCount = planes?.Count ?? 0;
                    if (planeCount > 0 && (xOff < 0 || yOff < 0 || zOff < 0)) { error = "barriers need float x, y, z properties"; return false; }

                    // Compare logits instead of applying sigmoid to every row; t = 0 keeps everything.
                    double t = Math.Clamp(minOpacity, 1e-6, 1 - 1e-6);
                    double minLogit = minOpacity <= 0f ? double.NegativeInfinity : Math.Log(t / (1 - t));

                    Directory.CreateDirectory(Path.GetDirectoryName(dst));
                    using var output = new FileStream(tmp, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20);
                    // The kept count is only known after the pass, and padding the number in the
                    // header is risky for some PLY parsers. So the rows go to a scratch file first
                    // (deleted on close), then header + rows are written to the output.
                    var rowsTmp = tmp + ".rows";
                    using (var rows = new FileStream(rowsTmp, FileMode.Create, FileAccess.ReadWrite, FileShare.None, 1 << 20, FileOptions.DeleteOnClose))
                    {
                        const int RowsPerChunk = 16384;
                        var buf = new byte[rowSize * RowsPerChunk];
                        long done = 0;
                        while (done < total)
                        {
                            int n = (int)Math.Min(RowsPerChunk, total - done);
                            ReadExactly(input, buf, n * rowSize);
                            for (int r = 0; r < n; r++)
                            {
                                int at = r * rowSize;
                                // BitConverter uses the machine's byte order: little endian on every
                                // platform this viewer targets (x64/ARM64), same as the file.
                                double logit = opacityDouble ? BitConverter.ToDouble(buf, at + opacityOffset) : BitConverter.ToSingle(buf, at + opacityOffset);
                                // NaN fails the comparison and is dropped, which is what we want.
                                if (!(logit >= minLogit)) continue;
                                if (planeCount > 0)
                                {
                                    float px = BitConverter.ToSingle(buf, at + xOff), py = BitConverter.ToSingle(buf, at + yOff), pz = BitConverter.ToSingle(buf, at + zOff);
                                    bool inside = float.IsFinite(px) && float.IsFinite(py) && float.IsFinite(pz);
                                    for (int k = 0; inside && k < planeCount; k++)
                                    {
                                        var pl = planes[k];
                                        inside = pl.x * px + pl.y * py + pl.z * pz + pl.w > margin;
                                    }
                                    if (!inside) continue;
                                }
                                int obj = recolor != null ? recolor.Index[done + r] : 0;
                                float[] dc = obj > 0 && obj < recolor.Dc.Length ? recolor.Dc[obj] : null;
                                if (dc != null)
                                {
                                    // Paint a copy of the row: base colour = object colour, no view-dependent part.
                                    Buffer.BlockCopy(buf, at, paintRow, 0, rowSize);
                                    for (int c = 0; c < 3; c++) BitConverter.TryWriteBytes(new Span<byte>(paintRow, dcOff[c], 4), dc[c]);
                                    foreach (var off in restOff) BitConverter.TryWriteBytes(new Span<byte>(paintRow, off, 4), 0f);
                                    rows.Write(paintRow, 0, rowSize);
                                }
                                else rows.Write(buf, at, rowSize);
                                kept++;
                            }
                            done += n;
                        }

                        lines[vertexLine] = $"element vertex {kept}";
                        var header = Encoding.ASCII.GetBytes(string.Join("\n", lines) + "\n");
                        output.Write(header, 0, header.Length);
                        rows.Position = 0;
                        rows.CopyTo(output);
                    }
                    input.CopyTo(output); // elements after the vertex element, unchanged
                }
                if (File.Exists(dst)) File.Delete(dst);
                File.Move(tmp, dst);
                error = null;
                return true;
            }
            catch (Exception e)
            {
                error = "filtering failed: " + e.Message;
                try { if (File.Exists(tmp)) File.Delete(tmp); } catch (Exception) { /* best effort */ }
                return false;
            }
        }

        // Reads header lines up to and including "end_header"; leaves the stream at the first data byte.
        private static bool ReadHeader(Stream s, out List<string> lines, out string error)
        {
            lines = new List<string>();
            var sb = new StringBuilder();
            while (true)
            {
                int b = s.ReadByte();
                if (b < 0) { error = "file ends inside the header"; return false; }
                if (b == '\n')
                {
                    var line = sb.ToString().TrimEnd('\r');
                    sb.Clear();
                    lines.Add(line);
                    if (line == "end_header") { error = null; return true; }
                    if (lines.Count > 1000) { error = "header too long"; return false; }
                }
                else sb.Append((char)b);
            }
        }

        private static bool ParseLayout(List<string> lines, out int vertexLine, out long count, out int rowSize,
                                        out int opacityOffset, out bool opacityDouble, out int xOff, out int yOff, out int zOff,
                                        out int[] dcOff, out List<int> restOff, out string error)
        {
            vertexLine = -1; count = 0; rowSize = 0; opacityOffset = -1; opacityDouble = false; xOff = yOff = zOff = -1;
            dcOff = new[] { -1, -1, -1 };
            restOff = new List<int>();
            if (lines.Count == 0 || lines[0] != "ply") { error = "not a PLY file"; return false; }
            bool inVertex = false, seenElement = false;
            for (int i = 1; i < lines.Count; i++)
            {
                var p = lines[i].Split(' ', StringSplitOptions.RemoveEmptyEntries);
                if (p.Length == 0) continue;
                if (p[0] == "format" && (p.Length < 2 || p[1] != "binary_little_endian")) { error = "only binary_little_endian is supported"; return false; }
                if (p[0] == "element")
                {
                    if (!seenElement && p.Length >= 3 && p[1] == "vertex" && long.TryParse(p[2], out count)) { vertexLine = i; inVertex = true; }
                    else if (!seenElement) { error = "the first element must be 'vertex'"; return false; }
                    else inVertex = false;
                    seenElement = true;
                }
                else if (p[0] == "property" && inVertex)
                {
                    if (p.Length >= 2 && p[1] == "list") { error = "list properties in the vertex element are not supported"; return false; }
                    int size = TypeSize(p[1]);
                    if (size == 0) { error = $"unknown property type '{p[1]}'"; return false; }
                    if (p.Length >= 3 && p[1] is "float" or "float32")
                    {
                        if (p[2] == "x") xOff = rowSize; else if (p[2] == "y") yOff = rowSize; else if (p[2] == "z") zOff = rowSize;
                        else if (p[2] == "f_dc_0") dcOff[0] = rowSize; else if (p[2] == "f_dc_1") dcOff[1] = rowSize; else if (p[2] == "f_dc_2") dcOff[2] = rowSize;
                        else if (p[2].StartsWith("f_rest_", StringComparison.Ordinal)) restOff.Add(rowSize);
                    }
                    if (p.Length >= 3 && p[2] == "opacity")
                    {
                        if (p[1] is "float" or "float32") opacityOffset = rowSize;
                        else if (p[1] is "double" or "float64") { opacityOffset = rowSize; opacityDouble = true; }
                    }
                    rowSize += size;
                }
            }
            if (vertexLine < 0) { error = "no vertex element"; return false; }
            if (opacityOffset < 0) { error = "no float 'opacity' property (not a 3DGS file?)"; return false; }
            error = null;
            return true;
        }

        private static int TypeSize(string type) => type switch
        {
            "char" or "uchar" or "int8" or "uint8" => 1,
            "short" or "ushort" or "int16" or "uint16" => 2,
            "int" or "uint" or "float" or "int32" or "uint32" or "float32" => 4,
            "double" or "float64" => 8,
            _ => 0,
        };

        private static void ReadExactly(Stream s, byte[] buf, int count)
        {
            int got = 0;
            while (got < count)
            {
                int n = s.Read(buf, got, count - got);
                if (n <= 0) throw new EndOfStreamException("file ends inside the vertex data");
                got += n;
            }
        }
    }
}
