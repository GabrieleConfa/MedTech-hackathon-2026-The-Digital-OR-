// -----------------------------------------------------------------------------------------------
// MeasurementAssessment.cs  (module: Measurement)
//
// What:  Keeps "check lengths" (real distances measured with a tape, e.g. the door width) for the
//        current reconstruction and compares them with what the app measures: error per check,
//        mean absolute error, RMSE (root mean square error), worst case, and the scale the checks
//        imply on their own.
// Why:   Tells how far the distances shown in the demo can be trusted, and whether the error comes
//        mostly from the scale factor (all errors with the same sign) or from picking and the
//        reconstruction (errors of mixed sign). Comparing two reconstructions (e.g. the first video
//        and a better-quality one) with the same check lengths shows whether quality improved.
// How it connects: implements IMeasurementAssessment. Uses ISceneScale for meters, ISplatScene for
//        the reconstruction key and frame, IAnnotationService for the lines. Filled by PointPicker
//        (K key) and the add_check_length command; read by assess_measurements and the HUD.
// Extend: more statistics in Summarize (and AssessmentSummary); other export formats next to
//        TryExportCsv.
//
// Storage: points are stored in the reconstruction's own frame (ISplatScene.ReconstructionFrame),
// so they stay on the same spot of the room even if the axis correction changes; they are converted
// to world space when read. One set per reconstruction key (path + size + date), like the scale,
// because a new reconstruction has different coordinates and the old points would be meaningless.
// Statistics are recomputed on every call with the CURRENT scale, so recalibrating updates them.
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using DigitalOR.Core;
using UnityEngine;

namespace DigitalOR.Measurement
{
    /// <summary>Check lengths and accuracy statistics for the current reconstruction.</summary>
    [DefaultExecutionOrder(-435)]
    public sealed class MeasurementAssessment : MonoBehaviour, IMeasurementAssessment
    {
        [SerializeField] private MeasurementConfig config;

        [Serializable]
        private sealed class Stored
        {
            public string id;
            public string name;
            public Vector3 localA, localB; // reconstruction frame
            public float trueMeters;
        }

        [Serializable]
        private sealed class StoredSet
        {
            public string source;
            public int nextId = 1;
            public List<Stored> items = new();
        }

        [Serializable]
        private sealed class FileData
        {
            public int version = 1;
            public List<StoredSet> sets = new();
        }

        private StoredSet m_Set = new();
        private string m_SourceKey;
        private bool m_AnnotationsShown;

        private string PersistFile => Path.Combine(Application.persistentDataPath, "digital_or_checks.json");

        private void Awake()
        {
            if (config == null) config = ScriptableObject.CreateInstance<MeasurementConfig>();
            Services.Register<IMeasurementAssessment>(this);
        }

        private void OnEnable()
        {
            EventBus.Subscribe<SplatSceneChanged>(OnSplatSceneChanged);
            EventBus.Subscribe<ScaleChanged>(OnScaleChanged);
            EventBus.Subscribe<AnnotationsCleared>(OnAnnotationsCleared);
        }

        private void OnDisable()
        {
            EventBus.Unsubscribe<SplatSceneChanged>(OnSplatSceneChanged);
            EventBus.Unsubscribe<ScaleChanged>(OnScaleChanged);
            EventBus.Unsubscribe<AnnotationsCleared>(OnAnnotationsCleared);
        }

        private void OnDestroy() => Services.Unregister<IMeasurementAssessment>(this);

        // ------------------------------------------------------------ IMeasurementAssessment ----

        /// <inheritdoc />
        public IReadOnlyList<CheckLength> Entries
        {
            get
            {
                var list = new List<CheckLength>(m_Set.items.Count);
                foreach (var s in m_Set.items) list.Add(Evaluate(s));
                return list;
            }
        }

        /// <inheritdoc />
        public bool TryAdd(string name, Vector3 a, Vector3 b, float trueMeters, out CheckLength entry, out string error)
        {
            entry = default;
            if (!(trueMeters > 0f) || float.IsInfinity(trueMeters)) { error = $"The true length must be a positive number of meters (got {trueMeters})."; return false; }
            if ((a - b).sqrMagnitude < 1e-12f) { error = "The two points are the same; pick both ends of the length."; return false; }
            if (m_SourceKey == null) { error = "No scene loaded yet."; return false; }

            var frame = Frame();
            var s = new Stored
            {
                id = "c" + m_Set.nextId++,
                name = string.IsNullOrWhiteSpace(name) ? "check" : name.Trim(),
                localA = frame != null ? frame.InverseTransformPoint(a) : a,
                localB = frame != null ? frame.InverseTransformPoint(b) : b,
                trueMeters = trueMeters,
            };
            m_Set.items.Add(s);
            Persist();
            entry = Evaluate(s);
            DrawOne(entry);
            m_AnnotationsShown = true;
            AppLog.Info("Assess", $"Check length {entry.id} '{entry.name}' added: {Describe(entry)}.");
            error = null;
            return true;
        }

        /// <inheritdoc />
        public int Remove(string idOrName)
        {
            if (string.IsNullOrWhiteSpace(idOrName)) return 0;
            var key = idOrName.Trim();
            var removed = m_Set.items.FindAll(s => string.Equals(s.id, key, StringComparison.OrdinalIgnoreCase) ||
                                                    string.Equals(s.name, key, StringComparison.OrdinalIgnoreCase));
            if (removed.Count == 0) return 0;
            Services.TryGet<IAnnotationService>(out var ann);
            foreach (var s in removed)
            {
                m_Set.items.Remove(s);
                ann?.Remove("check/" + s.id);
            }
            Persist();
            return removed.Count;
        }

        /// <inheritdoc />
        public void Clear()
        {
            m_Set.items.Clear();
            m_Set.nextId = 1;
            if (Services.TryGet<IAnnotationService>(out var ann)) ann.RemoveByPrefix("check/");
            Persist();
        }

        /// <inheritdoc />
        public AssessmentSummary Summarize()
        {
            var entries = Entries;
            var sum = new AssessmentSummary { count = entries.Count, worstName = null };
            Services.TryGet<ISceneScale>(out var scale);
            sum.calibrated = scale != null && scale.IsCalibrated;
            sum.currentMetersPerUnit = scale != null ? scale.MetersPerUnit : float.NaN;

            if (entries.Count == 0)
            {
                sum.text = "No check lengths yet. Measure a real distance with a tape (e.g. the door width), press K, click both ends and type the true length. Do not use the length you calibrated with.";
                return sum;
            }

            // Least-squares scale from the checks alone: minimise sum (s * u_i - T_i)^2 over s,
            // which gives s = sum(T_i * u_i) / sum(u_i^2). Independent of the current calibration.
            double tu = 0, uu = 0;
            foreach (var e in entries) { tu += e.trueMeters * e.sceneUnits; uu += (double)e.sceneUnits * e.sceneUnits; }
            sum.impliedMetersPerUnit = uu > 0 ? (float)(tu / uu) : float.NaN;

            var sb = new StringBuilder();
            if (!sum.calibrated)
            {
                sb.Append($"{entries.Count} check length(s), but the scale is not set, so there are no errors in meters yet. ");
                sb.Append($"The checks alone imply 1 unit = {sum.impliedMetersPerUnit:0.#####} m. ");
                sb.Append("Calibrate with a different known length (e.g. the door height), then assess again.");
                sum.text = sb.ToString();
                return sum;
            }

            double absSum = 0, sqSum = 0, relAbsSum = 0, relSum = 0;
            int positive = 0;
            foreach (var e in entries)
            {
                float abs = Mathf.Abs(e.errorMeters);
                absSum += abs;
                sqSum += (double)e.errorMeters * e.errorMeters;
                relAbsSum += Mathf.Abs(e.relativeError);
                relSum += e.relativeError;
                if (e.errorMeters > 0f) positive++;
                if (sum.worstName == null || abs > sum.maxAbsErrorMeters) { sum.maxAbsErrorMeters = abs; sum.worstName = $"{e.name} ({e.id})"; }
            }
            int n = entries.Count;
            sum.meanAbsErrorMeters = (float)(absSum / n);
            sum.rmseMeters = (float)Math.Sqrt(sqSum / n);
            sum.meanAbsRelativeError = (float)(relAbsSum / n);
            sum.meanRelativeError = (float)(relSum / n);

            sb.Append($"{n} check length(s): mean abs error {Len(sum.meanAbsErrorMeters)} ({sum.meanAbsRelativeError * 100f:0.#} %), ");
            sb.Append($"RMSE {Len(sum.rmseMeters)}, worst {Len(sum.maxAbsErrorMeters)} ({sum.worstName}). ");

            // Interpretation: with several checks that all err the same way, the scale factor is the
            // likely main cause; mixed signs point at picking/reconstruction noise.
            float scaleDiff = sum.impliedMetersPerUnit / sum.currentMetersPerUnit - 1f;
            if (n >= 2 && (positive == n || positive == 0))
                sb.Append($"All errors are {(positive == n ? "too long" : "too short")}: the scale is probably off by about {scaleDiff * 100f:+0.#;-0.#} % ");
            else
                sb.Append($"Errors have mixed signs (picking/reconstruction noise); the checks imply a scale {scaleDiff * 100f:+0.#;-0.#} % from the current one ");
            sb.Append($"(checks: 1 unit = {sum.impliedMetersPerUnit:0.#####} m, current: {sum.currentMetersPerUnit:0.#####} m).");
            sb.Append(RepeatabilityNote(entries));
            sum.text = sb.ToString();
            return sum;
        }

        /// <inheritdoc />
        public void ShowAnnotations()
        {
            if (!Services.TryGet<IAnnotationService>(out var ann)) return;
            ann.RemoveByPrefix("check/");
            foreach (var e in Entries) DrawOne(e);
            m_AnnotationsShown = true;
        }

        /// <inheritdoc />
        public bool TryExportCsv(out string path, out string error)
        {
            path = Path.Combine(Application.persistentDataPath, $"digital_or_checks_{DateTime.Now:yyyyMMdd_HHmmss}.csv");
            try
            {
                var inv = CultureInfo.InvariantCulture; // "." as decimal separator on every machine
                var sum = Summarize();
                var sb = new StringBuilder();
                sb.AppendLine("# Digital OR check-length assessment (demo, not a validated measurement system)");
                sb.AppendLine("# reconstruction," + Csv(m_SourceKey));
                sb.AppendLine("# calibrated," + sum.calibrated + ",meters_per_unit," + sum.currentMetersPerUnit.ToString("R", inv));
                sb.AppendLine("id,name,true_m,scene_units,measured_m,error_m,relative_error,ax,ay,az,bx,by,bz");
                foreach (var e in Entries)
                {
                    sb.Append(string.Join(",", Csv(e.id), Csv(e.name), F(e.trueMeters), F(e.sceneUnits),
                        e.metersValid ? F(e.measuredMeters) : "", e.metersValid ? F(e.errorMeters) : "", e.metersValid ? F(e.relativeError) : "",
                        F(e.pointA.x), F(e.pointA.y), F(e.pointA.z), F(e.pointB.x), F(e.pointB.y), F(e.pointB.z)));
                    sb.AppendLine();
                }
                sb.AppendLine("# summary," + Csv(sum.text));
                File.WriteAllText(path, sb.ToString(), new UTF8Encoding(false));
                error = null;
                return true;

                string F(float v) => v.ToString("0.######", inv);
            }
            catch (Exception e)
            {
                error = $"Could not write '{path}': {e.Message}";
                return false;
            }
        }

        // ------------------------------------------------------------ evaluation -----------------

        private CheckLength Evaluate(Stored s)
        {
            var frame = Frame();
            var a = frame != null ? frame.TransformPoint(s.localA) : s.localA;
            var b = frame != null ? frame.TransformPoint(s.localB) : s.localB;
            var e = new CheckLength
            {
                id = s.id, name = s.name, pointA = a, pointB = b, trueMeters = s.trueMeters,
                sceneUnits = Vector3.Distance(a, b),
                measuredMeters = float.NaN, errorMeters = float.NaN, relativeError = float.NaN,
            };
            if (Services.TryGet<ISceneScale>(out var scale) && scale.IsCalibrated)
            {
                e.metersValid = true;
                e.measuredMeters = scale.ToMeters(e.sceneUnits);
                e.errorMeters = e.measuredMeters - e.trueMeters;
                e.relativeError = e.errorMeters / e.trueMeters;
            }
            return e;
        }

        /// <summary>One-line description of an entry, e.g. "0.874 m vs true 0.900 m (-2.6 cm, -2.9 %)".</summary>
        public static string Describe(CheckLength e)
        {
            if (!e.metersValid) return $"{e.sceneUnits:0.####} units vs true {e.trueMeters:0.###} m (scale not set)";
            return $"{e.measuredMeters:0.000} m vs true {e.trueMeters:0.000} m ({SignedLen(e.errorMeters)}, {e.relativeError * 100f:+0.0;-0.0} %)";
        }

        // Spread of repeated picks of the same length (same name): the picking repeatability.
        private static string RepeatabilityNote(IReadOnlyList<CheckLength> entries)
        {
            var groups = new Dictionary<string, List<float>>(StringComparer.OrdinalIgnoreCase);
            foreach (var e in entries)
            {
                if (!groups.TryGetValue(e.name, out var l)) groups[e.name] = l = new List<float>();
                l.Add(e.measuredMeters);
            }
            var parts = new List<string>();
            foreach (var kv in groups)
            {
                if (kv.Value.Count < 2) continue;
                float mean = 0f;
                foreach (var v in kv.Value) mean += v;
                mean /= kv.Value.Count;
                float sq = 0f;
                foreach (var v in kv.Value) sq += (v - mean) * (v - mean);
                float sd = Mathf.Sqrt(sq / (kv.Value.Count - 1)); // sample standard deviation
                parts.Add($"{kv.Key}: {kv.Value.Count} picks, spread (std) {Len(sd)}");
            }
            return parts.Count == 0 ? "" : " Repeatability: " + string.Join("; ", parts) + ".";
        }

        private static string Len(float m) => Mathf.Abs(m) < 1f ? $"{m * 100f:0.0} cm" : $"{m:0.000} m";
        private static string SignedLen(float m) => Mathf.Abs(m) < 1f ? $"{m * 100f:+0.0;-0.0} cm" : $"{m:+0.000;-0.000} m";
        private static string Csv(string s) => "\"" + (s ?? "").Replace("\"", "\"\"") + "\"";

        private void DrawOne(CheckLength e)
        {
            if (!Services.TryGet<IAnnotationService>(out var ann)) return;
            ann.DrawLine("check/" + e.id, e.pointA, e.pointB, config.checkColor, $"{e.name}: {Describe(e)}");
        }

        private static Transform Frame() => Services.TryGet<ISplatScene>(out var s) ? s.ReconstructionFrame : null;

        // ------------------------------------------------------------ events & persistence -------

        private void OnSplatSceneChanged(SplatSceneChanged evt)
        {
            if (!Services.TryGet<ISplatScene>(out var scene) || scene.IsLoading) return;
            var key = scene.SourceKey;
            if (key == null || key == m_SourceKey) return;
            m_SourceKey = key;
            if (Services.TryGet<IAnnotationService>(out var ann)) ann.RemoveByPrefix("check/");
            m_Set = (config.persistCheckLengths ? ReadFile().sets.Find(x => x != null && x.source == key) : null)
                    ?? new StoredSet { source = key };
            m_Set.items ??= new List<Stored>();
            if (m_Set.items.Count > 0)
            {
                AppLog.Info("Assess", $"Restored {m_Set.items.Count} check length(s) for this reconstruction.");
                ShowAnnotations();
            }
        }

        // Labels contain meters, so they change with the scale.
        private void OnScaleChanged(ScaleChanged evt)
        {
            if (m_AnnotationsShown && m_Set.items.Count > 0) ShowAnnotations();
        }

        private void OnAnnotationsCleared(AnnotationsCleared evt) => m_AnnotationsShown = false;

        private void Persist()
        {
            if (!config.persistCheckLengths || m_SourceKey == null) return;
            try
            {
                var data = ReadFile();
                data.sets.RemoveAll(x => x == null || x.source == m_SourceKey);
                m_Set.source = m_SourceKey;
                data.sets.Add(m_Set);
                File.WriteAllText(PersistFile, JsonUtility.ToJson(data, true));
            }
            catch (Exception e)
            {
                AppLog.Warn("Assess", $"Could not save check lengths: {e.Message}");
            }
        }

        private FileData ReadFile()
        {
            try
            {
                if (File.Exists(PersistFile))
                {
                    var data = JsonUtility.FromJson<FileData>(File.ReadAllText(PersistFile));
                    if (data != null) { data.sets ??= new List<StoredSet>(); return data; }
                }
            }
            catch (Exception e)
            {
                AppLog.Warn("Assess", $"Could not read saved check lengths: {e.Message}");
            }
            return new FileData();
        }
    }
}
