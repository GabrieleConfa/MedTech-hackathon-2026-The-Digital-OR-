// -----------------------------------------------------------------------------------------------
// CameraNavigator.cs  (module: Navigation)
//
// What:  Drives the main camera: free-fly (WASD + mouse), orbit around a pivot, focus on a box,
//        named viewpoints (presets + saved at runtime, persisted per reconstruction) and smooth transitions.
// Why:   Flying through the reconstruction is the core interaction; commands (fly_to, look_at,
//        save_viewpoint) reuse the same functions through Core's ICameraNavigator.
// How it connects:
//   * Registers as ICameraNavigator in Services. The Commands module calls it; nothing here
//     knows about commands.
//   * Reads ISplatScene (scene size for auto speed, start pose / initial framing), IObjectRegistry and
//     SessionContext (F = focus the last referenced object), IProxyGeometry (orbit pivot under
//     the cursor) through Services, all optional.
// Extend: new camera mode -> add a value to Core.NavigationMode, a branch in Update, and handle
//        it in SetMode. New key binding -> NavInput + HandleHotkeys.
//
// Controls (also in README):
//   Right mouse drag  look (fly) / orbit (orbit)      W A S D  move      Q / E  down / up
//   Shift / Ctrl      faster / slower                  Scroll   speed (fly) / zoom (orbit)
//   Middle drag       pan (orbit)                      O        toggle fly / orbit
//   F                 focus last referenced object     H        overview of the whole scene
//   1..9              go to viewpoint "1".."9"         Alt+1..9 save current pose as "1".."9"
//
// Math notes:
//   * Orientation is kept as yaw (around world Y) and pitch (around the camera's X) in degrees,
//     rotation = Quaternion.Euler(pitch, yaw, 0). Keeping roll at zero and clamping pitch to
//     +-89 degrees avoids flipping over the pole and keeps the horizon level.
//   * Orbit: the camera looks along its forward vector f. To see the pivot p from distance d,
//     it must stand at p - f * d.
//   * Focus: a sphere of radius R fits inside a view cone of half-angle a when the distance from
//     the cone apex is at least R / sin(a). We use the smaller of the vertical and horizontal
//     half-angles, so the object fits in both directions.
// -----------------------------------------------------------------------------------------------
using System;
using System.Collections.Generic;
using System.IO;
using DigitalOR.Core;
using UnityEngine;

namespace DigitalOR.Navigation
{
    /// <summary>
    /// Fly / orbit camera controller with viewpoints and smooth transitions; implements <see cref="ICameraNavigator"/>.
    /// </summary>
    [RequireComponent(typeof(Camera))]
    [DefaultExecutionOrder(-400)]
    public sealed class CameraNavigator : MonoBehaviour, ICameraNavigator
    {
        /// <summary>Speeds, sensitivities and preset viewpoints.</summary>
        [SerializeField] private NavigationConfig config;

        /// <summary>
        /// Place the camera automatically when a scene finishes loading: a saved "start" viewpoint,
        /// else the start pose inside the room (NavigationConfig.startInsideRoom), else the whole scene.
        /// </summary>
        [Tooltip("Place the camera when the scene loads: 'start' viewpoint, else inside the room, else frame the whole scene.")]
        [SerializeField] private bool frameSceneOnLoad = true;

        private Camera m_Camera;
        private NavigationMode m_Mode = NavigationMode.Fly;
        private float m_Yaw, m_Pitch;
        private float m_SpeedMultiplier = 1f;
        private Vector3 m_Pivot;
        private float m_OrbitDistance = 3f;
        // Key of the reconstruction whose viewpoints are loaded (ISplatScene.SourceKey).
        private string m_SourceKey;

        // Active transition (null when idle).
        private Transition? m_Transition;

        private readonly List<ViewpointData> m_Viewpoints = new();
        // Names in m_Viewpoints that were saved at runtime (persisted), as opposed to config presets.
        private readonly HashSet<string> m_SavedNames = new(StringComparer.OrdinalIgnoreCase);

        private struct Transition
        {
            public Vector3 fromPos, toPos;
            public Quaternion fromRot, toRot;
            public float elapsed, duration;
        }

        /// <inheritdoc />
        public Camera Camera => m_Camera;

        /// <inheritdoc />
        public NavigationMode Mode => m_Mode;

        /// <summary>Current speed multiplier changed with the scroll wheel in fly mode (shown in the HUD).</summary>
        public float SpeedMultiplier => m_SpeedMultiplier;

        /// <summary>Base speed in scene units per second (before multipliers).</summary>
        public float BaseSpeed
        {
            get
            {
                if (config.autoSpeedFromScene && Services.TryGet<ISplatScene>(out var scene))
                    return Mathf.Max(0.01f, scene.WorldBounds.size.magnitude * config.autoSpeedFraction);
                return config.moveSpeed;
            }
        }

        /// <inheritdoc />
        public IReadOnlyList<string> ViewpointNames
        {
            get
            {
                var names = new List<string>(m_Viewpoints.Count);
                foreach (var v in m_Viewpoints) names.Add(v.name);
                return names;
            }
        }

        private string ViewpointFile => Path.Combine(Application.persistentDataPath, "digital_or_viewpoints.json");

        private void Awake()
        {
            m_Camera = GetComponent<Camera>();
            if (config == null)
            {
                config = ScriptableObject.CreateInstance<NavigationConfig>();
                AppLog.Warn("Navigation", "No NavigationConfig assigned; using defaults.");
            }
            Services.Register<ICameraNavigator>(this);
            SyncAnglesFromTransform();

            LoadViewpointsFor(null); // presets only; saved ones follow when the scene is known
        }

        private void OnEnable() => EventBus.Subscribe<SplatSceneChanged>(OnSplatSceneChanged);

        private void OnDisable()
        {
            EventBus.Unsubscribe<SplatSceneChanged>(OnSplatSceneChanged);
            Cursor.lockState = CursorLockMode.None;
        }

        private void OnDestroy() => Services.Unregister<ICameraNavigator>(this);

        private void Update()
        {
            float dt = Time.unscaledDeltaTime; // independent of Time.timeScale (pausing the sim must not freeze the camera)

            HandleHotkeys();

            if (m_Transition.HasValue)
            {
                // Any manual movement cancels the transition so the user is never "fought" by it.
                if (NavInput.MoveAxes() != Vector3.zero || NavInput.LookPressed()) CancelTransition();
                else { StepTransition(dt); return; }
            }

            UpdateCursorLock();
            if (m_Mode == NavigationMode.Fly) UpdateFly(dt);
            else UpdateOrbit();
        }

        // ---------------------------------------------------------------- ICameraNavigator ------

        /// <inheritdoc />
        public void SetMode(NavigationMode mode)
        {
            if (mode == m_Mode) return;
            m_Mode = mode;
            if (mode == NavigationMode.Orbit) ChooseOrbitPivot();
            AppLog.Info("Navigation", $"Mode: {mode}");
        }

        /// <inheritdoc />
        public void FlyTo(Vector3 position, Quaternion rotation, float durationSeconds)
        {
            if (durationSeconds <= 0f)
            {
                transform.SetPositionAndRotation(position, rotation);
                SyncAnglesFromTransform();
                m_Transition = null;
                return;
            }
            m_Transition = new Transition
            {
                fromPos = transform.position, fromRot = transform.rotation,
                toPos = position, toRot = rotation,
                elapsed = 0f, duration = durationSeconds,
            };
        }

        /// <inheritdoc />
        public void LookAt(Vector3 target, float durationSeconds)
        {
            var dir = target - transform.position;
            if (dir.sqrMagnitude < 1e-10f) return;
            m_Pivot = target;
            m_OrbitDistance = dir.magnitude;
            FlyTo(transform.position, Quaternion.LookRotation(dir, Vector3.up), durationSeconds);
        }

        /// <inheritdoc />
        public void Focus(Bounds bounds, float durationSeconds)
        {
            float radius = Mathf.Max(bounds.extents.magnitude, 0.001f) * config.focusPadding;
            // Half-angles of the view frustum: vertical from the camera FOV, horizontal from the
            // aspect ratio (tan(h/2) = tan(v/2) * aspect).
            float halfV = m_Camera.fieldOfView * 0.5f * Mathf.Deg2Rad;
            float halfH = Mathf.Atan(Mathf.Tan(halfV) * m_Camera.aspect);
            float distance = radius / Mathf.Sin(Mathf.Min(halfV, halfH));

            // Keep the current viewing direction, but avoid looking straight down/up at the target
            // (a pitch beyond ~70 degrees makes orbiting awkward).
            var forward = transform.forward;
            if (Mathf.Abs(Vector3.Dot(forward, Vector3.up)) > 0.94f)
                forward = Quaternion.AngleAxis(35f, transform.right) * Vector3.ProjectOnPlane(transform.up, Vector3.up).normalized;

            m_Pivot = bounds.center;
            m_OrbitDistance = distance;
            var pos = bounds.center - forward.normalized * distance;
            FlyTo(pos, Quaternion.LookRotation(bounds.center - pos, Vector3.up), durationSeconds);
        }

        /// <inheritdoc />
        public void SaveViewpoint(string name)
        {
            if (string.IsNullOrWhiteSpace(name)) return;
            UpsertViewpoint(name.Trim(), transform.position, transform.rotation);
            m_SavedNames.Add(name.Trim());
            PersistViewpoints();
            EventBus.Publish(new ViewpointSaved { name = name.Trim() });
            AppLog.Info("Navigation", $"Saved viewpoint '{name.Trim()}'.");
        }

        /// <inheritdoc />
        public bool GoToViewpoint(string name, float durationSeconds)
        {
            var v = FindViewpoint(name);
            if (v == null) return false;
            FlyTo(v.position, v.rotation, durationSeconds);
            return true;
        }

        // ---------------------------------------------------------------- input handling --------

        private void HandleHotkeys()
        {
            if (NavInput.Pressed(KeyCode.O))
                SetMode(m_Mode == NavigationMode.Fly ? NavigationMode.Orbit : NavigationMode.Fly);

            if (NavInput.Pressed(KeyCode.H) && Services.TryGet<ISplatScene>(out var scene))
                Focus(scene.WorldBounds, config.transitionSeconds);

            if (NavInput.Pressed(KeyCode.F)) FocusLastReferencedObject();

            // Digits: go to viewpoint "1".."9"; with Alt held: save the current pose under that name.
            // (Ctrl+digit is avoided because the Unity Editor uses it for window shortcuts.)
            for (int i = 1; i <= 9; i++)
            {
                if (!NavInput.Pressed(KeyCode.Alpha0 + i)) continue;
                bool alt = Input.GetKey(KeyCode.LeftAlt) || Input.GetKey(KeyCode.RightAlt);
                if (alt) SaveViewpoint(i.ToString());
                else if (!GoToViewpoint(i.ToString(), config.transitionSeconds))
                    AppLog.Info("Navigation", $"No viewpoint '{i}' yet (Alt+{i} saves one).");
            }
        }

        private void FocusLastReferencedObject()
        {
            var id = SessionContext.LastReferencedObjectId;
            if (!string.IsNullOrEmpty(id) && Services.TryGet<IObjectRegistry>(out var reg) && reg.TryResolve(id, out var info))
            {
                Focus(info.WorldAabb, config.transitionSeconds);
                return;
            }
            if (Services.TryGet<ISplatScene>(out var scene)) Focus(scene.WorldBounds, config.transitionSeconds);
        }

        private void UpdateCursorLock()
        {
            // Lock and hide the cursor only while the look button is held, so the mouse can still
            // reach the UI panels the rest of the time.
            if (NavInput.LookPressed()) Cursor.lockState = CursorLockMode.Locked;
            if (!NavInput.LookHeld() && Cursor.lockState == CursorLockMode.Locked) Cursor.lockState = CursorLockMode.None;
        }

        private void UpdateFly(float dt)
        {
            if (NavInput.LookHeld() && Cursor.lockState == CursorLockMode.Locked)
            {
                var d = NavInput.MouseDelta() * config.lookSensitivity;
                m_Yaw += d.x;
                m_Pitch = Mathf.Clamp(m_Pitch - d.y * (config.invertY ? -1f : 1f), -89f, 89f);
                transform.rotation = Quaternion.Euler(m_Pitch, m_Yaw, 0f);
            }

            // Scroll changes speed multiplicatively, so each notch feels the same at any speed.
            float scroll = NavInput.Scroll();
            if (Mathf.Abs(scroll) > 0.01f)
                m_SpeedMultiplier = Mathf.Clamp(m_SpeedMultiplier * Mathf.Pow(1.15f, scroll), 0.02f, 50f);

            var axes = NavInput.MoveAxes();
            if (axes == Vector3.zero) return;

            float speed = BaseSpeed * m_SpeedMultiplier;
            if (NavInput.Fast()) speed *= config.fastMultiplier;
            if (NavInput.Ctrl()) speed *= config.slowMultiplier;

            // W/S and A/D move along the camera's own axes (so you fly where you look); Q/E move
            // along world up so vertical movement stays vertical even when looking down.
            var move = transform.rotation * new Vector3(axes.x, 0f, axes.z) + Vector3.up * axes.y;
            transform.position += move * (speed * dt);
        }

        private void UpdateOrbit()
        {
            if (NavInput.LookHeld() && Cursor.lockState == CursorLockMode.Locked)
            {
                var d = NavInput.MouseDelta() * config.orbitSensitivity;
                m_Yaw += d.x;
                m_Pitch = Mathf.Clamp(m_Pitch - d.y * (config.invertY ? -1f : 1f), -85f, 85f);
            }

            if (NavInput.PanHeld())
            {
                // Pan moves the pivot in the camera's screen plane, proportionally to the distance,
                // so panning feels the same whether zoomed in or out.
                var d = NavInput.MouseDelta();
                m_Pivot -= (transform.right * d.x + transform.up * d.y) * (m_OrbitDistance * config.panSpeed);
            }

            float scroll = NavInput.Scroll();
            if (Mathf.Abs(scroll) > 0.01f)
                m_OrbitDistance = Mathf.Max(0.01f, m_OrbitDistance * (1f - config.zoomStep * Mathf.Sign(scroll) * Mathf.Min(Mathf.Abs(scroll), 3f)));

            var rot = Quaternion.Euler(m_Pitch, m_Yaw, 0f);
            transform.SetPositionAndRotation(m_Pivot - rot * Vector3.forward * m_OrbitDistance, rot);
        }

        private void ChooseOrbitPivot()
        {
            // Prefer the proxy surface in the middle of the screen; otherwise the scene centre
            // projected onto the view ray; otherwise a point a few units in front of the camera.
            var ray = new Ray(transform.position, transform.forward);
            if (Services.TryGet<IProxyGeometry>(out var proxy) && proxy.Raycast(ray, 10000f, out var hit, out _))
            {
                m_Pivot = hit;
            }
            else if (Services.TryGet<ISplatScene>(out var scene))
            {
                var c = scene.WorldBounds.center;
                float along = Mathf.Max(0.1f, Vector3.Dot(c - ray.origin, ray.direction));
                m_Pivot = ray.origin + ray.direction * along;
            }
            else
            {
                m_Pivot = ray.origin + ray.direction * 3f;
            }
            m_OrbitDistance = Vector3.Distance(transform.position, m_Pivot);
            SyncAnglesFromTransform();
        }

        // ---------------------------------------------------------------- transitions -----------

        private void StepTransition(float dt)
        {
            var t = m_Transition.Value;
            t.elapsed += dt;
            float u = Mathf.Clamp01(t.elapsed / Mathf.Max(0.0001f, t.duration));
            // Smoothstep easing (3u^2 - 2u^3): starts and ends with zero velocity, no jerk.
            float e = u * u * (3f - 2f * u);
            transform.SetPositionAndRotation(Vector3.LerpUnclamped(t.fromPos, t.toPos, e), Quaternion.Slerp(t.fromRot, t.toRot, e));
            if (u >= 1f) { m_Transition = null; SyncAnglesFromTransform(); }
            else m_Transition = t;
        }

        private void CancelTransition()
        {
            m_Transition = null;
            SyncAnglesFromTransform();
        }

        private void SyncAnglesFromTransform()
        {
            // eulerAngles returns 0..360; map pitch to -180..180 so the clamp to +-89 works.
            var e = transform.rotation.eulerAngles;
            m_Pitch = e.x > 180f ? e.x - 360f : e.x;
            m_Yaw = e.y;
            if (m_Mode == NavigationMode.Orbit)
                m_Pivot = transform.position + transform.forward * m_OrbitDistance;
        }

        private void OnSplatSceneChanged(SplatSceneChanged evt)
        {
            if (!Services.TryGet<ISplatScene>(out var scene)) return;
            if (scene.IsLoading || (!scene.HasSplat && !scene.UsingPlaceholder)) return; // still loading
            AdaptClipPlanes(scene.WorldBounds);

            // Viewpoints and framing belong to one reconstruction: act only when it changes.
            var key = scene.SourceKey ?? "<unknown>";
            if (key == m_SourceKey) return;
            m_SourceKey = key;
            LoadViewpointsFor(key);
            if (!frameSceneOnLoad) return;
            // Order: a saved "start" viewpoint, then the estimated pose inside the room, then the
            // old framing of the whole scene from outside.
            if (GoToViewpoint("start", 0f)) return;
            if (config.startInsideRoom && scene.TryGetStartPose(out var startPos, out var lookTarget))
            {
                GoToStartPose(startPos, lookTarget);
                return;
            }
            Focus(InterestingBounds(scene), 0f);
        }

        // Places the camera at the start pose, looking horizontally towards the target and tilted
        // down by startPitchDegrees. Only the horizontal direction of the target is used: the
        // target (median of the Gaussians) usually sits low (floor, furniture), and looking
        // straight at it would point the camera at the floor.
        private void GoToStartPose(Vector3 position, Vector3 lookTarget)
        {
            var flat = Vector3.ProjectOnPlane(lookTarget - position, Vector3.up);
            float yaw = flat.sqrMagnitude > 1e-8f ? Mathf.Atan2(flat.x, flat.z) * Mathf.Rad2Deg : transform.eulerAngles.y;
            // Same convention as fly mode: rotation = Euler(pitch, yaw, 0), positive pitch looks down.
            FlyTo(position, Quaternion.Euler(config.startPitchDegrees, yaw, 0f), 0f);
            AppLog.Info("Navigation", "Camera placed at the start pose inside the room (H shows the whole scene).");
        }

        // Clip planes scale with the scene, because reconstruction units are arbitrary.
        // Example: room diagonal 35 units -> far = 350, near = 0.007 (ratio 1:50,000, fine for a
        // 24/32-bit depth buffer). Gaussians beyond the far plane (distant floaters) are clipped,
        // which is desirable.
        private void AdaptClipPlanes(Bounds sceneBounds)
        {
            if (!config.adaptClipPlanes || m_Camera == null) return;
            float diagonal = Mathf.Max(sceneBounds.size.magnitude, 0.01f);
            m_Camera.farClipPlane = Mathf.Max(diagonal * config.farClipSceneMultiple, 1f);
            m_Camera.nearClipPlane = Mathf.Clamp(diagonal * config.nearClipSceneFraction, 0.0005f, 0.1f);
        }

        // The full scene bounds are often dominated by the floor or walls. If the registry knows
        // labeled objects, frame those instead, skipping anything tagged "structure" (floor, walls).
        // For real splats, scene.WorldBounds is already a robust box that ignores floaters.
        private static Bounds InterestingBounds(ISplatScene scene)
        {
            if (Services.TryGet<IObjectRegistry>(out var reg))
            {
                bool any = false;
                var b = new Bounds();
                foreach (var o in reg.All)
                {
                    if (o.tags != null && o.tags.Contains("structure")) continue;
                    if (!any) { b = o.WorldAabb; any = true; }
                    else b.Encapsulate(o.WorldAabb);
                }
                if (any) return b;
            }
            return scene.WorldBounds;
        }

        // ---------------------------------------------------------------- viewpoints ------------

        private ViewpointData FindViewpoint(string name)
        {
            if (string.IsNullOrWhiteSpace(name)) return null;
            foreach (var v in m_Viewpoints)
                if (string.Equals(v.name, name.Trim(), StringComparison.OrdinalIgnoreCase)) return v;
            return null;
        }

        private void UpsertViewpoint(string name, Vector3 position, Quaternion rotation)
        {
            var v = FindViewpoint(name);
            if (v == null) m_Viewpoints.Add(new ViewpointData { name = name, position = position, rotation = rotation });
            else { v.position = position; v.rotation = rotation; }
        }

        // File format (version 2): one set of saved viewpoints per reconstruction key, because
        // positions are only meaningful in the coordinate frame of the reconstruction they were
        // saved in. JsonUtility ignores fields it does not know, so a version-1 file (a single
        // "items" list, no key) reads as empty: those viewpoints cannot be assigned to a file.
        [Serializable]
        private sealed class ViewpointSet
        {
            public string source;
            public List<ViewpointData> items = new();
        }

        [Serializable]
        private sealed class ViewpointFileData
        {
            public int version = 2;
            public List<ViewpointSet> sets = new();
        }

        // Rebuilds the list: config presets, then the viewpoints saved for this reconstruction.
        private void LoadViewpointsFor(string key)
        {
            m_Viewpoints.Clear();
            m_SavedNames.Clear();
            foreach (var v in config.presetViewpoints)
                if (v != null && !string.IsNullOrWhiteSpace(v.name)) UpsertViewpoint(v.name, v.position, v.rotation);
            if (key == null || !config.persistSavedViewpoints) return;

            var set = ReadViewpointFile().sets.Find(x => x != null && x.source == key);
            if (set?.items == null) return;
            foreach (var v in set.items)
            {
                if (v == null || string.IsNullOrWhiteSpace(v.name)) continue;
                UpsertViewpoint(v.name, v.position, v.rotation);
                m_SavedNames.Add(v.name);
            }
            if (m_SavedNames.Count > 0)
                AppLog.Info("Navigation", $"Restored {m_SavedNames.Count} saved viewpoint(s) for this reconstruction: {string.Join(", ", m_SavedNames)}.");
        }

        private void PersistViewpoints()
        {
            if (!config.persistSavedViewpoints) return;
            if (m_SourceKey == null)
            {
                AppLog.Warn("Navigation", "Scene not loaded yet: the viewpoint is kept for this session only.");
                return;
            }
            try
            {
                var data = ReadViewpointFile();
                data.sets.RemoveAll(x => x == null || x.source == m_SourceKey);
                var set = new ViewpointSet { source = m_SourceKey };
                foreach (var v in m_Viewpoints)
                    if (m_SavedNames.Contains(v.name)) set.items.Add(v);
                data.sets.Add(set);
                File.WriteAllText(ViewpointFile, JsonUtility.ToJson(data, true));
            }
            catch (Exception e)
            {
                AppLog.Warn("Navigation", $"Could not save viewpoints: {e.Message}");
            }
        }

        private ViewpointFileData ReadViewpointFile()
        {
            try
            {
                if (File.Exists(ViewpointFile))
                {
                    var data = JsonUtility.FromJson<ViewpointFileData>(File.ReadAllText(ViewpointFile));
                    if (data != null) { data.sets ??= new List<ViewpointSet>(); return data; }
                }
            }
            catch (Exception e)
            {
                AppLog.Warn("Navigation", $"Could not read saved viewpoints: {e.Message}");
            }
            return new ViewpointFileData();
        }
    }
}
