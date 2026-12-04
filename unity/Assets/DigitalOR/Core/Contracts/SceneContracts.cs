// -----------------------------------------------------------------------------------------------
// SceneContracts.cs  (module: Core / Contracts)
//
// What:  The interfaces through which modules use each other's scene features: object registry,
//        scene scale, camera navigation, annotations, measurement, proxy geometry, splat scene
//        and clearance. Each interface is implemented by exactly one module and registered in
//        Services; any other module resolves it with Services.Get<IThing>().
// Why:   Keeping the contracts in Core is what lets modules stay independent: Commands can call
//        IMeasurementService without an assembly reference to DigitalOR.Measurement, and a module
//        can be replaced (e.g. a different renderer behind ISplatScene) without touching callers.
// Extend: add a member to an interface only when a second module needs it; otherwise keep it
//        on the concrete class. For a brand-new capability, add a new interface here (or in its
//        own file in this folder) and register the implementation in Services.
//
// Units: every Vector3 / float distance in these contracts is in SCENE UNITS (arbitrary SfM units)
//        unless the member name says Meters. Convert only through ISceneScale.
// -----------------------------------------------------------------------------------------------
using System.Collections.Generic;
using UnityEngine;

namespace DigitalOR.Core
{
    /// <summary>Authoritative list of named scene objects (implemented by the Registry module).</summary>
    public interface IObjectRegistry
    {
        /// <summary>All objects currently known, in insertion order. Do not mutate the returned records.</summary>
        IReadOnlyList<SceneObjectInfo> All { get; }

        /// <summary>Finds an object by id, display name or alias (see <see cref="SceneObjectInfo.Matches"/>).</summary>
        /// <param name="nameOrAlias">The name to look up.</param>
        /// <param name="info">The matching record, or null.</param>
        /// <returns>True when found.</returns>
        bool TryResolve(string nameOrAlias, out SceneObjectInfo info);

        /// <summary>Adds a new object or replaces the one with the same id. Publishes <see cref="RegistryChanged"/>.</summary>
        /// <param name="info">The record to store (copied).</param>
        void Upsert(SceneObjectInfo info);

        /// <summary>Removes the object with this id.</summary>
        /// <param name="id">Object id.</param>
        /// <returns>True when something was removed.</returns>
        bool Remove(string id);

        /// <summary>Removes every object.</summary>
        void Clear();

        /// <summary>
        /// Parses a registry JSON document (see docs/ARCHITECTURE.md for the format) and upserts
        /// every object in it. Never throws on bad input.
        /// </summary>
        /// <param name="json">The JSON text.</param>
        /// <param name="source">Label stored in each record's <see cref="SceneObjectInfo.source"/>.</param>
        /// <param name="replaceAll">When true, objects not in the document are removed first.</param>
        /// <param name="error">Human-readable reason when parsing fails.</param>
        /// <returns>True on success.</returns>
        bool TryLoadJson(string json, string source, bool replaceAll, out string error);

        /// <summary>Serializes the current registry to the same JSON format TryLoadJson reads.</summary>
        /// <returns>JSON text.</returns>
        string ToJson();
    }

    /// <summary>
    /// The single conversion point between scene units and meters (implemented by the Measurement module).
    /// SfM reconstructions have arbitrary units, so nothing may show meters without going through this.
    /// </summary>
    public interface ISceneScale
    {
        /// <summary>How many real-world meters one scene unit represents. Meaningless until <see cref="IsCalibrated"/>.</summary>
        float MetersPerUnit { get; }

        /// <summary>True once the factor came from a real reference (two points with a known distance, or an explicit value).</summary>
        bool IsCalibrated { get; }

        /// <summary>Free text describing where the factor came from (e.g. "table length 2.05 m").</summary>
        string ReferenceDescription { get; }

        /// <summary>Converts a scene-unit length to meters. Only meaningful when <see cref="IsCalibrated"/>.</summary>
        /// <param name="sceneUnits">Length in scene units.</param>
        /// <returns>Length in meters.</returns>
        float ToMeters(float sceneUnits);

        /// <summary>Converts meters to scene units (e.g. to place something 0.5 m away).</summary>
        /// <param name="meters">Length in meters.</param>
        /// <returns>Length in scene units.</returns>
        float ToSceneUnits(float meters);

        /// <summary>Sets the factor directly (e.g. from a calibration done in Python).</summary>
        /// <param name="metersPerUnit">Meters per scene unit; must be positive and finite.</param>
        /// <param name="description">Where the value comes from.</param>
        /// <param name="error">Reason when the value is rejected.</param>
        /// <returns>True when accepted.</returns>
        bool TrySetMetersPerUnit(float metersPerUnit, string description, out string error);

        /// <summary>Computes the factor from two points whose real distance is known: factor = knownMeters / |b - a|.</summary>
        /// <param name="a">First reference point (scene units, world space).</param>
        /// <param name="b">Second reference point.</param>
        /// <param name="knownMeters">The real distance between them, in meters.</param>
        /// <param name="description">Where the reference comes from.</param>
        /// <param name="error">Reason when rejected (points too close, non-positive distance...).</param>
        /// <returns>True when accepted.</returns>
        bool TryCalibrate(Vector3 a, Vector3 b, float knownMeters, string description, out string error);

        /// <summary>Forgets the calibration: distances are shown in scene units again until a new reference is given.</summary>
        void ResetCalibration();

        /// <summary>
        /// Formats a scene-unit length for display: meters when calibrated, otherwise scene units
        /// with an explicit "uncalibrated" marker. Use this for every distance shown to a person.
        /// </summary>
        /// <param name="sceneUnits">Length in scene units.</param>
        /// <returns>Display string, e.g. "1.27 m" or "0.418 units (scale not set)".</returns>
        string FormatDistance(float sceneUnits);
    }

    /// <summary>Camera control modes.</summary>
    public enum NavigationMode
    {
        /// <summary>Free-fly: WASD + mouse look.</summary>
        Fly,
        /// <summary>Orbit around a pivot point.</summary>
        Orbit,
    }

    /// <summary>Camera navigation (implemented by the Navigation module).</summary>
    public interface ICameraNavigator
    {
        /// <summary>The camera being driven.</summary>
        Camera Camera { get; }

        /// <summary>Current control mode.</summary>
        NavigationMode Mode { get; }

        /// <summary>Switches between fly and orbit mode.</summary>
        /// <param name="mode">The new mode.</param>
        void SetMode(NavigationMode mode);

        /// <summary>Smoothly moves the camera to a pose.</summary>
        /// <param name="position">Target position (world, scene units).</param>
        /// <param name="rotation">Target orientation.</param>
        /// <param name="durationSeconds">Transition time; 0 jumps immediately.</param>
        void FlyTo(Vector3 position, Quaternion rotation, float durationSeconds);

        /// <summary>Smoothly turns the camera (without moving it) to face a point.</summary>
        /// <param name="target">Point to look at.</param>
        /// <param name="durationSeconds">Transition time.</param>
        void LookAt(Vector3 target, float durationSeconds);

        /// <summary>Moves the camera so that <paramref name="bounds"/> fills the view, and sets the orbit pivot to its centre.</summary>
        /// <param name="bounds">World-space box to frame.</param>
        /// <param name="durationSeconds">Transition time.</param>
        void Focus(Bounds bounds, float durationSeconds);

        /// <summary>Stores the current camera pose under a name (overwrites an existing one).</summary>
        /// <param name="name">Viewpoint name.</param>
        void SaveViewpoint(string name);

        /// <summary>Flies to a saved viewpoint.</summary>
        /// <param name="name">Viewpoint name (case-insensitive).</param>
        /// <param name="durationSeconds">Transition time.</param>
        /// <returns>False when no such viewpoint exists.</returns>
        bool GoToViewpoint(string name, float durationSeconds);

        /// <summary>Names of all saved viewpoints.</summary>
        IReadOnlyList<string> ViewpointNames { get; }
    }

    /// <summary>Visual annotations drawn on top of the scene (implemented by the Measurement module).</summary>
    public interface IAnnotationService
    {
        /// <summary>Draws (or replaces) an oriented wire box with an optional label.</summary>
        /// <param name="key">Unique key; reusing a key replaces that annotation.</param>
        /// <param name="center">Box centre.</param>
        /// <param name="size">Full box edge lengths.</param>
        /// <param name="rotation">Box orientation.</param>
        /// <param name="color">Line color.</param>
        /// <param name="label">Text shown at the box, or null.</param>
        void DrawBox(string key, Vector3 center, Vector3 size, Quaternion rotation, Color color, string label);

        /// <summary>Draws (or replaces) a line segment with an optional label at its midpoint.</summary>
        /// <param name="key">Unique key.</param>
        /// <param name="a">Start point.</param>
        /// <param name="b">End point.</param>
        /// <param name="color">Line color.</param>
        /// <param name="label">Text at the midpoint, or null.</param>
        void DrawLine(string key, Vector3 a, Vector3 b, Color color, string label);

        /// <summary>Draws (or replaces) a small cross marker at a point.</summary>
        /// <param name="key">Unique key.</param>
        /// <param name="point">Marker position.</param>
        /// <param name="color">Marker color.</param>
        /// <param name="label">Text next to the marker, or null.</param>
        void DrawMarker(string key, Vector3 point, Color color, string label);

        /// <summary>Removes one annotation.</summary>
        /// <param name="key">The key used when drawing it.</param>
        void Remove(string key);

        /// <summary>Removes every annotation whose key starts with <paramref name="prefix"/>.</summary>
        /// <param name="prefix">Key prefix, e.g. "clearance/".</param>
        void RemoveByPrefix(string prefix);

        /// <summary>Removes all annotations. Publishes <see cref="AnnotationsCleared"/>.</summary>
        void ClearAll();
    }

    /// <summary>Result of one distance measurement.</summary>
    public struct MeasurementResult
    {
        /// <summary>Closest point on the first item (world, scene units).</summary>
        public Vector3 pointA;
        /// <summary>Closest point on the second item.</summary>
        public Vector3 pointB;
        /// <summary>Distance in scene units.</summary>
        public float sceneUnits;
        /// <summary>True when the scale is calibrated and <see cref="meters"/> is valid.</summary>
        public bool metersValid;
        /// <summary>Distance in meters; NaN when the scale is not calibrated.</summary>
        public float meters;
        /// <summary>Display string produced by <see cref="ISceneScale.FormatDistance"/>.</summary>
        public string display;
        /// <summary>How the distance was computed: "points", "proxy-collider", "bounding-box".</summary>
        public string method;
    }

    /// <summary>Distance queries (implemented by the Measurement module).</summary>
    public interface IMeasurementService
    {
        /// <summary>Straight-line distance between two points.</summary>
        /// <param name="a">First point.</param>
        /// <param name="b">Second point.</param>
        /// <returns>The measurement.</returns>
        MeasurementResult MeasurePoints(Vector3 a, Vector3 b);

        /// <summary>
        /// Shortest distance between two registry objects: proxy colliders when both have them,
        /// otherwise their oriented bounding boxes (approximate).
        /// </summary>
        /// <param name="fromId">First object (id, name or alias).</param>
        /// <param name="toId">Second object.</param>
        /// <param name="result">The measurement.</param>
        /// <param name="error">Reason on failure (unknown object...).</param>
        /// <returns>True on success.</returns>
        bool TryMeasureObjects(string fromId, string toId, out MeasurementResult result, out string error);

        /// <summary>
        /// Distance from an object to the nearest surface that does not belong to it: proxy colliders
        /// when present, otherwise the boxes of the other registry objects. Objects with an ignored
        /// tag (MeasurementConfig, default "structure", i.e. floor and walls) are skipped, because
        /// "the robot touches the floor" is true but not useful.
        /// </summary>
        /// <param name="objectId">The object (id, name or alias).</param>
        /// <param name="result">The measurement; pointB is the nearest foreign surface point.</param>
        /// <param name="nearestObjectId">Id of the object owning that surface, or null for unlabeled geometry.</param>
        /// <param name="error">Reason on failure (unknown object, nothing else in the scene...).</param>
        /// <returns>True on success.</returns>
        bool TryMeasureToNearestSurface(string objectId, out MeasurementResult result, out string nearestObjectId, out string error);
    }

    /// <summary>Ways to create proxy collision geometry.</summary>
    public enum ProxyBuildMode
    {
        /// <summary>One box collider per registry object.</summary>
        RegistryBoxes,
        /// <summary>Voxel grid of box colliders from the splat point cloud (.ply x/y/z).</summary>
        VoxelsFromPointCloud,
        /// <summary>Import an OBJ mesh produced offline (e.g. Python + Open3D) as a mesh collider.</summary>
        ImportedMesh,
    }

    /// <summary>Parameters for building proxy geometry.</summary>
    public struct ProxyBuildRequest
    {
        /// <summary>What to build.</summary>
        public ProxyBuildMode mode;
        /// <summary>Voxel edge length in scene units (VoxelsFromPointCloud). 0 = use config default.</summary>
        public float voxelSize;
        /// <summary>File path (ImportedMesh, or an explicit point cloud for VoxelsFromPointCloud).</summary>
        public string path;
        /// <summary>When true, existing proxies are removed first.</summary>
        public bool replaceExisting;
    }

    /// <summary>Invisible collision layer, separate from rendering (implemented by the Proxy module).</summary>
    public interface IProxyGeometry
    {
        /// <summary>Number of proxy colliders currently present.</summary>
        int ColliderCount { get; }

        /// <summary>Whether proxies are drawn (debug wireframe) instead of invisible.</summary>
        bool DebugVisible { get; set; }

        /// <summary>Builds proxy geometry. Never throws; failures are described in <paramref name="message"/>.</summary>
        /// <param name="request">What to build.</param>
        /// <param name="message">Summary or error text.</param>
        /// <returns>True on success.</returns>
        bool TryBuild(ProxyBuildRequest request, out string message);

        /// <summary>Removes all proxy colliders.</summary>
        void ClearAll();

        /// <summary>Raycast against proxy colliders only.</summary>
        /// <param name="ray">World-space ray.</param>
        /// <param name="maxDistance">Maximum distance (scene units).</param>
        /// <param name="point">Hit point.</param>
        /// <param name="objectId">Registry id of the hit proxy, or null for unlabeled geometry.</param>
        /// <returns>True on hit.</returns>
        bool Raycast(Ray ray, float maxDistance, out Vector3 point, out string objectId);

        /// <summary>True when at least one proxy collider is tagged with this object id.</summary>
        /// <param name="objectId">Registry object id.</param>
        /// <returns>Whether the object has proxy geometry.</returns>
        bool HasProxyFor(string objectId);

        /// <summary>Closest point to <paramref name="point"/> on the proxies of one object.</summary>
        /// <param name="objectId">Registry object id.</param>
        /// <param name="point">Query point.</param>
        /// <param name="closest">Closest surface point.</param>
        /// <returns>False when the object has no proxy.</returns>
        bool TryClosestPointOnObject(string objectId, Vector3 point, out Vector3 closest);

        /// <summary>
        /// Closest pair of points between the proxies of object A and the proxies NOT belonging to
        /// A that pass <paramref name="includeOther"/>.
        /// </summary>
        /// <param name="objectId">The object whose surroundings are queried.</param>
        /// <param name="includeOther">
        /// Filter on the other proxy's object id (null id = unlabeled geometry such as voxels).
        /// Return true to consider it. Null = consider every proxy not belonging to A.
        /// </param>
        /// <param name="onA">Closest point on A.</param>
        /// <param name="onOther">Closest point on the other geometry.</param>
        /// <param name="otherObjectId">Id of the other geometry's object, or null when unlabeled.</param>
        /// <returns>False when A or the other side has no proxies.</returns>
        bool TryClosestPair(string objectId, System.Func<string, bool> includeOther, out Vector3 onA, out Vector3 onOther, out string otherObjectId);
    }

    /// <summary>The rendered reconstruction (implemented by the Splat module).</summary>
    public interface ISplatScene
    {
        /// <summary>Transform that parents the splat (move/rotate/scale the reconstruction here).</summary>
        Transform Root { get; }

        /// <summary>
        /// Transform whose LOCAL space is the reconstruction's own frame (the coordinates written in
        /// the .ply / by the Python pipeline). Use TransformPoint on it to convert pipeline
        /// coordinates (e.g. a robot box from segmentation) into Unity world space. It includes the
        /// axis correction (Y-down to Y-up flip, optional mirror, offset).
        /// </summary>
        Transform ReconstructionFrame { get; }

        /// <summary>True when a splat finished loading and is rendering.</summary>
        bool HasSplat { get; }

        /// <summary>True while a file is being loaded.</summary>
        bool IsLoading { get; }

        /// <summary>Last load error, or null.</summary>
        string LoadError { get; }

        /// <summary>True when the placeholder OR geometry is shown instead of a splat.</summary>
        bool UsingPlaceholder { get; }

        /// <summary>Path of the current splat file as configured (may be relative to StreamingAssets).</summary>
        string SourcePath { get; }

        /// <summary>Absolute path of the current file when it is a local file, else null.</summary>
        string ResolvedLocalPath { get; }

        /// <summary>
        /// Identifies the exact reconstruction on screen, for anything stored per reconstruction
        /// (scale calibration, viewpoints). Local files: full path + file size + modification time,
        /// so a file replaced under the same name (e.g. a retrained splat) gets a NEW key and old
        /// calibrations are not applied to it. "&lt;placeholder&gt;" for the placeholder room; the URL
        /// for remote files; null while loading.
        /// </summary>
        string SourceKey { get; }

        /// <summary>Number of Gaussians, 0 when none.</summary>
        int SplatCount { get; }

        /// <summary>
        /// World-space extent of the scene for framing, overview and speed. For a loaded .ply this is
        /// a robust box (a percentile range of the splat positions, see SplatConfig), because floaters
        /// make the raw box far too large. Otherwise it equals <see cref="RawWorldBounds"/>.
        /// </summary>
        Bounds WorldBounds { get; }

        /// <summary>World-space min/max box of every splat (or of the placeholder), floaters included.</summary>
        Bounds RawWorldBounds { get; }

        /// <summary>
        /// True when points on the splat itself can be picked with <see cref="TryPickSplat"/>. The
        /// pick data is read in the background after a local .ply has loaded (not for .spz or URLs).
        /// </summary>
        bool CanPickSplats { get; }

        /// <summary>
        /// Picks the visible surface of the reconstruction along a world-space ray: the depth where
        /// the Gaussians crossed by the ray become half opaque (as the renderer composites them). If
        /// the exact pixel has a gap, rays up to tolerancePixels around it are tried and the nearest
        /// hit wins. Approximate on blurry parts of the splat.
        /// </summary>
        /// <param name="worldRay">Ray in world space (e.g. Camera.ScreenPointToRay).</param>
        /// <param name="pixelAngleRadians">Angle covered by one screen pixel (see PointPicker.PixelAngle).</param>
        /// <param name="tolerancePixels">Retry radius around the pixel, in pixels (0 = exact pixel only).</param>
        /// <param name="worldPoint">The picked point, world space.</param>
        /// <param name="message">Why nothing was picked (or diagnostics on success).</param>
        /// <returns>True when a point was picked.</returns>
        bool TryPickSplat(Ray worldRay, float pixelAngleRadians, float tolerancePixels, out Vector3 worldPoint, out string message);

        /// <summary>
        /// A camera start pose inside the room, estimated after a local .ply loads: the
        /// reconstruction's origin when it lies in free space (where the training video was
        /// filmed), otherwise the freest point near the middle of the room.
        /// </summary>
        /// <param name="worldPosition">Camera position, world space.</param>
        /// <param name="worldLookTarget">Point to look towards (where most of the scene is), world space.</param>
        /// <returns>False when no estimate exists (placeholder, .spz, URL, disabled or failed).</returns>
        bool TryGetStartPose(out Vector3 worldPosition, out Vector3 worldLookTarget);

        /// <summary>Starts loading a .ply / .spz file; empty path shows the placeholder.</summary>
        /// <param name="path">Absolute path, path relative to StreamingAssets, or URL.</param>
        void Load(string path);
    }

    /// <summary>
    /// Runtime cleaning of the loaded reconstruction (implemented by the Splat module): hide the
    /// nearly transparent Gaussians (the haze) below an opacity threshold chosen per file. The
    /// source file is never changed; a filtered copy is rendered instead. The source stays the
    /// reference, so orientation, start pose, viewpoints and scale are unaffected.
    /// </summary>
    public interface ISplatCleaning
    {
        /// <summary>True when a local .ply is shown and its opacities have been read (preview counts work).</summary>
        bool Available { get; }

        /// <summary>Number of Gaussians in the source file (0 when not available).</summary>
        int TotalCount { get; }

        /// <summary>Threshold of what is rendered now (0 = the unfiltered source file).</summary>
        float MinOpacity { get; }

        /// <summary>True while a filtered copy is written or loaded.</summary>
        bool IsApplying { get; }

        /// <summary>How many Gaussians a threshold would keep (instant, for previews).</summary>
        /// <param name="minOpacity">Opacity threshold, 0..1.</param>
        /// <returns>Kept count, or 0 when not available.</returns>
        int CountKept(float minOpacity);

        /// <summary>
        /// Renders the source without the Gaussians below <paramref name="minOpacity"/> (0 = show
        /// the source unfiltered). Asynchronous: writes a filtered copy, then reloads the renderer.
        /// The threshold is remembered for this reconstruction (SourceKey).
        /// </summary>
        /// <param name="minOpacity">Opacity threshold, 0..1.</param>
        /// <param name="message">What happens, or why it cannot start.</param>
        /// <returns>False when it cannot start (nothing loaded, busy, not a local .ply).</returns>
        bool TryApply(float minOpacity, out string message);
    }

    /// <summary>One segmented object of a highlight set (see <see cref="ISceneHighlights"/>).</summary>
    public readonly struct HighlightInfo
    {
        /// <summary>Object id (also its id in the object registry), e.g. "robot_arm".</summary>
        public readonly string Id;
        /// <summary>Name shown in the UI.</summary>
        public readonly string DisplayName;
        /// <summary>The text prompt the object was segmented with.</summary>
        public readonly string Prompt;
        /// <summary>Highlight colour.</summary>
        public readonly Color Color;
        /// <summary>Number of Gaussians that belong to the object.</summary>
        public readonly int Count;
        /// <summary>Whether the object is painted in its colour now (requested state).</summary>
        public readonly bool Enabled;

        /// <summary>Creates a record.</summary>
        public HighlightInfo(string id, string displayName, string prompt, Color color, int count, bool enabled)
        {
            Id = id; DisplayName = displayName; Prompt = prompt; Color = color; Count = count; Enabled = enabled;
        }
    }

    /// <summary>
    /// Highlights of segmented objects (implemented by the Splat module): the Python segmentation
    /// (digital-or/src/segmentation, SAM 3) labels which Gaussians belong to an object; this paints
    /// them in a colour in the rendered copy (together with the opacity threshold) and registers
    /// each object, with its box, in the object registry. The labels are tied to one exact .ply
    /// (SHA-256): for any other file nothing is highlighted.
    /// </summary>
    public interface ISceneHighlights
    {
        /// <summary>True when a highlight set matching the loaded .ply has been read.</summary>
        bool Available { get; }

        /// <summary>Why no highlight set is available (null when available or none configured).</summary>
        string Status { get; }

        /// <summary>The objects of the set, in manifest order (later objects win where labels overlap).</summary>
        IReadOnlyList<HighlightInfo> Objects { get; }

        /// <summary>Paints (or stops painting) one object; the renderer reloads the copy.</summary>
        /// <param name="idOrName">Object id, display name or prompt; "all" for every object.</param>
        /// <param name="enabled">Paint it or not.</param>
        /// <param name="message">What happens, or why not.</param>
        /// <returns>False when the object is unknown or no set is available.</returns>
        bool SetEnabled(string idOrName, bool enabled, out string message);

        /// <summary>
        /// Paints (or stops painting) several objects at once, with a single renderer reload
        /// (calling SetEnabled per object would reload once per object).
        /// </summary>
        /// <param name="idsOrNames">Object ids, display names or prompts; unknown ones are reported, the rest still switch.</param>
        /// <param name="enabled">Paint them or not.</param>
        /// <param name="message">What happens, or which objects are unknown.</param>
        /// <returns>False when no set is available or none of the objects is known.</returns>
        bool SetEnabled(IReadOnlyList<string> idsOrNames, bool enabled, out string message);

        /// <summary>
        /// World-space centres and radii (largest axis, world units) of one object's visible
        /// Gaussians (opacity >= 0.1), for overlays and measurements that must not wait for a
        /// renderer reload. Read once on a worker after the set loads; false (with a message) until
        /// then. The arrays are cached: do not modify them.
        /// </summary>
        /// <param name="idOrName">Object id, display name or prompt.</param>
        /// <param name="centres">World positions of the Gaussian centres.</param>
        /// <param name="radii">World radius of each Gaussian (exp of its largest log scale, times the splat scale).</param>
        /// <param name="color">The object's highlight colour.</param>
        /// <param name="message">Why not (unknown object, still reading, no set).</param>
        /// <returns>True when the points are available.</returns>
        bool TryGetObjectPoints(string idOrName, out Vector3[] centres, out float[] radii, out Color color, out string message);
    }

    /// <summary>
    /// Room barriers fitted by clicking (implemented by the Splat module): each wall, the floor or
    /// the ceiling becomes a plane, fitted with RANSAC to the Gaussians around the clicked point.
    /// Gaussians on or outside a barrier (closer than the barrier thickness, or beyond it) are
    /// removed from what is rendered and picked; everything inside the room stays. Each barrier
    /// is drawn as a surface that fills the holes. Saved per reconstruction (SourceKey).
    /// Barriers are infinite planes, so this suits rooms without inner corners (box-like rooms).
    /// </summary>
    public interface ISceneWalls
    {
        /// <summary>True when a local .ply is shown and its Gaussians have been read for fitting.</summary>
        bool Ready { get; }

        /// <summary>
        /// Master switch. Off = the "safe spot": no barrier cut, no surfaces, no barrier picking, so
        /// only the opacity threshold applies (as before barriers existed). Fitted barriers stay
        /// saved and come back when switched on. Remembered across sessions.
        /// </summary>
        bool Enabled { get; set; }

        /// <summary>Number of barriers.</summary>
        int Count { get; }

        /// <summary>Barrier thickness as a fraction of the room diagonal (Gaussians closer to a barrier than this are removed).</summary>
        float BarrierFraction { get; }

        /// <summary>Draw the barrier surfaces (the cut is applied either way).</summary>
        bool SurfacesVisible { get; set; }

        /// <summary>Opacity of the barrier surfaces, 0..1.</summary>
        float SurfaceAlpha { get; set; }

        /// <summary>Fits a barrier to the Gaussians around a clicked point.</summary>
        /// <param name="worldPoint">Clicked point on the wall/floor/ceiling, world space.</param>
        /// <param name="worldViewer">Camera position (must be inside the room): decides which side is "inside".</param>
        /// <param name="message">Result or why it failed.</param>
        /// <returns>True when a barrier was added (or replaced a near-identical one).</returns>
        bool TryAddWallAt(Vector3 worldPoint, Vector3 worldViewer, out string message);

        /// <summary>Removes the most recently added barrier.</summary>
        /// <param name="message">Result.</param>
        /// <returns>False when there is none.</returns>
        bool RemoveLast(out string message);

        /// <summary>Removes all barriers of this reconstruction.</summary>
        void Clear();

        /// <summary>Sets the barrier thickness (fraction of the room diagonal) and re-applies the cut.</summary>
        /// <param name="fraction">0..0.1.</param>
        /// <param name="message">Result.</param>
        /// <returns>False when not ready.</returns>
        bool SetBarrierFraction(float fraction, out string message);
    }

    /// <summary>One line of a clearance report.</summary>
    public struct ClearanceEntry
    {
        /// <summary>The other object's id.</summary>
        public string otherId;
        /// <summary>The measurement between the source object and that object.</summary>
        public MeasurementResult measurement;
    }

    /// <summary>Clearance visualization (stub implemented in the Stubs module).</summary>
    public interface IClearanceVisualizer
    {
        /// <summary>Computes and shows the clearance from one object to others.</summary>
        /// <param name="fromId">Source object (usually "robot").</param>
        /// <param name="againstIds">Other objects; null or empty = every other registry object.</param>
        /// <param name="entries">One entry per other object, sorted by distance (closest first).</param>
        /// <param name="error">Reason on failure.</param>
        /// <returns>True on success.</returns>
        bool TryShowClearance(string fromId, IReadOnlyList<string> againstIds, out List<ClearanceEntry> entries, out string error);

        /// <summary>Hides the clearance display.</summary>
        void Hide();
    }
}
