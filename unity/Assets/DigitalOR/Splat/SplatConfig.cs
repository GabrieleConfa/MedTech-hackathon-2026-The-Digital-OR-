// -----------------------------------------------------------------------------------------------
// SplatConfig.cs  (module: Splat)
//
// What:  ScriptableObject holding everything about which reconstruction to show and how to place
//        it: file path, axis correction, placeholder settings, renderer quality knobs.
// Why:   Configuration lives in assets, not in code or scene objects, so switching from the
//        placeholder to the real OR splat is a one-field change (or one command) and different
//        captures can have different config assets.
// How it connects: referenced by SplatSceneHost. Nothing else reads it.
// Extend: add fields here and read them in SplatSceneHost / the backend.
//
// Coordinate frames (read this before touching the axis settings):
//  * 3DGS training (COLMAP/gsplat) uses the OpenCV camera convention: +X right, +Y DOWN,
//    +Z forward, and the world frame inherits whatever orientation COLMAP chose (often Y down).
//  * Unity is left-handed with +Y UP.
//  * The splat package (v2.0.0) copies PLY positions into Unity unchanged. Verified in Step 0:
//    the package's sample appears upside down without correction, and the package's own example
//    scenes rotate their splat objects by about 180 degrees around X. Rotating 180 degrees around
//    X maps (x, y, z) -> (x, -y, -z): Y-down becomes Y-up.
//  * Reconstructions differ: on real data one file was already Y-up, the next needed different
//    handling. orientationMode = Auto therefore decides from the room itself (SplatOrientation)
//    whether the file is up or down along the hint axis (Y), and flips it 180 degrees if needed.
//    By default it changes nothing else: no levelling, no turning. autoLevelAndAlignWalls also
//    removes the tilt (9-15 degrees on the files seen so far) and lines the walls up with the
//    axes. The manual flags are used in Manual mode, and as the fallback while (or if) the
//    estimate is not available.
//  * A rotation cannot fix a handedness (mirror) difference. 3DGS files are right-handed and the
//    package copies positions unchanged into left-handed Unity, so without a mirror the room is
//    shown left/right mirrored. Verified 2026-12-04 on data/raw/sala: a Unity render from a real
//    COLMAP pose matches the real frame (SIEMENS text readable) only with mirrorX = true; the
//    renderer handles the negative X scale correctly. Hence mirrorX defaults to true.
// -----------------------------------------------------------------------------------------------
using UnityEngine;

namespace DigitalOR.Splat
{
    /// <summary>
    /// Configuration of the reconstruction shown by <see cref="SplatSceneHost"/>.
    /// </summary>
    [CreateAssetMenu(menuName = "Digital OR/Splat Config", fileName = "SplatConfig")]
    public sealed class SplatConfig : ScriptableObject
    {
        /// <summary>
        /// Path of the .ply/.spz file: absolute, relative to StreamingAssets, or a URL.
        /// Empty = show the placeholder operating room.
        /// </summary>
        [Header("Source")]
        [Tooltip("Absolute path, path relative to Assets/StreamingAssets, or URL. Empty = placeholder scene.")]
        public string sourcePath = "";

        /// <summary>How the reconstruction is turned upright.</summary>
        public enum OrientationMode
        {
            /// <summary>Estimate up and the wall directions from the .ply (levels the floor too).</summary>
            Auto,
            /// <summary>Use flipYDown and extraRotationEuler only.</summary>
            Manual,
        }

        /// <summary>
        /// Auto: after a .ply loads, decide from the room whether the file is up or down along the
        /// hint axis (most splats lie near the floor) and flip it 180 degrees if it is upside down.
        /// Falls back to the manual flags for .spz/URLs or if it fails.
        /// </summary>
        [Header("Orientation (see file header)")]
        [Tooltip("Auto: detect whether the .ply is upside down and flip it. Manual: use flipYDown + extraRotationEuler.")]
        public OrientationMode orientationMode = OrientationMode.Auto;

        /// <summary>File axis that is roughly vertical; Auto only uses it to choose among the room's three main directions.</summary>
        [Tooltip("Roughly vertical file axis (Auto mode). Y for most 3DGS exports.")]
        public UpAxisHint autoUpHint = UpAxisHint.Y;

        /// <summary>
        /// Auto mode only. Off: only the up/down flip along the hint axis. On: additionally level
        /// the floor (remove the tilt) and turn the walls to line up with the world axes.
        /// </summary>
        [Tooltip("Auto mode: also level the floor and align the walls with the axes (rotates the scene). Off = only flip up/down.")]
        public bool autoLevelAndAlignWalls = false;

        /// <summary>Gaussians read for the orientation estimate (evenly spaced over the file).</summary>
        public int orientationMaxSamples = 1_000_000;

        /// <summary>Manual mode (and fallback): rotate 180 degrees around X, COLMAP Y-down -> Unity Y-up.</summary>
        [Header("Manual axis correction (Manual mode, or fallback)")]
        [Tooltip("Rotate 180 degrees around X: COLMAP/3DGS Y-down -> Unity Y-up.")]
        public bool flipYDown = true;

        /// <summary>Mirror the splat along X: converts the right-handed .ply to left-handed Unity (verified, keep on).</summary>
        [Tooltip("Scale X by -1. Needed for right-handed 3DGS files (all COLMAP/gsplat exports); off shows the room mirrored.")]
        public bool mirrorX = true;

        /// <summary>Extra rotation applied after the axis correction (also in Auto mode), e.g. to turn the room (degrees).</summary>
        [Tooltip("Extra Euler rotation (degrees) after the axis correction (Auto or Manual), e.g. to face another wall.")]
        public Vector3 extraRotationEuler = Vector3.zero;

        /// <summary>Translation of the splat root (scene units), e.g. to put the floor at y = 0.</summary>
        [Tooltip("Offset of the splat root in scene units.")]
        public Vector3 positionOffset = Vector3.zero;

        /// <summary>Visual-only splat size multiplier passed to the renderer (does not change geometry or scale).</summary>
        [Header("Renderer")]
        [Range(0.1f, 2f)] public float splatScale = 1f;

        /// <summary>Opacity multiplier passed to the renderer.</summary>
        [Range(0.05f, 2f)] public float opacityScale = 1f;

        /// <summary>Spherical-harmonics order used for view-dependent color (0 = flat color, faster).</summary>
        [Range(0, 3)] public int shOrder = 3;

        /// <summary>
        /// After a .ply loads, read its positions and use a percentile box as the scene bounds
        /// (camera framing, overview, fly speed). Raw min/max bounds are dominated by floaters.
        /// </summary>
        [Header("Scene bounds")]
        public bool useRobustBounds = true;

        /// <summary>Lower percentile per axis for the robust bounds (0 = minimum).</summary>
        [Range(0f, 25f)] public float boundsLowerPercentile = 2f;

        /// <summary>Upper percentile per axis for the robust bounds (100 = maximum).</summary>
        [Range(75f, 100f)] public float boundsUpperPercentile = 98f;

        /// <summary>At most this many positions are read for the statistics (evenly spaced over the file).</summary>
        public int boundsMaxSamples = 2_000_000;

        /// <summary>
        /// After a .ply loads, estimate a camera start pose inside the room (SplatStartPose): the
        /// reconstruction's origin if it is in free space, otherwise the freest central point.
        /// CameraNavigator uses it when NavigationConfig.startInsideRoom is on.
        /// </summary>
        [Header("Start pose (camera inside the room)")]
        public bool computeStartPose = true;

        /// <summary>Required free radius around the start point, as a fraction of the robust box diagonal (0.03 = about 0.6 units in a 19-unit room).</summary>
        [Range(0f, 0.2f)] public float startMinClearanceFraction = 0.03f;

        /// <summary>Gaussians below this opacity count as empty space for the start pose (the haze must not block it).</summary>
        [Range(0f, 1f)] public float startMinOpacity = 0.05f;

        /// <summary>At most this many Gaussians are read for the start pose (evenly spaced over the file).</summary>
        public int startMaxSamples = 500_000;

        /// <summary>
        /// Allow tuning an opacity threshold at runtime (F2 panel, set_min_opacity command): the
        /// renderer then shows a filtered copy of the .ply (SplatCleaning). The source file is never changed.
        /// </summary>
        [Header("Runtime cleaning (opacity threshold per file)")]
        public bool enableRuntimeCleaning = true;

        /// <summary>Remember the threshold per reconstruction (SourceKey) and re-apply it on the next load.</summary>
        public bool persistCleaningPerSource = true;

        /// <summary>
        /// Highlight set from the Python segmentation (digital-or/src/segmentation/export_highlights.py):
        /// the folder with highlights.json (or the json itself), absolute or relative to StreamingAssets.
        /// Empty = no highlights. It only applies to the exact .ply it was made for (SHA-256 checked).
        /// </summary>
        [Header("Highlights (segmented objects)")]
        public string highlightManifestPath = "";

        /// <summary>Add each highlighted object to the object registry (box from its Gaussians), so commands can name it.</summary>
        public bool registerHighlightObjects = true;

        /// <summary>
        /// Room barriers (SplatWalls): P mode + click on a wall/floor/ceiling fits a plane with RANSAC;
        /// Gaussians on or outside a barrier are cut, the barrier is drawn as a surface.
        /// Off (default) = threshold-only viewer: no barrier cut, no surfaces, no P mode, no F2 barrier
        /// section. Saved barriers stay on disk and come back when this is switched on again.
        /// </summary>
        [Header("Room barriers (walls, floor, ceiling)")]
        public bool enableWalls = false;

        /// <summary>Remember the barriers per reconstruction (SourceKey).</summary>
        public bool persistWallsPerSource = true;

        /// <summary>
        /// Radius of the cylinder around the click ray (fraction of the room diagonal) whose Gaussians
        /// are used for the fit; it reaches from 1 radius before the picked point to 2 radii behind it,
        /// because clicks land in the haze in front of plain walls.
        /// </summary>
        [Range(0.01f, 0.3f)] public float wallFitRadiusFraction = 0.06f;

        /// <summary>Gaussians at or above this opacity take part in the fit (plain walls consist mostly of faint Gaussians).</summary>
        [Range(0f, 0.2f)] public float wallMinOpacity = 0.01f;

        /// <summary>RANSAC inlier distance (fraction of the room diagonal): how far a Gaussian may be from the plane and still belong to it.</summary>
        [Range(0.001f, 0.03f)] public float wallInlierFraction = 0.004f;

        /// <summary>Default barrier thickness (fraction of the room diagonal): Gaussians closer to a barrier than this, or beyond it, are cut. Tunable in the F2 panel.</summary>
        [Range(0f, 0.1f)] public float wallBarrierFraction = 0.008f;

        /// <summary>Draw the barrier surfaces at start.</summary>
        public bool wallSurfacesVisible = true;

        /// <summary>Opacity of the barrier surfaces (they blend only with the background).</summary>
        [Range(0f, 1f)] public float wallSurfaceAlpha = 0.9f;

        /// <summary>At most this many Gaussians are read for fitting (evenly spaced over the file).</summary>
        public int wallSampleMax = 1_500_000;

        /// <summary>
        /// After a .ply loads, keep its Gaussians (position, rotation, size, opacity) in memory so
        /// mouse clicks can pick the visible surface (measure, calibrate, check lengths). Costs about
        /// 48 bytes per kept Gaussian.
        /// </summary>
        [Header("Picking on the splat")]
        public bool enableSplatPicking = true;

        /// <summary>
        /// Gaussians below this opacity (0..1, after sigmoid) are ignored for picking (saves memory
        /// and time; they barely change the composited opacity). Measured on camera_v3.ply: 0.05
        /// and 0.01 both picked 100 % of a test grid; 0.05 is ~3x faster (1.8 vs 5.3 ms per pick).
        /// </summary>
        [Range(0f, 1f)] public float pickMinOpacity = 0.05f;

        /// <summary>
        /// A ray "reaches the surface" where the Gaussians it crossed add up to this opacity
        /// (front-to-back compositing, like the renderer). 0.5 = half opaque. Lower it if clicks
        /// pass through thin or blurry surfaces; raise it if clicks stop on haze in front of them.
        /// </summary>
        [Range(0.05f, 0.95f)] public float pickStopOpacity = 0.5f;

        /// <summary>Maximum number of points read for picking (evenly spaced over the file).</summary>
        public int pickMaxPoints = 3_000_000;

        /// <summary>
        /// Only for plain point clouds without 3DGS shape data: points needed at one depth for a
        /// hit (a single floater is skipped because it has no neighbours at its depth).
        /// </summary>
        [Range(1, 20)] public int pickClusterSize = 4;

        /// <summary>Only for plain point clouds: depth window of a cluster, in multiples of the cone radius.</summary>
        [Range(1f, 50f)] public float pickDepthWindowFactor = 8f;

        /// <summary>Build the placeholder operating room when no splat path is set or loading fails.</summary>
        [Header("Placeholder scene")]
        public bool usePlaceholderWhenNoSplat = true;

        /// <summary>
        /// Scene units per meter used to build the placeholder. Deliberately not 1, to mimic an SfM
        /// reconstruction with arbitrary units: distances stay "uncalibrated" until the scale is set
        /// (e.g. "the patient table is 2 m long").
        /// </summary>
        [Tooltip("Scene units per real meter for the placeholder (not 1 on purpose, to mimic arbitrary SfM units).")]
        public float placeholderUnitsPerMeter = 0.42f;

        /// <summary>Register the placeholder objects (robot, table, C-arm...) in the object registry.</summary>
        public bool registerPlaceholderObjects = true;
    }
}
