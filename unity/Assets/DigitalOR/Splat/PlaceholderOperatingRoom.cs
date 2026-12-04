// -----------------------------------------------------------------------------------------------
// PlaceholderOperatingRoom.cs  (module: Splat)
//
// What:  Builds a simple operating room out of Unity primitives (floor, patient table, robot arm,
//        C-arm, monitor, instrument table) and describes each object as a SceneObjectInfo.
// Why:   The real splat may not exist yet. With a placeholder, every other feature (navigation,
//        registry, commands, measurements) can be built and demoed end-to-end today,
//        and the real .ply is wired in later by setting SplatConfig.sourcePath.
// How it connects: SplatSceneHost calls Build() when there is no splat; the returned records are
//        upserted into IObjectRegistry (Core contract), so the registry and the
//        proxy layer see the same objects as the visuals. One table of numbers drives both, so
//        visuals and registry boxes cannot drift apart.
// Extend: add an entry to the list in Build() (geometry parts + registry box). Keep dimensions in
//        METERS here; the root is scaled by unitsPerMeter to mimic arbitrary SfM units.
//
// Important: the primitives' colliders are removed on purpose. Collisions and raycasts use only
//        the separate proxy layer (Proxy module), never the rendering geometry, exactly as with a
//        real splat (which has no colliders at all).
// -----------------------------------------------------------------------------------------------
using System.Collections.Generic;
using DigitalOR.Core;
using UnityEngine;

namespace DigitalOR.Splat
{
    /// <summary>
    /// Creates placeholder OR geometry from primitives and the matching registry records.
    /// </summary>
    public static class PlaceholderOperatingRoom
    {
        // Colors chosen to look roughly like a hybrid OR photo (white robot, grey-blue C-arm).
        private static readonly Color kFloor = new(0.55f, 0.58f, 0.60f);
        private static readonly Color kTableBase = new(0.25f, 0.33f, 0.42f);
        private static readonly Color kTableTop = new(0.90f, 0.92f, 0.95f);
        private static readonly Color kRobot = new(0.95f, 0.95f, 0.95f);
        private static readonly Color kRobotJoint = new(0.35f, 0.38f, 0.42f);
        private static readonly Color kCArm = new(0.78f, 0.84f, 0.90f);
        private static readonly Color kMonitor = new(0.08f, 0.08f, 0.09f);
        private static readonly Color kSteel = new(0.70f, 0.72f, 0.74f);

        /// <summary>
        /// Builds the placeholder room under a new child of <paramref name="parent"/>.
        /// </summary>
        /// <param name="parent">Parent transform (the scene root).</param>
        /// <param name="unitsPerMeter">Scene units per meter (root scale), see SplatConfig.placeholderUnitsPerMeter.</param>
        /// <param name="objects">Registry records for the built objects, in WORLD space and scene units.</param>
        /// <returns>The root GameObject of the placeholder.</returns>
        public static GameObject Build(Transform parent, float unitsPerMeter, out List<SceneObjectInfo> objects)
        {
            var root = new GameObject("PlaceholderOperatingRoom");
            root.transform.SetParent(parent, false);
            // Uniform scale turns the meter-based layout below into "scene units". Everything is
            // authored in meters, then shrunk/grown, exactly like an SfM reconstruction whose unit
            // is some unknown multiple of a meter.
            root.transform.localScale = Vector3.one * Mathf.Max(0.0001f, unitsPerMeter);

            objects = new List<SceneObjectInfo>();

            // ---- Floor --------------------------------------------------------------------------
            var floor = Group(root, "floor");
            Part(floor, PrimitiveType.Cube, new Vector3(0, -0.025f, 0), new Vector3(8f, 0.05f, 6f), Quaternion.identity, kFloor);
            objects.Add(Record(root, "floor", "Floor", new[] { "ground" }, new[] { "structure" },
                new Vector3(0, -0.025f, 0), new Vector3(8f, 0.05f, 6f), Quaternion.identity,
                "Placeholder floor, 8 m x 6 m."));

            // ---- Patient table (2.0 m long, top at 0.95 m) ---------------------------------------
            var table = Group(root, "patient_table");
            Part(table, PrimitiveType.Cube, new Vector3(0, 0.425f, 0), new Vector3(0.45f, 0.85f, 0.35f), Quaternion.identity, kTableBase);
            Part(table, PrimitiveType.Cube, new Vector3(0, 0.025f, 0), new Vector3(0.9f, 0.05f, 0.55f), Quaternion.identity, kTableBase);
            Part(table, PrimitiveType.Cube, new Vector3(0, 0.90f, 0), new Vector3(2.0f, 0.10f, 0.60f), Quaternion.identity, kTableTop);
            objects.Add(Record(root, "patient_table", "Patient table",
                new[] { "table", "or table", "operating table", "patient bed", "bed" },
                new[] { "equipment", "patient_zone" },
                new Vector3(0, 0.475f, 0), new Vector3(2.0f, 0.95f, 0.60f), Quaternion.identity,
                "Placeholder table: length 2.0 m, width 0.6 m, top at 0.95 m. Usable as scale reference."));

            // ---- Robot arm beside the table (on the -Z side) ------------------------------------
            var robot = Group(root, "robot");
            Part(robot, PrimitiveType.Cylinder, new Vector3(0.3f, 0.15f, -0.95f), new Vector3(0.5f, 0.15f, 0.5f), Quaternion.identity, kRobotJoint);
            Part(robot, PrimitiveType.Cylinder, new Vector3(0.3f, 0.75f, -0.95f), new Vector3(0.22f, 0.45f, 0.22f), Quaternion.identity, kRobot);
            Part(robot, PrimitiveType.Sphere, new Vector3(0.3f, 1.25f, -0.95f), Vector3.one * 0.26f, Quaternion.identity, kRobotJoint);
            // Upper arm tilted towards the table, then a forearm reaching over its edge.
            Part(robot, PrimitiveType.Cube, new Vector3(0.3f, 1.38f, -0.72f), new Vector3(0.16f, 0.16f, 0.55f), Quaternion.Euler(-25f, 0, 0), kRobot);
            Part(robot, PrimitiveType.Sphere, new Vector3(0.3f, 1.50f, -0.48f), Vector3.one * 0.18f, Quaternion.identity, kRobotJoint);
            Part(robot, PrimitiveType.Cube, new Vector3(0.3f, 1.30f, -0.40f), new Vector3(0.12f, 0.40f, 0.12f), Quaternion.Euler(20f, 0, 0), kRobot);
            objects.Add(Record(root, "robot", "Robot arm",
                new[] { "robot arm", "arm", "robotic arm", "the robot", "manipulator" },
                new[] { "robot", "moving" },
                new Vector3(0.3f, 0.80f, -0.70f), new Vector3(0.55f, 1.60f, 0.70f), Quaternion.identity,
                "Placeholder robot: base beside the table, arm reaching towards the table edge."));

            // ---- C-arm (X-ray imaging arm) wrapping around the table from the +Z side -----------
            // The "C" lies in the Y-Z plane at x = -0.6. Points on the arc: centre c, radius r,
            // angle t from 0 (top) to 180 degrees (bottom): p = c + (0, r cos t, r sin t).
            // Each segment is a box from p(t_i) to p(t_{i+1}): centre at the midpoint, length =
            // chord length, rotated so its local Z axis points along the chord.
            var carm = Group(root, "c_arm");
            var c = new Vector3(-0.6f, 0.95f, 0.0f);
            const float r = 0.85f;
            const int segments = 9;
            for (int i = 0; i < segments; i++)
            {
                float t0 = Mathf.PI * i / segments, t1 = Mathf.PI * (i + 1) / segments;
                var p0 = c + new Vector3(0, r * Mathf.Cos(t0), r * Mathf.Sin(t0));
                var p1 = c + new Vector3(0, r * Mathf.Cos(t1), r * Mathf.Sin(t1));
                var dir = p1 - p0;
                Part(carm, PrimitiveType.Cube, (p0 + p1) * 0.5f, new Vector3(0.18f, 0.12f, dir.magnitude + 0.02f),
                    Quaternion.LookRotation(dir, Vector3.right), kCArm);
            }
            // Detector (top) and X-ray source (bottom) housings at the ends of the C.
            Part(carm, PrimitiveType.Cylinder, c + new Vector3(0, r - 0.05f, 0), new Vector3(0.40f, 0.06f, 0.40f), Quaternion.identity, kCArm);
            Part(carm, PrimitiveType.Cube, c + new Vector3(0, -r + 0.08f, 0), new Vector3(0.30f, 0.16f, 0.30f), Quaternion.identity, kCArm);
            // Support arm from the middle of the C to a column and a mobile base.
            Part(carm, PrimitiveType.Cube, new Vector3(-0.6f, 0.95f, 1.20f), new Vector3(0.20f, 0.20f, 0.70f), Quaternion.identity, kCArm);
            Part(carm, PrimitiveType.Cube, new Vector3(-0.6f, 0.55f, 1.55f), new Vector3(0.25f, 1.10f, 0.25f), Quaternion.identity, kCArm);
            Part(carm, PrimitiveType.Cube, new Vector3(-0.6f, 0.10f, 1.60f), new Vector3(0.80f, 0.20f, 0.60f), Quaternion.identity, kSteel);
            objects.Add(Record(root, "c_arm", "C-arm",
                new[] { "c arm", "carm", "x-ray", "xray", "imaging arm", "fluoroscope", "siemens c-arm" },
                new[] { "equipment", "imaging" },
                new Vector3(-0.6f, 0.95f, 0.95f), new Vector3(0.80f, 1.90f, 1.90f), Quaternion.identity,
                "Placeholder C-arm wrapping around the table; its box overlaps the table (realistic for a C-arm)."));

            // ---- Monitor on a stand, turned towards the table ----------------------------------
            var monitor = Group(root, "monitor");
            var yaw = Quaternion.Euler(0, -40f, 0);
            var mBase = new Vector3(1.7f, 0, -1.7f);
            Part(monitor, PrimitiveType.Cylinder, mBase + new Vector3(0, 0.02f, 0), new Vector3(0.5f, 0.02f, 0.5f), Quaternion.identity, kSteel);
            Part(monitor, PrimitiveType.Cylinder, mBase + new Vector3(0, 0.70f, 0), new Vector3(0.06f, 0.70f, 0.06f), Quaternion.identity, kSteel);
            Part(monitor, PrimitiveType.Cube, mBase + new Vector3(0, 1.60f, 0), new Vector3(0.90f, 0.55f, 0.06f), yaw, kMonitor);
            objects.Add(Record(root, "monitor", "Monitor",
                new[] { "screen", "display", "monitor stand" },
                new[] { "equipment", "display" },
                mBase + new Vector3(0, 0.94f, 0), new Vector3(0.90f, 1.88f, 0.50f), yaw,
                "Placeholder monitor on a stand."));

            // ---- Instrument table -------------------------------------------------------------
            var instr = Group(root, "instrument_table");
            Part(instr, PrimitiveType.Cube, new Vector3(1.6f, 0.88f, 1.3f), new Vector3(1.0f, 0.04f, 0.5f), Quaternion.identity, kSteel);
            Part(instr, PrimitiveType.Cube, new Vector3(1.6f, 0.43f, 1.3f), new Vector3(0.9f, 0.86f, 0.05f), Quaternion.identity, kSteel);
            objects.Add(Record(root, "instrument_table", "Instrument table",
                new[] { "instrument tray", "back table", "mayo stand", "tray" },
                new[] { "equipment" },
                new Vector3(1.6f, 0.45f, 1.3f), new Vector3(1.0f, 0.90f, 0.5f), Quaternion.identity,
                "Placeholder instrument table."));

            return root;
        }

        // Creates an empty child GameObject that groups the primitives of one object.
        private static Transform Group(GameObject root, string name)
        {
            var go = new GameObject(name);
            go.transform.SetParent(root.transform, false);
            return go.transform;
        }

        // Creates one colored primitive. Note Unity's primitive sizes: Cube and Sphere are 1 unit,
        // the Cylinder is 1 unit wide but 2 units tall, so callers pass half the height in scale.y.
        private static void Part(Transform parent, PrimitiveType type, Vector3 localPos, Vector3 localScale, Quaternion localRot, Color color)
        {
            var go = GameObject.CreatePrimitive(type);
            go.name = type.ToString();
            go.transform.SetParent(parent, false);
            go.transform.localPosition = localPos;
            go.transform.localRotation = localRot;
            go.transform.localScale = localScale;

            // Remove the auto-created collider: collisions belong to the proxy layer only.
            var col = go.GetComponent<Collider>();
            if (col != null)
            {
                if (Application.isPlaying) Object.Destroy(col);
                else Object.DestroyImmediate(col);
            }

            // renderer.material (not sharedMaterial) creates a per-object copy of the default
            // material, so changing its color does not recolor every primitive in the project.
            var mr = go.GetComponent<MeshRenderer>();
            if (mr != null) mr.material.color = color;
        }

        // Builds a registry record from a box authored in meters in the root's local space,
        // converting it to world space: centre via TransformPoint (applies the unit scale and the
        // parent's pose), size multiplied by the root's uniform scale, rotation composed with the
        // root's world rotation.
        private static SceneObjectInfo Record(GameObject root, string id, string displayName, string[] aliases, string[] tags,
            Vector3 centerMeters, Vector3 sizeMeters, Quaternion rotation, string notes)
        {
            var t = root.transform;
            float s = t.lossyScale.x;
            return new SceneObjectInfo
            {
                id = id,
                displayName = displayName,
                aliases = new List<string>(aliases),
                tags = new List<string>(tags),
                center = t.TransformPoint(centerMeters),
                size = sizeMeters * s,
                rotation = t.rotation * rotation,
                source = "placeholder",
                notes = notes,
            };
        }
    }
}
