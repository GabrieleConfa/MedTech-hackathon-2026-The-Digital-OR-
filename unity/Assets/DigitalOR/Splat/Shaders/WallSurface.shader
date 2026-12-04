// -----------------------------------------------------------------------------------------------
// WallSurface.shader  (module: Splat)
//
// What:  Flat colour for the room barrier surfaces (SplatWalls), optionally see-through.
// Why:   The surfaces must be drawn BEFORE the Gaussian splats, which the package renders at
//        CameraEvent.BeforeForwardAlpha into a target sharing the camera depth and depth-test
//        against it. So: opaque queue (Geometry+100) with depth write, which hides every splat
//        behind a surface, while the remaining splats (inside the room) are composited over it.
//        Alpha only blends with the background colour (nothing is behind the surface), so a lower
//        alpha makes the walls darker and more "synthetic", not transparent to the splats.
// Cull Off: the surfaces are single quads seen from inside; no need to care about winding.
// -----------------------------------------------------------------------------------------------
Shader "DigitalOR/WallSurface"
{
    Properties
    {
        _Color ("Color", Color) = (0.8, 0.8, 0.8, 0.85)
    }
    SubShader
    {
        Tags { "Queue" = "Geometry+100" "RenderType" = "Opaque" "IgnoreProjector" = "True" }
        Pass
        {
            Cull Off
            ZWrite On
            ZTest LEqual
            Blend SrcAlpha OneMinusSrcAlpha

            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            fixed4 _Color;

            struct v2f { float4 pos : SV_POSITION; };

            v2f vert(float4 vertex : POSITION)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(vertex);
                return o;
            }

            fixed4 frag(v2f i) : SV_Target { return _Color; }
            ENDCG
        }
    }
}
