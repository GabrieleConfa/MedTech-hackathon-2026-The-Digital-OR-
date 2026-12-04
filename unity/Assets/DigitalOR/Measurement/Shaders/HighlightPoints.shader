// -----------------------------------------------------------------------------------------------
// HighlightPoints.shader  (module: Measurement)
//
// What:  Draws the Gaussian centres of a segmented object as soft, camera-facing coloured discs.
//        Each vertex carries its point centre, a quad corner (-1..1), the Gaussian's world radius
//        and a 0..1 "progress" along the object's long axis. _Reveal sweeps a front over the
//        object (points behind the front are visible, a bright rim marks the front).
// Why:   The splat package can only recolour by rewriting and reloading the .ply (seconds), which
//        cannot be animated; this overlay appears instantly over the rendered splat.
// How it connects: used by TableGapSequence (Graphics.DrawMesh, world-space mesh, identity matrix).
//        Drawn in the transparent queue, after the splats (which render at BeforeForwardAlpha).
//        ZTest Always: the splats write no depth, so the overlay is always on top ("x-ray").
// Extend: depth-aware occlusion would need the splat depth texture (not exposed by the package).
// -----------------------------------------------------------------------------------------------
Shader "DigitalOR/HighlightPoints"
{
    Properties
    {
        _Reveal ("Reveal (0..1.1)", Float) = 1.1
        _Alpha ("Alpha per disc", Float) = 0.35
        _RadiusScale ("Radius scale", Float) = 1.5
        _RadiusMin ("Min radius (world)", Float) = 0.004
        _RadiusMax ("Max radius (world)", Float) = 0.02
    }
    SubShader
    {
        Tags { "Queue" = "Transparent+100" "RenderType" = "Transparent" "IgnoreProjector" = "True" }
        Pass
        {
            Blend SrcAlpha OneMinusSrcAlpha
            ZWrite Off
            ZTest Always
            Cull Off

            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            float _Reveal, _Alpha, _RadiusScale, _RadiusMin, _RadiusMax;

            struct appdata
            {
                float4 vertex : POSITION;   // point centre (world, the mesh is drawn with identity)
                float4 color : COLOR;
                float2 corner : TEXCOORD0;  // quad corner -1..1
                float2 rp : TEXCOORD1;      // x = world radius, y = progress 0..1 along the object
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float4 color : COLOR;
                float2 corner : TEXCOORD0;
                float vis : TEXCOORD1;
            };

            v2f vert(appdata v)
            {
                v2f o;
                float3 vpos = UnityObjectToViewPos(v.vertex.xyz);
                float r = clamp(v.rp.x * _RadiusScale, _RadiusMin, _RadiusMax);
                vpos.xy += v.corner * r;    // billboard in view space
                o.pos = mul(UNITY_MATRIX_P, float4(vpos, 1.0));
                o.color = v.color;
                o.corner = v.corner;
                o.vis = saturate((_Reveal - v.rp.y) / 0.1); // 0 ahead of the front, 1 well behind it
                return o;
            }

            fixed4 frag(v2f i) : SV_Target
            {
                float d2 = dot(i.corner, i.corner);
                clip(1.0 - d2);
                float rim = i.vis * (1.0 - i.vis) * 4.0;               // bright at the sweep front
                float3 col = lerp(i.color.rgb, float3(1, 1, 1), 0.6 * rim);
                float a = _Alpha * i.vis * (1.0 - d2) * (1.0 + rim);
                return fixed4(col, saturate(a));
            }
            ENDCG
        }
    }
}
