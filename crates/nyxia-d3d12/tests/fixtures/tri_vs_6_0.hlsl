// Clean-room MIT/AGPL test shader for Nyxia SM 6.0 DXIL -> SPIR-V 1.6 bringup.
// Vertex shader (`vs_6_0`): emits a CCW triangle from SV_VertexID shifted by CBV offset
// and passes CBV color to COLOR0.

cbuffer TriParams : register(b0)
{
    float4 u_color;
    float2 u_offset;
    float2 u_pad;
};

struct VsOut
{
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

VsOut main(uint vid : SV_VertexID)
{
    float2 positions[3] = {
        float2(-0.5, -0.5),
        float2( 0.5, -0.5),
        float2( 0.0,  0.5)
    };
    float2 p = positions[vid] + u_offset;
    VsOut o;
    o.pos = float4(p, 0.0, 1.0);
    o.col = u_color;
    return o;
}
