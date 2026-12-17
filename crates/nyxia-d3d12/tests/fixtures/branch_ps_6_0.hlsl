// Clean-room MIT/AGPL test shader for Nyxia SM 6.0 DXIL -> SPIR-V 1.6 CFG tests.
// Pixel shader (`ps_6_0`): exercises `[branch]` if/else color selection with dot/saturate/sqrt.

struct PsIn
{
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

float4 main(PsIn input) : SV_Target0
{
    float d = saturate(dot(input.col.rgb, float3(0.25, 0.5, 0.25)));
    float s = sqrt(d + 0.01);
    float3 rgb;
    [branch]
    if (input.col.r > 0.5)
    {
        rgb = float3(s, 0.25, 0.125);
    }
    else
    {
        rgb = float3(0.125, s, 0.75);
    }
    return float4(rgb, 1.0);
}
