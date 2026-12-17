// Clean-room MIT/AGPL test shader for Nyxia SM 6.0 DXIL -> SPIR-V 1.6 texture sampling.
// Pixel shader (`ps_6_0`): samples `Texture2D<float4>` with `SamplerState` via Sample and SampleLevel.

Texture2D<float4> g_tex : register(t0);
SamplerState g_samp : register(s0);

struct PsIn
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

float4 main(PsIn input) : SV_Target0
{
    float4 a = g_tex.Sample(g_samp, input.uv);
    float4 b = g_tex.SampleLevel(g_samp, input.uv, 0.0);
    return 0.5 * (a + b);
}
