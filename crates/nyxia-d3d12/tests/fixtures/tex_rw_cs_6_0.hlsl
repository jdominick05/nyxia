// Clean-room MIT/AGPL test shader for Nyxia SM 6.0 DXIL -> SPIR-V 1.6 texture load/store.
// Compute shader (`cs_6_0`): loads texels from `Texture2D<float4>`, transforms RGB, writes `RWTexture2D<float4>`.

Texture2D<float4> g_src : register(t0);
RWTexture2D<float4> g_dst : register(u0);

[numthreads(4, 4, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    float4 c = g_src.Load(int3(tid.xy, 0));
    g_dst[tid.xy] = float4(1.0 - c.r, c.g * 0.5, c.b, c.a);
}
