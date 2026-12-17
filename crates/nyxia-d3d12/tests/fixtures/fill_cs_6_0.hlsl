// Clean-room MIT/AGPL test shader for Nyxia SM 6.0 DXIL -> SPIR-V 1.6 bringup.
// Compute shader (`cs_6_0`): writes a deterministic pattern indexed by SV_DispatchThreadID.

RWStructuredBuffer<uint> g_out : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.y * 8u + tid.x;
    g_out[idx] = (tid.x * 131u) ^ (tid.y * 17u) ^ 0xA55Au;
}
