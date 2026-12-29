// Clean-room MIT/AGPL test shader for Nyxia SM 6.0 DXIL -> SPIR-V 1.6 coherent memory tests.
// Compute shader (`cs_6_0`): group 1 spins on a flag that group 0 sets after publishing
// its payload. The spin is bounded, so it also ends where group 1 is run first.

globallycoherent RWStructuredBuffer<uint> g_buf : register(u0);
// [0] flag, [1..9) payload from group 0, [9..17) what group 1 read.

[numthreads(8, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 lane : SV_GroupThreadID)
{
    uint i = lane.x;
    if (gid.x == 0u)
    {
        g_buf[1u + i] = 0x1000u + i;
        DeviceMemoryBarrierWithGroupSync();
        if (i == 0u)
        {
            uint old;
            InterlockedExchange(g_buf[0], 1u, old);
        }
    }
    else
    {
        uint seen = g_buf[0];
        [loop]
        for (uint n = 0u; n < (1u << 22) && seen == 0u; ++n)
        {
            seen = g_buf[0];
        }
        DeviceMemoryBarrier();
        g_buf[9u + i] = seen != 0u ? g_buf[1u + i] : 0xDEADu;
    }
}
