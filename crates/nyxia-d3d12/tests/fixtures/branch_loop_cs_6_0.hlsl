// Clean-room MIT/AGPL test shader for Nyxia SM 6.0 DXIL -> SPIR-V 1.6 CFG & loop tests.
// Compute shader (`cs_6_0`): exercises a dynamic `[loop]` for-loop and `[branch]` if/else.

RWStructuredBuffer<uint> g_out : register(u0);

[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint x = tid.x;
    uint limit = (x & 3u) + 2u;
    uint acc = 0u;
    [loop]
    for (uint i = 0u; i < limit; ++i)
    {
        acc = (acc * 3u) ^ (i + x + 1u);
    }

    uint result;
    [branch]
    if (x < 4u)
    {
        result = (acc ^ 0x1111u) + (x * 3u);
    }
    else
    {
        result = (acc + 0x2222u) ^ (x * 5u);
    }
    g_out[x] = result;
}
