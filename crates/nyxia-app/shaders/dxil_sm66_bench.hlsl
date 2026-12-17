// Clean-room MIT/AGPL benchmark shader for Nyxia Page 10 (`dxil-sm66`).
// DXIL Shader Model 6.6 (`cs_6_6`): dynamic `ResourceDescriptorHeap[]` indexing,
// root CBV (`b0`), structured `for` loop, and `if`/`else` branching.

cbuffer Params : register(b0)
{
    uint width;
    uint height;
    uint frame_idx;
    uint workload;
    uint srv_idx;
    uint uav_idx;
    uint pad0;
    uint pad1;
};

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    ByteAddressBuffer lut = ResourceDescriptorHeap[srv_idx];
    RWByteAddressBuffer out_buf = ResourceDescriptorHeap[uav_idx];

    float fx = ((float)tid.x + 0.5f) / (float)width;
    float fy = ((float)tid.y + 0.5f) / (float)height;
    float t = (float)frame_idx * 0.045f;

    float px = fx * 2.0f - 1.0f;
    float py = fy * 2.0f - 1.0f;
    float radius = sqrt(px * px + py * py);

    // Structured loop: accumulate multi-octave interference orbit waves.
    float accum = 0.0f;
    uint iters = 6u;
    for (uint i = 0u; i < iters; ++i)
    {
        float fi = (float)(i + 1u);
        float wave = sin((px * 3.14159f * fi) + t * (0.7f + 0.15f * fi))
                   * cos((py * 3.14159f * fi) - t * (0.5f + 0.12f * fi));
        accum += wave / fi;
    }

    // Map accumulated wave + radius into 256-entry palette index.
    float norm = 0.5f + 0.5f * sin(accum * 2.4f + radius * 4.5f - t);
    uint pal_idx = (uint)clamp(norm * 255.0f, 0.0f, 255.0f);
    uint pal_rgba = lut.Load(pal_idx * 4u);

    uint r = pal_rgba & 0xFFu;
    uint g = (pal_rgba >> 8) & 0xFFu;
    uint b = (pal_rgba >> 16) & 0xFFu;

    // Structured if/else branch: radial band & subtle checkerboard modulation.
    uint checker = ((tid.x >> 4) ^ (tid.y >> 4)) & 1u;
    float ring_dist = abs(radius - 0.65f);
    [branch]
    if (ring_dist < 0.07f)
    {
        // Bright emerald/cyan orbital ring highlight
        r = min(255u, (r >> 1) + 40u);
        g = min(255u, (g >> 1) + 140u);
        b = min(255u, (b >> 1) + 120u);
    }
    else
    {
        uint scale = (checker == 0u) ? 220u : 255u;
        r = (r * scale) >> 8;
        g = (g * scale) >> 8;
        b = (b * scale) >> 8;
    }

    uint packed = 0xFF000000u | ((b & 0xFFu) << 16) | ((g & 0xFFu) << 8) | (r & 0xFFu);
    uint pixel_idx = tid.y * width + tid.x;
    if (pixel_idx < (width * height))
    {
        out_buf.Store(pixel_idx * 4u, packed);
    }
}
