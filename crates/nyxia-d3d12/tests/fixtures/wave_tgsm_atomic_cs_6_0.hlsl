RWStructuredBuffer<uint> out_buf : register(u0);

groupshared uint s_shared[8];

[numthreads(8, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint tid = dtid.x;
    s_shared[tid] = tid + 1u;
    GroupMemoryBarrierWithGroupSync();

    uint peer = s_shared[(tid + 1u) & 7u];
    uint lane = WaveGetLaneIndex();
    uint lane_count = WaveGetLaneCount();
    uint wave_sum = WaveActiveSum(tid + 1u);
    uint wave_first = WaveReadLaneFirst(tid + 10u);
    uint wave_shuffle = WaveReadLaneAt(tid + 100u, lane ^ 1u);
    uint all_ok = WaveActiveAllTrue(tid < 8u) ? 1u : 0u;
    uint any_ok = WaveActiveAnyTrue(tid == 0u) ? 1u : 0u;
    uint wave_or = WaveActiveBitOr(1u << (tid & 3u));

    uint prev = 0u;
    InterlockedAdd(out_buf[16], tid + 1u, prev);
    InterlockedOr(out_buf[17], 1u << tid);

    out_buf[tid] = peer;
    out_buf[8 + tid] = wave_sum;
    if (tid == 0u) {
        out_buf[18] = lane_count;
        out_buf[19] = (all_ok << 1) | any_ok;
        out_buf[36] = wave_or;
    }
    out_buf[20 + tid] = wave_first;
    out_buf[28 + tid] = wave_shuffle;
    out_buf[37 + tid] = lane;
}
