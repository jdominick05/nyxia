// Clean-room MIT/AGPL test shader for Nyxia SM 6.6 DXIL -> SPIR-V 1.6 ResourceDescriptorHeap[].
// Compute shader (`cs_6_6`): dynamically indexes `ResourceDescriptorHeap[]` for SRV and UAV buffers.

cbuffer HeapIndices : register(b0)
{
    uint cb_srv_idx;
    uint cb_uav_idx;
    uint cb_count;
    uint cb_pad;
};

[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= cb_count)
        return;

    ByteAddressBuffer srv_buf = ResourceDescriptorHeap[cb_srv_idx];
    RWByteAddressBuffer uav_buf = ResourceDescriptorHeap[cb_uav_idx];
    uint val = srv_buf.Load(tid.x * 4u);
    uav_buf.Store(tid.x * 4u, val ^ 0x5A5A1234u);
}
