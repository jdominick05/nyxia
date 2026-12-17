// Clean-room MIT/AGPL test shader for Nyxia SM 6.0 DXIL -> SPIR-V 1.6 bringup.
// Pixel shader (`ps_6_0`): outputs interpolated COLOR0 to SV_Target0.

struct PsIn
{
    float4 pos : SV_Position;
    float4 col : COLOR0;
};

float4 main(PsIn input) : SV_Target0
{
    return input.col;
}
