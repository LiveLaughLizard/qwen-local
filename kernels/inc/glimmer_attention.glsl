#include "common.glsl"
layout(push_constant,scalar) uniform P {
    F32Buf q; F32Buf gate; F32Buf outp; F16Buf cache; U32Buf pos;
    F32Buf parts; uint capacity; uint mode;
} p;
const uint TILE=4096;
const uint MAX_PARTS=128;
// Each split holds 128 unnormalized values, maximum score and denominator.
uint part_offset(uint col,uint h,uint split){
    return ((col*32+h)*MAX_PARTS+split)*130;
}
void gated(uint col,uint d,vec4 result){
    for(uint j=0;j<4;j++)
        p.outp.v[col*4096+d+j]=result[j]/(1.0+exp(-p.gate.v[col*4096+d+j]));
}
