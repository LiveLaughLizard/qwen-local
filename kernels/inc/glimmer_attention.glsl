#include "common.glsl"
layout(push_constant,scalar) uniform P {
    F32Buf q; F32Buf gate; F32Buf outp; F16Buf cache; U32Buf pos;
    F32Buf parts; uint capacity; uint mode;
} p;
// Keep at most 128 splits per head. Small decode tiles expose more parallelism.
uint tile_size(uint n){
    return gl_NumWorkGroups.y<=4 ? max(256u,(n+127)/128) : 4096u;
}
// Each split holds 128 unnormalized values, maximum score and denominator.
uint part_offset(uint col,uint h,uint split){
    return ((split*gl_NumWorkGroups.y+col)*32+h)*130;
}
void gated(uint col,uint d,vec4 result){
    for(uint j=0;j<4;j++)
        p.outp.v[col*4096+d+j]=result[j]/(1.0+exp(-p.gate.v[col*4096+d+j]));
}
