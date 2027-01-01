#include <metal_stdlib>
using namespace metal;

// Kernels of mtl_tests.blood.

struct Params {
	float2 scale;
	uint   count;
	bool   on;
};

kernel void scale_add(constant Params& p    [[buffer(0)]],
                      const device float* a [[buffer(1)]],
                      device float* b       [[buffer(2)]],
                      uint i                [[thread_position_in_grid]]) {
	if (p.on && i < p.count) b[i] = a[i] * p.scale.x + p.scale.y;
}

kernel void resample(texture2d<float> src              [[texture(0)]],
                     texture2d<float, access::write> dst [[texture(1)]],
                     sampler s                         [[sampler(0)]],
                     uint2 p                           [[thread_position_in_grid]]) {
	if (p.x >= dst.get_width() || p.y >= dst.get_height()) return;
	float2 uv = (float2(p) + 0.5) / float2(dst.get_width(), dst.get_height());
	dst.write(src.sample(s, uv), p);
}

struct Quad {
	float4 pos [[position]];
	float4 color;
};

vertex Quad quad_vertex(uint v [[vertex_id]], uint n [[instance_id]], constant float4* rects [[buffer(0)]]) {
	float2 c = float2(v & 1, v >> 1);
	float4 r = rects[n];
	Quad o;
	o.pos = float4(mix(r.xy, r.zw, c), 0, 1);
	o.color = float4(0, 0.5, 0, 0.5);
	return o;
}

fragment float4 quad_fragment(Quad q [[stage_in]], constant float4& tint [[buffer(0)]]) {
	return q.color * tint;
}
