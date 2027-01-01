// Kernels of mtl_tests.blood.

cbuffer Params : register(b0) {
	float2 scale_;
	uint   count;
	uint   on;
};

ByteAddressBuffer   a : register(t1);
RWByteAddressBuffer b : register(u2);

[numthreads(64, 1, 1)]
void scale_add(uint3 id : SV_DispatchThreadID) {
	if ((on & 0xff) != 0 && id.x < count) b.Store(id.x * 4, asuint(asfloat(a.Load(id.x * 4)) * scale_.x + scale_.y));
}
