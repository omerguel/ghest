// Ghest film engine, spatial passes, HLSL (cs_5_0) port of spatial.metal for
// Windows (winmetal). Keep both files in step: same math, same sums in the
// same order, same half precision where Metal stores half.
//
// Bindings (src/winmetal/CONTRACT.md): setBytes(i) struct = cbuffer b<i>,
// setBytes(i) array = ByteAddressBuffer t<i> (no cbuffer array packing),
// setBuffer(i) = ByteAddressBuffer t<i> / RWByteAddressBuffer u<i>,
// setTexture(i) = t<32+i> (read) / u<32+i> (write), sampler(i) = s<i>.
//
// Windows differences:
// - cs_5_0 has no typed UAV loads of RGBA16F/RGBA32F. The kernels that read
//   and write one texture in Metal (sp_exposure, sp_acut, sp_grain,
//   sp_grain_bool) read the current value from texture 20 (t52), a copy the
//   host binds, when they do not read it from src.
// - Threadgroup memory is a fixed groupshared array: tiles up to radius 8
//   (SPATIAL_TILE_RADIUS) and rank 3, grain cells up to 1296
//   (GRAIN_CELLS_MAX). Half values are packed f16 in uints, as Metal half.
//
// Layer textures hold B, G, R in xyz. All sizes reach the kernels in pixels or
// film µm already resolved on the CPU; positions in film µm come from the
// region origin, so tiles and crops see the same values.

static const float SP_PI = 3.14159265358979;

SamplerState smp : register(s0);

uint2 sp_dim(Texture2D<float4> t) {
	uint w, h;
	t.GetDimensions(w, h);
	return uint2(w, h);
}
uint2 sp_dim(RWTexture2D<float4> t) {
	uint w, h;
	t.GetDimensions(w, h);
	return uint2(w, h);
}
uint2 sp_dim(Texture2DArray<float4> t) {
	uint w, h, n;
	t.GetDimensions(w, h, n);
	return uint2(w, h);
}

float sp_max3(float3 c) { return max(c.x, max(c.y, c.z)); }

// Half precision as Metal stores it (half3 / half4 casts).
uint2 sp_pack3(float3 v) { return uint2(f32tof16(v.x) | (f32tof16(v.y) << 16), f32tof16(v.z)); }
float3 sp_unpack3(uint2 p) { return float3(f16tof32(p.x), f16tof32(p.x >> 16), f16tof32(p.y)); }
float3 sp_h3(float3 v) { return f16tof32(f32tof16(v)); }

float3 sp_w3(ByteAddressBuffer b, int i) { return asfloat(b.Load3(uint(i) * 16u)); }
float4 sp_w4(ByteAddressBuffer b, int i) { return asfloat(b.Load4(uint(i) * 16u)); }
float sp_w1(ByteAddressBuffer b, int i) { return asfloat(b.Load(uint(i) * 4u)); }

// PCG 4D hash (Jarzynski and Olano, "Hash Functions for GPU Rendering", 2020).
uint4 sp_pcg4d(uint4 v) {
	v = v * 1664525u + 1013904223u;
	v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
	v ^= v >> 16u;
	v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
	return v;
}

float sp_u01(uint x) { return float(x >> 8) * (1.0 / 16777216.0); }

// Unit-variance, zero-mean, near-Gaussian value from 32 bits (sum of 4 bytes).
float sp_gauss(uint x) {
	float s = float(x & 255u) + float((x >> 8) & 255u) + float((x >> 16) & 255u) + float(x >> 24);
	return (s * (1.0 / 255.0) - 2.0) * 1.72532;
}

// cos^4 falloff with a 40° half-field at the frame corner; a < 0 darkens.
float sp_vignette(float2 uv, float aspect, float a) {
	if (a == 0.0) return 1.0;
	float2 q = (uv - 0.5) * float2(aspect, 1.0);
	float r = length(q) / length(float2(aspect, 1.0) * 0.5);
	float t = r * 0.8391; // tan 40°
	float c2 = 1.0 / (1.0 + t * t);
	return pow(c2 * c2, -a * (1.0 + abs(a)));
}

// ---------------------------------------------------------------------------
// Generic separable blur with per-channel weights w[|i|] (radius + 1 entries).

struct SP_Blur_Uniforms {
	int2 dir;
	int  radius;
	uint zero_edge; // 1: outside is black (light), 0: clamp to edge
};

cbuffer SP_Blur_CB : register(b0) { SP_Blur_Uniforms blu; };
Texture2D<float4> bl_src : register(t32);
RWTexture2D<float4> bl_dst : register(u33);
ByteAddressBuffer bl_w : register(t1);

[numthreads(16, 16, 1)]
void sp_blur(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	int2 size = int2(sp_dim(bl_src));
	if (any(int2(gid) >= int2(sp_dim(bl_dst)))) return;
	float4 acc = 0.0;
	for (int i = -blu.radius; i <= blu.radius; i++) {
		int2 q = int2(gid) + blu.dir * i;
		if (any(q < 0) || any(q >= size)) {
			if (blu.zero_edge != 0) continue;
			q = clamp(q, int2(0, 0), size - 1);
		}
		acc += bl_src.Load(int3(q, 0)) * sp_w4(bl_w, abs(i));
	}
	bl_dst[gid] = acc;
}

// 2x2 box down, odd edges clamp.
Texture2D<float4> dn_src : register(t32);
RWTexture2D<float4> dn_dst : register(u33);

[numthreads(16, 16, 1)]
void sp_down2(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	if (any(gid >= sp_dim(dn_dst))) return;
	uint2 m = sp_dim(dn_src) - 1;
	uint2 p = gid * 2;
	float4 a = dn_src.Load(int3(min(p, m), 0)) + dn_src.Load(int3(min(p + uint2(1, 0), m), 0)) +
	           dn_src.Load(int3(min(p + uint2(0, 1), m), 0)) + dn_src.Load(int3(min(p + uint2(1, 1), m), 0));
	dn_dst[gid] = a * 0.25;
}

// Area average onto a coarser grid of any size: dst texel j covers src
// [j * s, (j + 1) * s) per axis, s = src size / dst size.
[numthreads(16, 16, 1)]
void sp_box_down(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	uint2 ds = sp_dim(dn_dst);
	if (any(gid >= ds)) return;
	float2 ss = float2(sp_dim(dn_src));
	float2 s = ss / float2(ds);
	float2 a = float2(gid) * s, b = min(a + s, ss);
	float4 acc = 0.0;
	for (int y = int(a.y); float(y) < b.y; y++) {
		float wy = min(b.y, float(y + 1)) - max(a.y, float(y));
		for (int x = int(a.x); float(x) < b.x; x++) {
			float wx = min(b.x, float(x + 1)) - max(a.x, float(x));
			acc += dn_src.Load(int3(x, y, 0)) * (wx * wy);
		}
	}
	dn_dst[gid] = acc / ((b.x - a.x) * (b.y - a.y));
}

// 2x2 box down on a grid anchored to the frame: dst texel j covers src
// texels 2j - off .. 2j - off + 1 (clamped).
cbuffer SP_Down2o_CB : register(b0) { uint2 d2_off; };

[numthreads(16, 16, 1)]
void sp_down2o(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	if (any(gid >= sp_dim(dn_dst))) return;
	int2 m = int2(sp_dim(dn_src)) - 1;
	int2 p = int2(gid) * 2 - int2(d2_off);
	float4 a = dn_src.Load(int3(clamp(p, int2(0, 0), m), 0)) + dn_src.Load(int3(clamp(p + int2(1, 0), int2(0, 0), m), 0)) +
	           dn_src.Load(int3(clamp(p + int2(0, 1), int2(0, 0), m), 0)) + dn_src.Load(int3(clamp(p + int2(1, 1), int2(0, 0), m), 0));
	dn_dst[gid] = a * 0.25;
}

// Bilinear read of a pyramid level at local pixel p (level 0, integer),
// with exact dyadic weights so tiles agree bit for bit. eps: offset of the
// level grid in level 0 pixels; scale: 2^L.
float3 sp_lowres(Texture2D<float4> t, uint2 p, float2 eps, float scale) {
	float2 c = (float2(p) + 0.5 + eps) / scale - 0.5;
	float2 j = floor(c);
	float2 f = c - j;
	int2 m = int2(sp_dim(t)) - 1;
	int2 q = int2(j);
	float3 a = t.Load(int3(clamp(q, int2(0, 0), m), 0)).xyz;
	float3 b = t.Load(int3(clamp(q + int2(1, 0), int2(0, 0), m), 0)).xyz;
	float3 cc = t.Load(int3(clamp(q + int2(0, 1), int2(0, 0), m), 0)).xyz;
	float3 d = t.Load(int3(clamp(q + int2(1, 1), int2(0, 0), m), 0)).xyz;
	return lerp(lerp(a, b, f.x), lerp(cc, d, f.x), f.y);
}

struct SP_Low_Uniforms {
	float2 eps;
	float  scale;
	float  _p;
	float4 k;
};

cbuffer SP_Low_CB : register(b0) { SP_Low_Uniforms lou; };
Texture2D<float4> al_src : register(t32);
RWTexture2D<float4> al_dst : register(u33);
Texture2D<float4> al_low : register(t34);

// Stage 7 with a low-resolution blur: src -> dst.
[numthreads(16, 16, 1)]
void sp_acut_low(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	if (any(gid >= sp_dim(al_dst))) return;
	float4 c = al_src.Load(int3(gid, 0));
	float3 b = sp_lowres(al_low, gid, lou.eps, lou.scale);
	al_dst[gid] = float4(c.xyz + lou.k.xyz * (c.xyz - b), c.w);
}

// ---------------------------------------------------------------------------
// Coarse field

Texture2D<float4> cm_src : register(t32);
RWByteAddressBuffer cm_out : register(u0);
groupshared uint cm_group;

// Max over the group (Metal: simd_max), one atomic per group.
[numthreads(16, 16, 1)]
void sp_coarse_max(uint3 id : SV_DispatchThreadID, uint li : SV_GroupIndex) {
	uint2 gid = id.xy;
	if (li == 0) cm_group = 0;
	GroupMemoryBarrierWithGroupSync();
	float m = 0.0;
	if (all(gid < sp_dim(cm_src))) m = max(sp_max3(cm_src.Load(int3(gid, 0)).xyz), 0.0);
	InterlockedMax(cm_group, asuint(m));
	GroupMemoryBarrierWithGroupSync();
	if (li == 0) cm_out.InterlockedMax(0, cm_group);
}

struct SP_Prep_Uniforms {
	float vignette;
	float aspect;
	float boost; // EV
	float _pad;
};

cbuffer SP_Prep_CB : register(b0) { SP_Prep_Uniforms pru; };
Texture2D<float4> cp_src : register(t32);
RWTexture2D<float4> cp_hb : register(u34);
ByteAddressBuffer cp_mx : register(t1);

// hb: vignetted exposure with the highlight boost on clipped sources.
[numthreads(16, 16, 1)]
void sp_coarse_prep(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	uint2 size = sp_dim(cp_src);
	if (any(gid >= size)) return;
	float3 s = max(cp_src.Load(int3(gid, 0)).xyz, 0.0);
	float2 uv = (float2(gid) + 0.5) / float2(size);
	float3 h = s * sp_vignette(uv, pru.aspect, pru.vignette);
	float M = asfloat(cp_mx.Load(0));
	float clip = M > 0.0 ? smoothstep(0.85 * M, 0.98 * M, sp_max3(s)) : 0.0;
	cp_hb[gid] = float4(h * exp2(pru.boost * clip), 0.0);
}

struct SP_Optics_Uniforms {
	float4 w[8];   // per-layer weight of each wide component
	uint   count;
	float  removed; // direct fraction taken by the wide components
	float2 _pad;
};

cbuffer SP_Optics_CB : register(b0) { SP_Optics_Uniforms opu; };
Texture2D<float4> op_hb : register(t32);
RWTexture2D<float4> op_optics : register(u33);
RWTexture2D<float4> op_hopt : register(u34);
Texture2D<float4> op_comp[8] : register(t35);

// Sums the blurred wide components (each at its own pyramid level).
[numthreads(16, 16, 1)]
void sp_optics(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	uint2 size = sp_dim(op_hb);
	if (any(gid >= size)) return;
	float2 uv = (float2(gid) + 0.5) / float2(size);
	float3 add = 0.0;
	[unroll] for (uint i = 0; i < 8; i++) {
		if (i < opu.count) add += op_comp[i].SampleLevel(smp, uv, 0).xyz * opu.w[i].xyz;
	}
	op_optics[gid] = float4(add, 0.0);
	op_hopt[gid] = float4((1.0 - opu.removed) * op_hb.Load(int3(gid, 0)).xyz + add, 0.0);
}

struct SP_Hal_Uniforms {
	int    radius;
	uint   rank;
	float2 _pad;
	float4 amount; // per-layer halation fraction a_i
};

cbuffer SP_Hal_CB : register(b0) { SP_Hal_Uniforms hau; };
Texture2D<float4> hh_src : register(t32);
RWTexture2DArray<float4> hh_dst : register(u33); // RGBA16Float slices
ByteAddressBuffer hal_v : register(t1);           // float per tap

// Rank-k separable halation: horizontal pass into k slices. Taps for a rank
// known at compile time (the accumulators stay in registers).
void sp_hal_h_taps(const uint RANK, int R, int2 size, uint2 gid) {
	int n = 2 * R + 1;
	float3 a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0, a4 = 0.0, a5 = 0.0, a6 = 0.0, a7 = 0.0;
	for (int i = -R; i <= R; i++) {
		int x = int(gid.x) + i;
		if (x < 0 || x >= size.x) continue;
		float3 s = hh_src.Load(int3(x, gid.y, 0)).xyz;
		int t = i + R;
		a0 += s * sp_w1(hal_v, t);
		if (RANK > 1) a1 += s * sp_w1(hal_v, n + t);
		if (RANK > 2) a2 += s * sp_w1(hal_v, 2 * n + t);
		if (RANK > 3) a3 += s * sp_w1(hal_v, 3 * n + t);
		if (RANK > 4) a4 += s * sp_w1(hal_v, 4 * n + t);
		if (RANK > 5) a5 += s * sp_w1(hal_v, 5 * n + t);
		if (RANK > 6) a6 += s * sp_w1(hal_v, 6 * n + t);
		if (RANK > 7) a7 += s * sp_w1(hal_v, 7 * n + t);
	}
	hh_dst[uint3(gid, 0)] = float4(sp_h3(a0), 0.0);
	if (RANK > 1) hh_dst[uint3(gid, 1)] = float4(sp_h3(a1), 0.0);
	if (RANK > 2) hh_dst[uint3(gid, 2)] = float4(sp_h3(a2), 0.0);
	if (RANK > 3) hh_dst[uint3(gid, 3)] = float4(sp_h3(a3), 0.0);
	if (RANK > 4) hh_dst[uint3(gid, 4)] = float4(sp_h3(a4), 0.0);
	if (RANK > 5) hh_dst[uint3(gid, 5)] = float4(sp_h3(a5), 0.0);
	if (RANK > 6) hh_dst[uint3(gid, 6)] = float4(sp_h3(a6), 0.0);
	if (RANK > 7) hh_dst[uint3(gid, 7)] = float4(sp_h3(a7), 0.0);
}

[numthreads(16, 16, 1)]
void sp_hal_h(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	int2 size = int2(sp_dim(hh_src));
	if (any(int2(gid) >= size)) return;
	int R = hau.radius;
	switch (hau.rank) {
	case 1: sp_hal_h_taps(1, R, size, gid); break;
	case 2: sp_hal_h_taps(2, R, size, gid); break;
	case 3: sp_hal_h_taps(3, R, size, gid); break;
	case 4: sp_hal_h_taps(4, R, size, gid); break;
	case 5: sp_hal_h_taps(5, R, size, gid); break;
	case 6: sp_hal_h_taps(6, R, size, gid); break;
	case 7: sp_hal_h_taps(7, R, size, gid); break;
	default: sp_hal_h_taps(8, R, size, gid); break;
	}
}

Texture2DArray<float4> hv_src : register(t32);
RWTexture2D<float4> hv_dst : register(u33);

// Vertical pass; v holds lambda_k * v_k.
[numthreads(16, 16, 1)]
void sp_hal_v(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	int2 size = int2(sp_dim(hv_src));
	if (any(int2(gid) >= size)) return;
	int n = 2 * hau.radius + 1;
	float3 acc = 0.0;
	for (int i = -hau.radius; i <= hau.radius; i++) {
		int y = int(gid.y) + i;
		if (y < 0 || y >= size.y) continue;
		for (uint k = 0; k < hau.rank; k++) acc += hv_src.Load(int4(gid.x, y, k, 0)).xyz * sp_w1(hal_v, int(k) * n + i + hau.radius);
	}
	hv_dst[gid] = float4(max(acc, 0.0) * hau.amount.xyz, 0.0);
}

struct SP_Hal_Mix_Uniforms {
	float sat;  // halation_saturation: 1 = neutral
	uint  aura; // 1: add the aura texture
	uint2 _pad;
};

cbuffer SP_HalMix_CB : register(b0) { SP_Hal_Mix_Uniforms hmu; };
Texture2D<float4> hm_hal : register(t32);
Texture2D<float4> hm_aura : register(t33);
RWTexture2D<float4> hm_dst : register(u34);

// Halation plus aura on the halation grid. Saturation scales the deviation
// of the three layers from their mean; 0 gives a neutral halo.
[numthreads(16, 16, 1)]
void sp_hal_mix(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	uint2 size = sp_dim(hm_dst);
	if (any(gid >= size)) return;
	float3 h = hm_hal.Load(int3(gid, 0)).xyz;
	if (hmu.aura != 0) {
		float2 uv = (float2(gid) + 0.5) / float2(size);
		h += hm_aura.SampleLevel(smp, uv, 0.0).xyz;
	}
	if (hmu.sat != 1.0) {
		float m = (h.x + h.y + h.z) / 3.0;
		h = max(m + (h - m) * hmu.sat, 0.0);
	}
	hm_dst[gid] = float4(h, 0.0);
}

// ---------------------------------------------------------------------------
// Stage 2 + 4 at working resolution

struct SP_Scatter_Uniforms {
	int  radius;
	uint slices;
	uint2 _pad;
};

cbuffer SP_Scatter_CB : register(b0) { SP_Scatter_Uniforms scu; };
Texture2D<float4> sc_src : register(t32);
RWTexture2DArray<float4> sc_dst : register(u33);
ByteAddressBuffer sc_w : register(t1);

// Horizontal pass of the fine PSF components (per-layer weights per slice).
[numthreads(16, 16, 1)]
void sp_scatter_h(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	int2 size = int2(sp_dim(sc_src));
	if (any(int2(gid) >= size)) return;
	int n = scu.radius + 1;
	float3 a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0, a4 = 0.0;
	for (int i = -scu.radius; i <= scu.radius; i++) {
		int x = clamp(int(gid.x) + i, 0, size.x - 1);
		float3 s = sc_src.Load(int3(x, gid.y, 0)).xyz;
		int a = abs(i);
		a0 += s * sp_w3(sc_w, a);
		if (scu.slices > 1) a1 += s * sp_w3(sc_w, n + a);
		if (scu.slices > 2) a2 += s * sp_w3(sc_w, 2 * n + a);
		if (scu.slices > 3) a3 += s * sp_w3(sc_w, 3 * n + a);
		if (scu.slices > 4) a4 += s * sp_w3(sc_w, 4 * n + a);
	}
	sc_dst[uint3(gid, 0)] = float4(sp_h3(a0), 0.0);
	if (scu.slices > 1) sc_dst[uint3(gid, 1)] = float4(sp_h3(a1), 0.0);
	if (scu.slices > 2) sc_dst[uint3(gid, 2)] = float4(sp_h3(a2), 0.0);
	if (scu.slices > 3) sc_dst[uint3(gid, 3)] = float4(sp_h3(a3), 0.0);
	if (scu.slices > 4) sc_dst[uint3(gid, 4)] = float4(sp_h3(a4), 0.0);
}

struct SP_Exposure_Uniforms {
	float2 origin;   // region origin, working px of the oriented frame
	float  scale;    // working px per source px
	float  vignette;
	float2 frame_px; // source px
	float  aspect;
	float  direct;   // weight of the unblurred image when there is no scatter pass
	float4 norm;     // 1 / (1 + a_i)
	int    radius;
	uint   slices;   // 0: no scatter pass
	uint   use_src;  // read the unblurred image and alpha from src
	uint   wide;     // wide parts from pyramid levels (textures 5, 6)
	float4 wide_w[2];   // per-layer weights
	float4 wide_low[2]; // eps.xy, scale
};

cbuffer SP_Exposure_CB : register(b0) { SP_Exposure_Uniforms exu; };
Texture2D<float4> ex_src : register(t32);
Texture2DArray<float4> ex_tmpa : register(t33);
RWTexture2D<float4> ex_h : register(u34);
Texture2D<float4> ex_optics : register(t35);
Texture2D<float4> ex_hal : register(t36);
Texture2D<float4> ex_self : register(t52); // Windows: copy of h when use_src == 0
ByteAddressBuffer ex_w : register(t1);

[numthreads(16, 16, 1)]
void sp_exposure(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	int2 size = int2(sp_dim(ex_h));
	if (any(int2(gid) >= size)) return;
	float4 cur = exu.use_src != 0 ? ex_src.Load(int3(gid, 0)) : ex_self.Load(int3(gid, 0));
	float3 s;
	if (exu.slices == 0) {
		s = cur.xyz * exu.direct;
	} else {
		int n = exu.radius + 1;
		s = 0.0;
		for (int i = -exu.radius; i <= exu.radius; i++) {
			int y = clamp(int(gid.y) + i, 0, size.y - 1);
			int a = abs(i);
			for (uint k = 0; k < exu.slices; k++) s += ex_tmpa.Load(int4(gid.x, y, k, 0)).xyz * sp_w3(ex_w, int(k) * n + a);
		}
	}
	float2 uv = (exu.origin + float2(gid) + 0.5) / exu.scale / exu.frame_px;
	// Outside the frame (film border) the coarse fields hold the edge value:
	// fade it out over 1.5 % of the long side instead of a smear.
	float2 out_px = max(max(-uv, uv - 1.0), 0.0) * exu.frame_px;
	float fade = exp(-length(out_px) / (0.015 * max(exu.frame_px.x, exu.frame_px.y)));
	float3 o = max(s, 0.0) * sp_vignette(uv, exu.aspect, exu.vignette) + (ex_optics.SampleLevel(smp, uv, 0).xyz + ex_hal.SampleLevel(smp, uv, 0).xyz) * fade;
	ex_h[gid] = float4(o * exu.norm.xyz, cur.w);
}

// ---------------------------------------------------------------------------
// Tiled separable convolution: one threadgroup loads a 16x16 tile with its
// apron once, runs the horizontal taps into threadgroup memory, then the
// vertical taps. Kernels are sums of rank-1 terms v_k v_k^T per layer.
//
// sp_tgm holds packed half3 (uint2 per texel) at the Metal offsets:
// tin (16 + 2R)² texels, then rank * (16 + 2R) * 16 texels (hres); in
// sp_grain also the impulse cells and noise planes (same bytes as Metal).

#define SP_TILE 16
#define SP_TILE_R_MAX 8
#define SP_GRAIN_CELLS_MAX 1296
#define SP_GA 18 // tile + 1 pixel apron
// max(exposure tile R 8 rank 3 = 5120, grain cells 1296 * 3 + 2 planes 18² * 2 = 5184)
#define SP_TGM_UINTS 5184

groupshared uint sp_tgm[SP_TGM_UINTS];

void sp_ts(int i, float3 v) {
	uint2 p = sp_pack3(v);
	sp_tgm[2 * i] = p.x;
	sp_tgm[2 * i + 1] = p.y;
}
float3 sp_tl(int i) { return sp_unpack3(uint2(sp_tgm[2 * i], sp_tgm[2 * i + 1])); }

struct SP_Acut_Uniforms {
	int    radius;
	uint   _p0, _p1, _p2;
	float4 k;
};

void sp_tile_load(Texture2D<float4> src, int2 o, int R, uint2 lid) {
	int2 size = int2(sp_dim(src));
	int side = SP_TILE + 2 * R;
	// 2D steps over the apron (no integer division per texel).
	for (int y = int(lid.y); y < side; y += SP_TILE) {
		int qy = clamp(o.y - R + y, 0, size.y - 1);
		for (int x = int(lid.x); x < side; x += SP_TILE) {
			int qx = clamp(o.x - R + x, 0, size.x - 1);
			sp_ts(y * side + x, src.Load(int3(qx, qy, 0)).xyz);
		}
	}
}

// Horizontal taps of rank k into hres[k], rows of the apron, 16 columns.
void sp_tile_h(ByteAddressBuffer w, int R, uint rank, uint li) {
	int side = SP_TILE + 2 * R;
	int n = R + 1;
	int plane = side * SP_TILE;
	int hres = side * side;
	for (int i = int(li); i < plane; i += SP_TILE * SP_TILE) {
		int y = int(uint(i) / SP_TILE), x = int(uint(i) % SP_TILE);
		float3 a0 = 0.0, a1 = 0.0, a2 = 0.0;
		for (int t = -R; t <= R; t++) {
			float3 v = sp_tl(y * side + x + R + t);
			int a = abs(t);
			a0 += v * sp_w3(w, a);
			if (rank > 1) a1 += v * sp_w3(w, n + a);
			if (rank > 2) a2 += v * sp_w3(w, 2 * n + a);
		}
		sp_ts(hres + i, a0);
		if (rank > 1) sp_ts(hres + plane + i, a1);
		if (rank > 2) sp_ts(hres + 2 * plane + i, a2);
	}
}

float3 sp_tile_v(ByteAddressBuffer w, int R, uint rank, uint2 lid) {
	int side = SP_TILE + 2 * R;
	int n = R + 1;
	int plane = side * SP_TILE;
	int hres = side * side;
	float3 s = 0.0;
	for (int t = -R; t <= R; t++) {
		int i = (int(lid.y) + R + t) * SP_TILE + int(lid.x);
		int a = abs(t);
		s += sp_tl(hres + i) * sp_w3(w, a);
		if (rank > 1) s += sp_tl(hres + plane + i) * sp_w3(w, n + a);
		if (rank > 2) s += sp_tl(hres + 2 * plane + i) * sp_w3(w, 2 * n + a);
	}
	return s;
}

// Same as sp_tile_h / sp_tile_v with the radius and rank fixed at compile
// time (unrolled taps, weights in registers); same sums in the same order.
void sp_tile_h_t(const int R, const uint RANK, ByteAddressBuffer w, uint li) {
	const int side = SP_TILE + 2 * R;
	const int n = R + 1;
	const int plane = side * SP_TILE;
	const int hres = side * side;
	float3 w0[SP_TILE_R_MAX + 1], w1[SP_TILE_R_MAX + 1], w2[SP_TILE_R_MAX + 1];
	[unroll] for (int a0i = 0; a0i < n; a0i++) {
		w0[a0i] = sp_w3(w, a0i);
		w1[a0i] = 0.0;
		w2[a0i] = 0.0;
		if (RANK > 1) w1[a0i] = sp_w3(w, n + a0i);
		if (RANK > 2) w2[a0i] = sp_w3(w, 2 * n + a0i);
	}
	for (int i = int(li); i < plane; i += SP_TILE * SP_TILE) {
		int y = int(uint(i) / SP_TILE), x = int(uint(i) % SP_TILE);
		float3 a0 = 0.0, a1 = 0.0, a2 = 0.0;
		[unroll] for (int t = -R; t <= R; t++) {
			float3 v = sp_tl(y * side + x + R + t);
			int a = t < 0 ? -t : t;
			a0 = mad(v, w0[a], a0);
			if (RANK > 1) a1 = mad(v, w1[a], a1);
			if (RANK > 2) a2 = mad(v, w2[a], a2);
		}
		sp_ts(hres + i, a0);
		if (RANK > 1) sp_ts(hres + plane + i, a1);
		if (RANK > 2) sp_ts(hres + 2 * plane + i, a2);
	}
}

float3 sp_tile_v_t(const int R, const uint RANK, ByteAddressBuffer w, uint2 lid) {
	const int side = SP_TILE + 2 * R;
	const int n = R + 1;
	const int plane = side * SP_TILE;
	const int hres = side * side;
	float3 s = 0.0;
	[unroll] for (int t = -R; t <= R; t++) {
		int i = (int(lid.y) + R + t) * SP_TILE + int(lid.x);
		int a = t < 0 ? -t : t;
		s = mad(sp_tl(hres + i), sp_w3(w, a), s);
		if (RANK > 1) s = mad(sp_tl(hres + plane + i), sp_w3(w, n + a), s);
		if (RANK > 2) s = mad(sp_tl(hres + 2 * plane + i), sp_w3(w, 2 * n + a), s);
	}
	return s;
}

cbuffer SP_ExposureT_CB : register(b0) { SP_Exposure_Uniforms etu; };
Texture2D<float4> et_h : register(t32);
RWTexture2D<float4> et_dst : register(u33);
Texture2D<float4> et_optics : register(t35);
Texture2D<float4> et_hal : register(t36);
Texture2D<float4> et_wide0 : register(t37);
Texture2D<float4> et_wide1 : register(t38);
ByteAddressBuffer et_wh : register(t1);
ByteAddressBuffer et_wv : register(t2);

// Stage 2 + 4 tiled: h -> dst (the caller copies dst back into h).
// Radius <= 8, rank <= 3 (the host checks both).
[numthreads(16, 16, 1)]
void sp_exposure_tile(uint3 tg : SV_GroupID, uint3 lid3 : SV_GroupThreadID) {
	uint2 lid = lid3.xy;
	uint li = lid.y * SP_TILE + lid.x;
	int2 o = int2(tg.xy) * SP_TILE;
	int R = min(etu.radius, SP_TILE_R_MAX);
	uint rank = min(etu.slices, 3u);
	sp_tile_load(et_h, o, R, lid);
	GroupMemoryBarrierWithGroupSync();
	// Radius 3 (the fit view, sub-pixel PSFs) unrolled.
	float3 s;
	switch (R * 4 + int(rank)) {
	case 3 * 4 + 1:
		sp_tile_h_t(3, 1, et_wh, li);
		GroupMemoryBarrierWithGroupSync();
		s = sp_tile_v_t(3, 1, et_wv, lid);
		break;
	case 3 * 4 + 2:
		sp_tile_h_t(3, 2, et_wh, li);
		GroupMemoryBarrierWithGroupSync();
		s = sp_tile_v_t(3, 2, et_wv, lid);
		break;
	case 3 * 4 + 3:
		sp_tile_h_t(3, 3, et_wh, li);
		GroupMemoryBarrierWithGroupSync();
		s = sp_tile_v_t(3, 3, et_wv, lid);
		break;
	default:
		sp_tile_h(et_wh, R, rank, li);
		GroupMemoryBarrierWithGroupSync();
		s = sp_tile_v(et_wv, R, rank, lid);
		break;
	}
	uint2 gid = uint2(o) + lid;
	if (any(gid >= sp_dim(et_dst))) return;
	if (etu.wide > 0) s += etu.wide_w[0].xyz * sp_lowres(et_wide0, gid, etu.wide_low[0].xy, etu.wide_low[0].z);
	if (etu.wide > 1) s += etu.wide_w[1].xyz * sp_lowres(et_wide1, gid, etu.wide_low[1].xy, etu.wide_low[1].z);
	float2 uv = (etu.origin + float2(gid) + 0.5) / etu.scale / etu.frame_px;
	float3 r = max(s, 0.0) * sp_vignette(uv, etu.aspect, etu.vignette) + et_optics.SampleLevel(smp, uv, 0).xyz + et_hal.SampleLevel(smp, uv, 0).xyz;
	et_dst[gid] = float4(r * etu.norm.xyz, et_h.Load(int3(gid, 0)).w);
}

cbuffer SP_Acut_CB : register(b0) { SP_Acut_Uniforms acu; };
Texture2D<float4> at_d : register(t32);
RWTexture2D<float4> at_dst : register(u33);
ByteAddressBuffer at_w : register(t1);

// Stage 7 tiled: D' = D + k (D - G * D), d -> dst. Radius <= 8.
[numthreads(16, 16, 1)]
void sp_acut_tile(uint3 tg : SV_GroupID, uint3 lid3 : SV_GroupThreadID) {
	uint2 lid = lid3.xy;
	uint li = lid.y * SP_TILE + lid.x;
	int2 o = int2(tg.xy) * SP_TILE;
	int R = min(acu.radius, SP_TILE_R_MAX);
	sp_tile_load(at_d, o, R, lid);
	GroupMemoryBarrierWithGroupSync();
	// The blur runs in half (error about k * 1e-3 D); D itself stays float.
	sp_tile_h(at_w, R, 1, li);
	GroupMemoryBarrierWithGroupSync();
	float3 b = sp_tile_v(at_w, R, 1, lid);
	uint2 gid = uint2(o) + lid;
	if (any(gid >= sp_dim(at_dst))) return;
	float4 c = at_d.Load(int3(gid, 0));
	at_dst[gid] = float4(c.xyz + acu.k.xyz * (c.xyz - b), c.w);
}

// ---------------------------------------------------------------------------
// Stage 7: adjacency D' = D + k (D - G * D), vertical pass "in place".
// Windows: D comes from texture 20 (a copy of d), d is write only.

Texture2D<float4> ac_src : register(t32);
RWTexture2D<float4> ac_d : register(u33);
Texture2D<float4> ac_self : register(t52);

[numthreads(16, 16, 1)]
void sp_acut(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	int2 size = int2(sp_dim(ac_d));
	if (any(int2(gid) >= size)) return;
	float3 b = 0.0;
	for (int i = -acu.radius; i <= acu.radius; i++) {
		int y = clamp(int(gid.y) + i, 0, size.y - 1);
		b += ac_src.Load(int3(gid.x, y, 0)).xyz * sp_w3(at_w, abs(i));
	}
	float4 c = ac_self.Load(int3(gid, 0));
	ac_d[gid] = float4(c.xyz + acu.k.xyz * (c.xyz - b), c.w);
}

// ---------------------------------------------------------------------------
// Stage 8: grain. Four fields per layer: fast, mid, slow sub-layers and clumps.
// Each is a zero-mean field in film µm with a Gaussian dye cloud kernel and
// low-frequency Wiener spectrum W(0) = G² (Selwyn constant G, D·µm). The
// field functions return noise with W(0) = 1 as seen by the pixel:
// - small footprints: sparse convolution noise on a jittered lattice (one cloud
//   per cell) through a Gaussian footprint sigma_p² = w² / 4π (the pixel area);
// - large footprints: independent pixel values (a box-filtered white field) on
//   a film-µm lattice of about pixel size, shaped by the cloud spectrum with a
//   3x3 band-limited filter.

struct SP_Grain_Uniforms {
	float2 origin;   // working px of the oriented frame
	float  um_per_px;
	uint   seed;
	float4 cell;     // lattice cell µm per field (fast, mid, slow, clump); 0 = off
	float4 sigma;    // dye cloud sigma µm per field
	float4 dsq;      // d² share weights of the sub-layers (fast, mid, slow), w = clump share of G²
	float4 gain;     // per-layer amplitude, w = colour (layer independence)
	float4 kappa;    // 48 µm aperture variance / (W(0) / A48) per field
	float4 h1;       // side tap of the 3x3 filter per field (large footprints)
	float4 q;        // variance factor of that filter, (h0² + 2 h1²)²
	float4 acut_k;   // stage 7 amount per layer
	float  d_max;    // density range of the table
	uint   use_sub;  // sub texture holds the fast share per layer
	uint   use_src;  // read D from src (else from texture 20 on Windows)
	uint   gc_cap;   // impulse cells that fit the threadgroup memory
	int    acut_r;   // stage 7 radius (0 = off)
	uint   merged;   // shared white field: 0 off, 1 unshaped, 2 shaped (planes)
	uint   acut_low; // stage 7 from the low-resolution blur (texture 3)
	uint   _pad;
	float4 low;      // eps.xy, scale (pyramid level grid)
	float4 tail;     // granule tails: p bright, p dark, mean, 1 / sd (w = 0: off)
};

#define SP_TABLE_N 64

// Table row per layer and density: x = G (D·µm), yzw = fast, mid, slow share.
float4 sp_grain_row(ByteAddressBuffer t, int layer, float D, float d_max) {
	float x = clamp(D / d_max, 0.0, 1.0) * float(SP_TABLE_N - 1);
	int i = min(int(x), SP_TABLE_N - 2);
	float f = x - float(i);
	return lerp(sp_w4(t, layer * SP_TABLE_N + i), sp_w4(t, layer * SP_TABLE_N + i + 1), f);
}

// Granule tails: sign(z) |z|^p with p per side, mean and variance renormalised
// for a unit Gaussian z, so the RMS stays put. Off when t.w is 0.
float sp_grain_tail(float z, float4 t) {
	if (t.w <= 0.0) return z;
	float f = z > 0.0 ? pow(z, t.x) : -pow(-z, t.y);
	return (f - t.z) * t.w;
}

float3 sp_white_at(float2 x, float cl, uint seed, uint key, float4 tail) {
	int2 i = int2(floor(x / cl));
	uint4 h = sp_pcg4d(uint4(uint(i.x), uint(i.y), seed ^ 0x9e3779b9u, key));
	return float3(sp_grain_tail(sp_gauss(h.y), tail), sp_grain_tail(sp_gauss(h.z), tail), sp_grain_tail(sp_gauss(h.w), tail));
}

// Impulse of a lattice cell: jittered position (µm) and B, G, R amplitudes.
// Packed as Metal's half2 jitter and half4 amplitude in threadgroup memory.
void sp_impulse(int2 cell, uint seed, uint key, float4 tail, out uint jit, out uint2 a) {
	uint4 h = sp_pcg4d(uint4(uint(cell.x), uint(cell.y), seed, key));
	float2 j = float2(float(h.x & 0xffffu), float(h.x >> 16)) * (1.0 / 65536.0);
	jit = f32tof16(j.x) | (f32tof16(j.y) << 16);
	a = sp_pack3(float3(sp_grain_tail(sp_gauss(h.y), tail), sp_grain_tail(sp_gauss(h.z), tail), sp_grain_tail(sp_gauss(h.w), tail)));
}
float2 sp_unjit(uint j) { return float2(f16tof32(j), f16tof32(j >> 16)); }

// Sparse part of field s as the pixel sees it (W(0) = 1 at weight 1 - t).
// Every thread of the group calls this with the same arguments except x, so
// the barriers are uniform. Cells: cjit at uint 0, camp at uint cap.
float3 sp_field_sparse(int cap, float2 x, int2 o, float2 origin, float w, float se2,
                       float c, uint seed, uint key, uint li, float4 tail) {
	float R = 2.5 * sqrt(se2);
	float2 x0 = (origin + float2(o) + 0.5) * w - R;
	float2 x1 = (origin + float2(o) + float(SP_TILE) - 0.5) * w + R;
	int2 c0 = int2(floor(x0 / c));
	int2 c1 = int2(floor(x1 / c));
	int nb = int(ceil((float(SP_TILE - 1) * w + 2.0 * R) / c)) + 2;
	int2 pc0 = int2(floor((x - R) / c));
	int2 pc1 = min(int2(floor((x + R) / c)), pc0 + 6);
	float inv = -0.5 / se2;
	float3 acc = 0.0;
	if (nb * nb <= cap) {
		int nx = c1.x - c0.x + 1;
		int ncell = nx * (c1.y - c0.y + 1);
		GroupMemoryBarrierWithGroupSync();
		for (int i = int(li); i < ncell; i += SP_TILE * SP_TILE) {
			uint jit;
			uint2 am;
			sp_impulse(c0 + int2(uint(i) % uint(nx), uint(i) / uint(nx)), seed, key, tail, jit, am);
			sp_tgm[i] = jit;
			sp_tgm[cap + 2 * i] = am.x;
			sp_tgm[cap + 2 * i + 1] = am.y;
		}
		GroupMemoryBarrierWithGroupSync();
		for (int j = pc0.y; j <= pc1.y; j++) {
			for (int i2 = pc0.x; i2 <= pc1.x; i2++) {
				int k = (j - c0.y) * nx + (i2 - c0.x);
				float2 dv = x - (float2(i2, j) + sp_unjit(sp_tgm[k])) * c;
				acc += exp(dot(dv, dv) * inv) * sp_unpack3(uint2(sp_tgm[cap + 2 * k], sp_tgm[cap + 2 * k + 1]));
			}
		}
	} else {
		for (int j = pc0.y; j <= pc1.y; j++) {
			for (int i2 = pc0.x; i2 <= pc1.x; i2++) {
				uint jit;
				uint2 am;
				sp_impulse(int2(i2, j), seed, key, tail, jit, am);
				float2 dv = x - (float2(i2, j) + sp_unjit(jit)) * c;
				acc += exp(dot(dv, dv) * inv) * sp_unpack3(am);
			}
		}
	}
	// Unit variance is c / sqrt(pi se2); W(0) = 1 needs another 1 / sqrt(4 pi se2).
	return acc * (c / (2.0 * SP_PI * se2));
}

// 3-tap side weight with variance factor a = (h0² + 2 h1²) per axis.
float3 sp_tap_from_var(float3 a) {
	return clamp((4.0 - sqrt(max(16.0 - 24.0 * (1.0 - a), 0.0))) / 12.0, 0.0, 0.25);
}

cbuffer SP_Grain_CB : register(b0) { SP_Grain_Uniforms gru; };
RWTexture2D<float4> gr_d : register(u32);
Texture2D<float4> gr_sub : register(t33);
Texture2D<float4> gr_src : register(t34);
Texture2D<float4> gr_low : register(t35);
Texture2D<float4> gr_self : register(t52); // Windows: copy of d when use_src == 0
ByteAddressBuffer gr_table : register(t1);
ByteAddressBuffer gr_acut_w : register(t2);

// Stage 7 (adjacency, when acut_r > 0) and stage 8 in one pass: src -> d.
// Threadgroup memory: the stage 7 tile first, reused for the grain cells and
// noise planes after it.
[numthreads(16, 16, 1)]
void sp_grain(uint3 tg : SV_GroupID, uint3 lid3 : SV_GroupThreadID) {
	uint2 lid = lid3.xy;
	int cap = min(int(gru.gc_cap), SP_GRAIN_CELLS_MAX);
	int xi0 = cap * 3;              // uint offsets of the two noise planes
	int xi1 = xi0 + SP_GA * SP_GA * 2;
	uint li = lid.y * SP_TILE + lid.x;
	int2 o = int2(tg.xy) * SP_TILE;
	uint2 gid = uint2(o) + lid;
	bool inside = all(gid < sp_dim(gr_d));
	float4 cur = 0.0;
	if (inside) cur = gru.use_src != 0 ? gr_src.Load(int3(gid, 0)) : gr_self.Load(int3(gid, 0));
	float3 D = cur.xyz;
	if (gru.acut_r > 0) {
		int R = min(gru.acut_r, SP_TILE_R_MAX);
		sp_tile_load(gr_src, o, R, lid);
		GroupMemoryBarrierWithGroupSync();
		sp_tile_h(gr_acut_w, R, 1, li);
		GroupMemoryBarrierWithGroupSync();
		float3 blur = sp_tile_v(gr_acut_w, R, 1, lid);
		D += gru.acut_k.xyz * (D - blur);
	} else if (gru.acut_low != 0 && inside) {
		D += gru.acut_k.xyz * (D - sp_lowres(gr_low, gid, gru.low.xy, gru.low.z));
	}
	float w = gru.um_per_px;
	float2 x = (gru.origin + float2(gid) + 0.5) * w;
	float sp2 = w * w * (0.25 / SP_PI);

	// Per-layer G of each field at this density; the aperture factor keeps the
	// 48 µm granularity at the datasheet value.
	float3 Gf, Gm, Gs, Gc;
	float3 fsub = gru.use_sub != 0 && inside ? gr_sub.Load(int3(gid, 0)).xyz : float3(-1.0, -1.0, -1.0);
	[unroll] for (int i = 0; i < 3; i++) {
		float4 row = sp_grain_row(gr_table, i, D[i], gru.d_max);
		float3 shr = row.yzw;
		if (fsub[i] >= 0.0) {
			float rest = shr.y + shr.z;
			float f = saturate(fsub[i]);
			shr = rest > 0.0 ? float3(f, (1.0 - f) * shr.y / rest, (1.0 - f) * shr.z / rest) : float3(1.0, 0.0, 0.0);
		}
		float3 wt = shr * gru.dsq.xyz;
		float tot = wt.x + wt.y + wt.z;
		float3 g2 = (tot > 0.0 ? wt / tot : float3(0.0, 1.0, 0.0)) * (1.0 - gru.dsq.w);
		float k = dot(g2, gru.kappa.xyz) + gru.dsq.w * gru.kappa.w;
		float G2 = row.x * row.x / max(k, 1e-3);
		float3 gs = sqrt(g2 * G2);
		Gf[i] = gs.x;
		Gm[i] = gs.y;
		Gs[i] = gs.z;
		Gc[i] = sqrt(G2 * gru.dsq.w);
	}

	float c_mix = gru.gain.w;
	float c_norm = rsqrt(max(c_mix * c_mix + (1.0 - c_mix) * (1.0 - c_mix), 1e-6));
	float3 total = 0.0;
	// White parts of all fields share one plane of independent pixel values;
	// the per-layer 3-tap shaping keeps both W(0) and the variance.
	float3 var_w = 0.0, var_q = 0.0;
	[unroll] for (uint s = 0; s < 4; s++) {
		float c = gru.cell[s];
		if (c <= 0.0) continue;
		float3 G = s == 0 ? Gf : s == 1 ? Gm : s == 2 ? Gs : Gc;
		// Cells up to 1.5 px show no structure: the shaped white plane (PF2).
		float t = smoothstep(0.5, 0.67, w / c);
		var_w += G * G * t;
		var_q += G * G * (t * gru.q[s]);
		if (t >= 1.0) continue;
		float sk = gru.sigma[s];
		float3 n = sp_field_sparse(cap, x, o, gru.origin, w, sk * sk + sp2, c, gru.seed, s * 0x01000193u + 17u, li, gru.tail) * sqrt(1.0 - t);
		n.x = (c_mix * n.x + (1.0 - c_mix) * n.y) * c_norm;
		n.z = (c_mix * n.z + (1.0 - c_mix) * n.y) * c_norm;
		total += n * G;
	}
	if (gru.merged != 0) {
		// Power-of-two µm lattice of about pixel size, octaves crossfaded.
		float l = log2(max(w, 1e-3));
		float L = floor(l);
		float b = 1.0 - smoothstep(0.0, 0.25, l - L);
		float cl = exp2(L);
		uint k0 = 0x2545f491u + uint(int(L) + 64) * 64u;
		uint k1 = 0x2545f491u + uint(int(L) + 63) * 64u;
		float3 n;
		if (gru.merged == 1u) {
			n = sp_white_at(x, cl, gru.seed, k0, gru.tail);
			if (b > 0.0) n = sqrt(1.0 - b) * n + sqrt(b) * sp_white_at(x, 0.5 * cl, gru.seed, k1, gru.tail);
		} else {
			GroupMemoryBarrierWithGroupSync();
			for (int i = int(li); i < SP_GA * SP_GA; i += SP_TILE * SP_TILE) {
				float2 xp = (gru.origin + float2(o - 1 + int2(uint(i) % SP_GA, uint(i) / SP_GA)) + 0.5) * w;
				uint2 p0 = sp_pack3(sp_white_at(xp, cl, gru.seed, k0, gru.tail));
				sp_tgm[xi0 + 2 * i] = p0.x;
				sp_tgm[xi0 + 2 * i + 1] = p0.y;
				if (b > 0.0) {
					uint2 p1 = sp_pack3(sp_white_at(xp, 0.5 * cl, gru.seed, k1, gru.tail));
					sp_tgm[xi1 + 2 * i] = p1.x;
					sp_tgm[xi1 + 2 * i + 1] = p1.y;
				}
			}
			GroupMemoryBarrierWithGroupSync();
			float3 h1 = sp_tap_from_var(sqrt(var_w > 0.0 ? var_q / max(var_w, 1e-12) : float3(1.0, 1.0, 1.0)));
			float3 h0 = 1.0 - 2.0 * h1;
			float3 v0 = 0.0, v1 = 0.0;
			[unroll] for (int j = -1; j <= 1; j++) {
				[unroll] for (int i = -1; i <= 1; i++) {
					float3 wt = (i == 0 ? h0 : h1) * (j == 0 ? h0 : h1);
					int k = (int(lid.y) + 1 + j) * SP_GA + int(lid.x) + 1 + i;
					v0 += wt * sp_unpack3(uint2(sp_tgm[xi0 + 2 * k], sp_tgm[xi0 + 2 * k + 1]));
					if (b > 0.0) v1 += wt * sp_unpack3(uint2(sp_tgm[xi1 + 2 * k], sp_tgm[xi1 + 2 * k + 1]));
				}
			}
			n = b > 0.0 ? sqrt(1.0 - b) * v0 + sqrt(b) * v1 : v0;
		}
		n.x = (c_mix * n.x + (1.0 - c_mix) * n.y) * c_norm;
		n.z = (c_mix * n.z + (1.0 - c_mix) * n.y) * c_norm;
		total += n * sqrt(var_w) / w;
	}
	if (!inside) return;
	float3 outv = D + total * gru.gain.xyz;
	outv = max(outv, min(D, 0.0));
	gr_d[gid] = float4(outv, cur.w);
}

// High detail: filtered Boolean model (after Newson, Delon, Galerne 2017).
// Opaque disks at Poisson positions per sub-layer, intensity from Nutting's
// law, seen through a Gaussian (pixel footprint + dye cloud blur). Each disk
// absorbs its Gaussian-weighted coverage p_j and T = prod (1 - p_j); for
// Poisson centres E[T] = exp(-lambda pi r²), the Boolean model's mean, and
// the result has no Monte Carlo noise.

struct SP_Bool_Uniforms {
	float2 origin;
	float  um_per_px;
	uint   seed;
	float4 cell;    // cell µm per sub-layer (fast, mid, slow)
	float4 dsq;     // d² weights
	float4 gain;    // per-layer G multiplier (amount, size, push); w = 1: one silver image (layer G)
	float  d_max;
	float  blur_um; // extra Gaussian blur (cloud softness)
	uint   _p0;
	uint   use_src;
};

cbuffer SP_Bool_CB : register(b0) { SP_Bool_Uniforms bou; };

// Density of layer L from the Boolean model; Dc when the layer has no grain.
float sp_bool_layer(int L, float Dc, float2 x, float sf2) {
	float D = max(Dc, 0.0);
	float gL = L == 0 ? bou.gain.x : L == 1 ? bou.gain.y : bou.gain.z;
	if (D <= 0.0 || gL <= 0.0) return Dc;
	float4 row = sp_grain_row(gr_table, L, D, bou.d_max);
	row.x *= gL;
	float3 wt = row.yzw * bou.dsq.xyz;
	float tot = max(wt.x + wt.y + wt.z, 1e-9);
	float logT = 0.0;
	[unroll] for (int s = 0; s < 3; s++) {
		// Grain area from Nutting: G_s² = 0.4343 a_s D_s.
		float Ds = row[s + 1] * D;
		float Gs2 = row.x * row.x * wt[s] / tot;
		float a = Ds > 1e-6 ? Gs2 / (0.4343 * Ds) : 0.0;
		float c = bou.cell[s];
		if (a <= 0.0 || c <= 0.0) continue;
		float lam = Ds * 2.302585 / a;
		float r2 = a / SP_PI;
		float mean = lam * c * c;
		float e = exp(-mean);
		float p0 = 1.0 - exp(-r2 / (2.0 * sf2));
		float inv = -1.0 / (2.0 * sf2 + r2);
		float R = 3.0 * sqrt(sf2) + sqrt(r2);
		int2 c0 = int2(floor((x - R) / c));
		int2 c1 = int2(floor((x + R) / c));
		[loop] for (int j = c0.y; j <= c1.y; j++) {
			[loop] for (int i = c0.x; i <= c1.x; i++) {
				uint4 h = sp_pcg4d(uint4(uint(i), uint(j), bou.seed ^ uint(L * 3 + s) * 0x85ebca6bu, 0x27d4eb2du));
				// Poisson count by inversion.
				float uu = sp_u01(h.x);
				float pk = e, cdf = e;
				int n = 0;
				[loop] while (uu > cdf && n < 24) { n++; pk *= mean / float(n); cdf += pk; }
				[loop] for (int g = 0; g < n; g++) {
					uint4 hg = sp_pcg4d(h + uint4(uint(g) * 0x9e3779b9u, 1u, 2u, 3u));
					float2 dv = x - (float2(i, j) + float2(sp_u01(hg.x), sp_u01(hg.y))) * c;
					float p = p0 * exp(dot(dv, dv) * inv);
					logT += log(1.0 - min(p, 0.999));
				}
			}
		}
	}
	return -logT * 0.4342945;
}

[numthreads(16, 16, 1)]
void sp_grain_bool(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	if (any(gid >= sp_dim(gr_d))) return;
	float4 cur = bou.use_src != 0 ? gr_src.Load(int3(gid, 0)) : gr_self.Load(int3(gid, 0));
	float w = bou.um_per_px;
	float2 x = (bou.origin + float2(gid) + 0.5) * w;
	float sf2 = w * w * (0.25 / SP_PI) + bou.blur_um * bou.blur_um;
	float3 outv = cur.xyz;
	bool silver = bou.gain.w > 0.5;
	if (silver) {
		outv.y = sp_bool_layer(1, cur.y, x, sf2);
	} else {
		outv.x = sp_bool_layer(0, cur.x, x, sf2);
		outv.y = sp_bool_layer(1, cur.y, x, sf2);
		outv.z = sp_bool_layer(2, cur.z, x, sf2);
	}
	if (silver) outv = cur.xyz + (outv.y - cur.y);
	gr_d[gid] = float4(outv, cur.w);
}

// ---------------------------------------------------------------------------
// Film border mask. x: film material present (0 in perforations, notches and
// air), y: exposed image area, z: edge print exposure, w: opaque carrier.
// Positions are µm from the frame center as (along the film, across).

struct SP_Border_Uniforms {
	float4 geo;   // origin.xy (working px), scale, um per source px
	float4 frame; // frame_px.xy (source px), half image along, across (µm)
	float4 film;  // half film along (0 = roll), half film across (0 = none), gate blur, gate corner
	float4 perf;  // pitch (0 = none), hole along, hole across, corner radius
	float4 perf2; // film edge to hole, phase along, sides (1 or 2), notch depth
	float4 carr;  // carrier margin (0 = none), roughness, -, -
	float4 print; // edge print texture origin along, inner edge across, size along, band height
	uint4  flags; // kind, vertical, seed, notch code
	uint4  flags2; // edge print, -, -, -
};

float sp_rbox(float2 p, float2 b, float r) {
	float2 q = abs(p) - b + r;
	return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}

float sp_vnoise(float x, uint seed) {
	float i = floor(x);
	float f = x - i;
	float a = sp_u01(sp_pcg4d(uint4(uint(int(i)), seed, 7u, 11u)).x);
	float b = sp_u01(sp_pcg4d(uint4(uint(int(i) + 1), seed, 7u, 11u)).x);
	return lerp(a, b, f * f * (3.0 - 2.0 * f)) - 0.5;
}

float sp_rough(float x, uint seed) {
	return sp_vnoise(x / 900.0, seed) + 0.5 * sp_vnoise(x / 210.0, seed + 1u) + 0.25 * sp_vnoise(x / 47.0, seed + 2u);
}

cbuffer SP_Border_CB : register(b0) { SP_Border_Uniforms bdu; };
RWTexture2D<float4> bd_out : register(u32);
Texture2D<float4> bd_glyphs : register(t33);

[numthreads(16, 16, 1)]
void sp_border(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	if (any(gid >= sp_dim(bd_out))) return;
	uint kind = bdu.flags.x;
	float2 src = (bdu.geo.xy + float2(gid) + 0.5) / bdu.geo.z;
	float2 p = (src - bdu.frame.xy * 0.5) * bdu.geo.w;
	if (bdu.flags.y != 0) p = float2(p.y, -p.x);
	float aa = max(bdu.geo.w / bdu.geo.z, 1.0) * 0.5;
	float2 half_img = bdu.frame.zw;

	// Exposed frame: the soft shadow of the gate, slightly rounded corners.
	float df = sp_rbox(p, half_img, bdu.film.w);
	float notch = bdu.perf2.w;
	if (kind == 2u && notch > 0.0) {
		// 120 cameras (Hasselblad V) leave a V notch of exposure in the frame edge.
		float2 n = float2(p.x - half_img.x * 0.42, -p.y - half_img.y);
		df = min(df, max(abs(n.x) * 1.4 + n.y - notch, -n.y - bdu.film.z));
	}
	float exposed = 1.0 - smoothstep(-bdu.film.z, bdu.film.z, df);

	float film = 1.0;
	if (bdu.film.y > 0.0) film *= 1.0 - smoothstep(-aa, aa, abs(p.y) - bdu.film.y);
	if (bdu.film.x > 0.0) film *= 1.0 - smoothstep(-aa, aa, abs(p.x) - bdu.film.x);
	if (bdu.perf.x > 0.0) {
		float along = p.x - bdu.perf2.y;
		float k = along - bdu.perf.x * floor(along / bdu.perf.x + 0.5);
		float yc = bdu.film.y - bdu.perf2.x - bdu.perf.z * 0.5;
		// One-sided gauges (Super 8, Super 16) perforate the top edge only.
		float dy = bdu.perf2.z > 1.5 ? abs(p.y) - yc : (p.y < 0.0 ? -p.y - yc : 1e6);
		float dh = sp_rbox(float2(k, dy), bdu.perf.yz * 0.5, bdu.perf.w);
		film *= smoothstep(-aa, aa, dh);
	}
	if (kind == 3u && notch > 0.0) {
		// Sheet film notch code: up to 4 shapes in the long edge near a corner.
		[unroll] for (uint i = 0; i < 4; i++) {
			uint t = (bdu.flags.w >> (i * 2)) & 3u;
			if (t == 0u) continue;
			float cx = bdu.film.x - 5000.0 - float(i) * 3000.0;
			float2 q = float2(p.x - cx, p.y - bdu.film.y);
			float dn;
			if (t == 1u) dn = abs(q.x) * 0.9 - notch - q.y;                     // V
			else if (t == 2u) dn = sp_rbox(q, float2(650.0, notch), 640.0);     // U
			else dn = sp_rbox(q, float2(550.0, notch), 0.0);                    // square
			film *= smoothstep(-aa, aa, dn);
		}
	}

	float opaque = 0.0;
	if (bdu.carr.x > 0.0) {
		float2 m = half_img + bdu.carr.x;
		uint s = bdu.flags.z;
		float rx = bdu.carr.y * (p.x > 0.0 ? sp_rough(p.y, s) : sp_rough(p.y, s + 8u));
		float ry = bdu.carr.y * (p.y > 0.0 ? sp_rough(p.x, s + 16u) : sp_rough(p.x, s + 24u));
		float dc = max(abs(p.x) - m.x - rx, abs(p.y) - m.y - ry);
		opaque = smoothstep(-aa, aa, dc);
	}

	float print = 0.0;
	if (bdu.flags2.x != 0 && bdu.print.z > 0.0) {
		// Texture rows: top band (above the image) first, then the bottom band.
		float tv = (abs(p.y) - bdu.print.y) / bdu.print.w;
		float tu = (p.x - bdu.print.x) / bdu.print.z;
		if (tv >= 0.0 && tv <= 1.0 && tu >= 0.0 && tu <= 1.0) {
			float2 t = float2(tu, (p.y < 0.0 ? 1.0 - tv : 1.0 + tv) * 0.5);
			print = bd_glyphs.SampleLevel(smp, t, 0).x;
		}
	}
	print *= film * (1.0 - exposed);
	bd_out[gid] = float4(film, exposed * film, print, opaque);
}
