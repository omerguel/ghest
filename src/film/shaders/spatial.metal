// Ghest film engine, spatial passes (docs/film/DESIGN.md, science.md 5.4-5.7).
// Layer textures hold B, G, R in xyz. All sizes reach the kernels in pixels or
// film µm already resolved on the CPU; positions in film µm come from the
// region origin, so tiles and crops see the same values.
#include <metal_stdlib>
using namespace metal;

constant float SP_PI = 3.14159265358979;

static inline float sp_max3(float3 c) { return max(c.x, max(c.y, c.z)); }

// PCG 4D hash (Jarzynski and Olano, "Hash Functions for GPU Rendering", 2020).
static inline uint4 sp_pcg4d(uint4 v) {
	v = v * 1664525u + 1013904223u;
	v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
	v ^= v >> 16u;
	v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
	return v;
}

static inline float sp_u01(uint x) { return float(x >> 8) * (1.0 / 16777216.0); }

// Unit-variance, zero-mean, near-Gaussian value from 32 bits (sum of 4 bytes).
static inline float sp_gauss(uint x) {
	float s = float(x & 255u) + float((x >> 8) & 255u) + float((x >> 16) & 255u) + float(x >> 24);
	return (s * (1.0 / 255.0) - 2.0) * 1.72532;
}

// cos^4 falloff with a 40° half-field at the frame corner; a < 0 darkens.
static inline float sp_vignette(float2 uv, float aspect, float a) {
	if (a == 0.0) return 1.0;
	float2 q = (uv - 0.5) * float2(aspect, 1.0);
	float r = length(q) / length(float2(aspect, 1.0) * 0.5);
	float t = r * 0.8391; // tan 40°
	float c2 = 1.0 / (1.0 + t * t);
	// cos^4 of a 40 degree half field at |a| = 0.5; up to twice that (about
	// 2.8 stops in the corners) at |a| = 1, the range of fast lenses wide open
	// (50 mm f/1.4: 1.2-1.9 EV, older designs up to 3.7 EV).
	return pow(c2 * c2, -a * (1.0 + abs(a)));
}

// ---------------------------------------------------------------------------
// Generic separable blur with per-channel weights w[|i|] (radius + 1 entries).

struct SP_Blur_Uniforms {
	int2 dir;
	int  radius;
	uint zero_edge; // 1: outside is black (light), 0: clamp to edge
};

kernel void sp_blur(texture2d<float, access::read> src [[texture(0)]],
                    texture2d<float, access::write> dst [[texture(1)]],
                    constant SP_Blur_Uniforms& u [[buffer(0)]],
                    constant float4* w [[buffer(1)]],
                    uint2 gid [[thread_position_in_grid]]) {
	int2 size = int2(src.get_width(), src.get_height());
	if (any(int2(gid) >= int2(dst.get_width(), dst.get_height()))) return;
	float4 acc = 0.0;
	for (int i = -u.radius; i <= u.radius; i++) {
		int2 q = int2(gid) + u.dir * i;
		if (any(q < 0) || any(q >= size)) {
			if (u.zero_edge != 0) continue;
			q = clamp(q, int2(0), size - 1);
		}
		acc += src.read(uint2(q)) * w[abs(i)];
	}
	dst.write(acc, gid);
}

// 2x2 box down, odd edges clamp.
kernel void sp_down2(texture2d<float, access::read> src [[texture(0)]],
                     texture2d<float, access::write> dst [[texture(1)]],
                     uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
	uint2 m = uint2(src.get_width() - 1, src.get_height() - 1);
	uint2 p = gid * 2;
	float4 a = src.read(min(p, m)) + src.read(min(p + uint2(1, 0), m)) +
	           src.read(min(p + uint2(0, 1), m)) + src.read(min(p + uint2(1, 1), m));
	dst.write(a * 0.25, gid);
}

// Area average onto a coarser grid of any size: dst texel j covers src
// [j * s, (j + 1) * s) per axis, s = src size / dst size.
kernel void sp_box_down(texture2d<float, access::read> src [[texture(0)]],
                        texture2d<float, access::write> dst [[texture(1)]],
                        uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
	float2 ss = float2(src.get_width(), src.get_height());
	float2 s = ss / float2(dst.get_width(), dst.get_height());
	float2 a = float2(gid) * s, b = min(a + s, ss);
	float4 acc = 0.0;
	for (int y = int(a.y); float(y) < b.y; y++) {
		float wy = min(b.y, float(y + 1)) - max(a.y, float(y));
		for (int x = int(a.x); float(x) < b.x; x++) {
			float wx = min(b.x, float(x + 1)) - max(a.x, float(x));
			acc += src.read(uint2(x, y)) * (wx * wy);
		}
	}
	dst.write(acc / ((b.x - a.x) * (b.y - a.y)), gid);
}

// 2x2 box down on a grid anchored to the frame: dst texel j covers src
// texels 2j - off .. 2j - off + 1 (clamped).
kernel void sp_down2o(texture2d<float, access::read> src [[texture(0)]],
                      texture2d<float, access::write> dst [[texture(1)]],
                      constant uint2& off [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
	int2 m = int2(src.get_width() - 1, src.get_height() - 1);
	int2 p = int2(gid) * 2 - int2(off);
	float4 a = src.read(uint2(clamp(p, int2(0), m))) + src.read(uint2(clamp(p + int2(1, 0), int2(0), m))) +
	           src.read(uint2(clamp(p + int2(0, 1), int2(0), m))) + src.read(uint2(clamp(p + int2(1, 1), int2(0), m)));
	dst.write(a * 0.25, gid);
}

// Bilinear read of a pyramid level at local pixel p (level 0, integer),
// with exact dyadic weights so tiles agree bit for bit. eps: offset of the
// level grid in level 0 pixels; scale: 2^L.
static inline float3 sp_lowres(texture2d<float, access::read> t, uint2 p, float2 eps, float scale) {
	float2 c = (float2(p) + 0.5 + eps) / scale - 0.5;
	float2 j = floor(c);
	float2 f = c - j;
	int2 m = int2(t.get_width() - 1, t.get_height() - 1);
	int2 q = int2(j);
	float3 a = t.read(uint2(clamp(q, int2(0), m))).xyz;
	float3 b = t.read(uint2(clamp(q + int2(1, 0), int2(0), m))).xyz;
	float3 cc = t.read(uint2(clamp(q + int2(0, 1), int2(0), m))).xyz;
	float3 d = t.read(uint2(clamp(q + int2(1, 1), int2(0), m))).xyz;
	return mix(mix(a, b, f.x), mix(cc, d, f.x), f.y);
}

struct SP_Low_Uniforms {
	float2 eps;
	float  scale;
	float  _p;
	float4 k;
};

// Stage 7 with a low-resolution blur: src -> dst.
kernel void sp_acut_low(texture2d<float, access::read> src [[texture(0)]],
                        texture2d<float, access::write> dst [[texture(1)]],
                        texture2d<float, access::read> low [[texture(2)]],
                        constant SP_Low_Uniforms& u [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
	float4 c = src.read(gid);
	float3 b = sp_lowres(low, gid, u.eps, u.scale);
	dst.write(float4(c.xyz + u.k.xyz * (c.xyz - b), c.w), gid);
}

// ---------------------------------------------------------------------------
// Coarse field

kernel void sp_coarse_max(texture2d<float, access::read> src [[texture(0)]],
                          device atomic_uint* out [[buffer(0)]],
                          uint2 gid [[thread_position_in_grid]]) {
	float m = 0.0;
	if (gid.x < src.get_width() && gid.y < src.get_height()) m = max(sp_max3(src.read(gid).xyz), 0.0);
	m = simd_max(m);
	if (simd_is_first()) atomic_fetch_max_explicit(out, as_type<uint>(m), memory_order_relaxed);
}

struct SP_Prep_Uniforms {
	float vignette;
	float aspect;
	float boost; // EV
	float _pad;
};

// hb: vignetted exposure with the highlight boost on clipped sources.
kernel void sp_coarse_prep(texture2d<float, access::read> src [[texture(0)]],
                           texture2d<float, access::write> hb [[texture(2)]],
                           constant SP_Prep_Uniforms& u [[buffer(0)]],
                           device const uint* mx [[buffer(1)]],
                           uint2 gid [[thread_position_in_grid]]) {
	uint2 size = uint2(src.get_width(), src.get_height());
	if (any(gid >= size)) return;
	float3 s = max(src.read(gid).xyz, 0.0);
	float2 uv = (float2(gid) + 0.5) / float2(size);
	float3 h = s * sp_vignette(uv, u.aspect, u.vignette);
	float M = as_type<float>(mx[0]);
	float clip = M > 0.0 ? smoothstep(0.85 * M, 0.98 * M, sp_max3(s)) : 0.0;
	hb.write(float4(h * exp2(u.boost * clip), 0.0), gid);
}

struct SP_Optics_Uniforms {
	float4 w[8];   // per-layer weight of each wide component
	uint   count;
	float  removed; // direct fraction taken by the wide components
	float2 _pad;
};

// Sums the blurred wide components (each at its own pyramid level).
kernel void sp_optics(texture2d<float, access::read> hb [[texture(0)]],
                      texture2d<float, access::write> optics [[texture(1)]],
                      texture2d<float, access::write> hopt [[texture(2)]],
                      array<texture2d<float, access::sample>, 8> comp [[texture(3)]],
                      sampler smp [[sampler(0)]],
                      constant SP_Optics_Uniforms& u [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
	uint2 size = uint2(hb.get_width(), hb.get_height());
	if (any(gid >= size)) return;
	float2 uv = (float2(gid) + 0.5) / float2(size);
	float3 add = 0.0;
	for (uint i = 0; i < u.count; i++) add += comp[i].sample(smp, uv, level(0)).xyz * u.w[i].xyz;
	optics.write(float4(add, 0.0), gid);
	hopt.write(float4((1.0 - u.removed) * hb.read(gid).xyz + add, 0.0), gid);
}

struct SP_Hal_Uniforms {
	int    radius;
	uint   rank;
	float2 _pad;
	float4 amount; // per-layer halation fraction a_i
};

// Rank-k separable halation: horizontal pass into k slices.
// Rows of 64 texels per group of 64 x 4 threads; the row and its apron
// (radius <= SP_HAL_R) are read once into threadgroup memory. Same sums in
// the same order as one thread per texel reading the texture.
#define SP_HAL_TW 64
#define SP_HAL_TH 4
#define SP_HAL_R 32

// Taps of sp_hal_h for a rank known at compile time (the accumulators stay
// in registers).
template <uint RANK>
static void sp_hal_h_taps(texture2d<float, access::read> src, texture2d_array<half, access::write> dst, constant float* v, int R, int2 size, uint2 gid) {
	int n = 2 * R + 1;
	float3 acc[RANK];
	for (uint k = 0; k < RANK; k++) acc[k] = 0.0;
	for (int i = -R; i <= R; i++) {
		int x = int(gid.x) + i;
		if (x < 0 || x >= size.x) continue;
		float3 s = src.read(uint2(x, gid.y)).xyz;
		int t = i + R;
		#pragma unroll
		for (uint k = 0; k < RANK; k++) acc[k] += s * v[int(k) * n + t];
	}
	#pragma unroll
	for (uint k = 0; k < RANK; k++) dst.write(half4(half3(acc[k]), 0.0h), gid, k);
}

kernel void sp_hal_h(texture2d<float, access::read> src [[texture(0)]],
                     texture2d_array<half, access::write> dst [[texture(1)]],
                     constant SP_Hal_Uniforms& u [[buffer(0)]],
                     constant float* v [[buffer(1)]],
                     uint2 gid [[thread_position_in_grid]]) {
	int2 size = int2(src.get_width(), src.get_height());
	if (any(int2(gid) >= size)) return;
	int R = u.radius;
	switch (u.rank) {
	case 1: sp_hal_h_taps<1>(src, dst, v, R, size, gid); break;
	case 2: sp_hal_h_taps<2>(src, dst, v, R, size, gid); break;
	case 3: sp_hal_h_taps<3>(src, dst, v, R, size, gid); break;
	case 4: sp_hal_h_taps<4>(src, dst, v, R, size, gid); break;
	case 5: sp_hal_h_taps<5>(src, dst, v, R, size, gid); break;
	case 6: sp_hal_h_taps<6>(src, dst, v, R, size, gid); break;
	case 7: sp_hal_h_taps<7>(src, dst, v, R, size, gid); break;
	default: sp_hal_h_taps<8>(src, dst, v, R, size, gid); break;
	}
}

// Vertical pass; v holds lambda_k * v_k.
kernel void sp_hal_v(texture2d_array<half, access::read> src [[texture(0)]],
                     texture2d<float, access::write> dst [[texture(1)]],
                     constant SP_Hal_Uniforms& u [[buffer(0)]],
                     constant float* v [[buffer(1)]],
                     uint2 gid [[thread_position_in_grid]]) {
	int2 size = int2(src.get_width(), src.get_height());
	if (any(int2(gid) >= size)) return;
	int n = 2 * u.radius + 1;
	float3 acc = 0.0;
	for (int i = -u.radius; i <= u.radius; i++) {
		int y = int(gid.y) + i;
		if (y < 0 || y >= size.y) continue;
		for (uint k = 0; k < u.rank; k++) acc += float3(src.read(uint2(gid.x, y), k).xyz) * v[int(k) * n + i + u.radius];
	}
	dst.write(float4(max(acc, 0.0) * u.amount.xyz, 0.0), gid);
}

struct SP_Hal_Mix_Uniforms {
	float sat;  // halation_saturation: 1 = neutral
	uint  aura; // 1: add the aura texture
	uint2 _pad;
};

// Halation plus aura on the halation grid. Saturation scales the deviation
// of the three layers from their mean; 0 gives a neutral halo.
kernel void sp_hal_mix(texture2d<float, access::read> hal [[texture(0)]],
                       texture2d<float, access::sample> aura [[texture(1)]],
                       texture2d<float, access::write> dst [[texture(2)]],
                       sampler smp [[sampler(0)]],
                       constant SP_Hal_Mix_Uniforms& u [[buffer(0)]],
                       uint2 gid [[thread_position_in_grid]]) {
	uint2 size = uint2(dst.get_width(), dst.get_height());
	if (any(gid >= size)) return;
	float3 h = hal.read(gid).xyz;
	if (u.aura != 0) {
		float2 uv = (float2(gid) + 0.5) / float2(size);
		h += aura.sample(smp, uv, level(0)).xyz;
	}
	if (u.sat != 1.0) {
		float m = (h.x + h.y + h.z) / 3.0;
		h = max(m + (h - m) * u.sat, 0.0);
	}
	dst.write(float4(h, 0.0), gid);
}

// ---------------------------------------------------------------------------
// Stage 2 + 4 at working resolution

struct SP_Scatter_Uniforms {
	int  radius;
	uint slices;
	uint2 _pad;
};

// Horizontal pass of the fine PSF components (per-layer weights per slice).
kernel void sp_scatter_h(texture2d<float, access::read> src [[texture(0)]],
                         texture2d_array<half, access::write> dst [[texture(1)]],
                         constant SP_Scatter_Uniforms& u [[buffer(0)]],
                         constant float4* w [[buffer(1)]],
                         uint2 gid [[thread_position_in_grid]]) {
	int2 size = int2(src.get_width(), src.get_height());
	if (any(int2(gid) >= size)) return;
	int n = u.radius + 1;
	float3 a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0, a4 = 0.0;
	for (int i = -u.radius; i <= u.radius; i++) {
		int x = clamp(int(gid.x) + i, 0, size.x - 1);
		float3 s = src.read(uint2(x, gid.y)).xyz;
		int a = abs(i);
		a0 += s * w[a].xyz;
		if (u.slices > 1) a1 += s * w[n + a].xyz;
		if (u.slices > 2) a2 += s * w[2 * n + a].xyz;
		if (u.slices > 3) a3 += s * w[3 * n + a].xyz;
		if (u.slices > 4) a4 += s * w[4 * n + a].xyz;
	}
	dst.write(half4(half3(a0), 0.0h), gid, 0);
	if (u.slices > 1) dst.write(half4(half3(a1), 0.0h), gid, 1);
	if (u.slices > 2) dst.write(half4(half3(a2), 0.0h), gid, 2);
	if (u.slices > 3) dst.write(half4(half3(a3), 0.0h), gid, 3);
	if (u.slices > 4) dst.write(half4(half3(a4), 0.0h), gid, 4);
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

kernel void sp_exposure(texture2d<float, access::read> src [[texture(0)]],
                        texture2d_array<half, access::read> tmpa [[texture(1)]],
                        texture2d<float, access::read_write> h [[texture(2)]],
                        texture2d<float, access::sample> optics [[texture(3)]],
                        texture2d<float, access::sample> hal [[texture(4)]],
                        sampler smp [[sampler(0)]],
                        constant SP_Exposure_Uniforms& u [[buffer(0)]],
                        constant float4* w [[buffer(1)]],
                        uint2 gid [[thread_position_in_grid]]) {
	int2 size = int2(h.get_width(), h.get_height());
	if (any(int2(gid) >= size)) return;
	float4 cur = u.use_src != 0 ? src.read(gid) : h.read(gid);
	float3 s;
	if (u.slices == 0) {
		s = cur.xyz * u.direct;
	} else {
		int n = u.radius + 1;
		s = 0.0;
		for (int i = -u.radius; i <= u.radius; i++) {
			int y = clamp(int(gid.y) + i, 0, size.y - 1);
			int a = abs(i);
			for (uint k = 0; k < u.slices; k++) s += float3(tmpa.read(uint2(gid.x, y), k).xyz) * w[int(k) * n + a].xyz;
		}
	}
	float2 uv = (u.origin + float2(gid) + 0.5) / u.scale / u.frame_px;
	// Outside the frame (film border) the coarse fields hold the edge value:
	// fade it out over 1.5 % of the long side instead of a smear.
	float2 out_px = max(max(-uv, uv - 1.0), 0.0) * u.frame_px;
	float fade = exp(-length(out_px) / (0.015 * max(u.frame_px.x, u.frame_px.y)));
	float3 o = max(s, 0.0) * sp_vignette(uv, u.aspect, u.vignette) + (optics.sample(smp, uv, level(0)).xyz + hal.sample(smp, uv, level(0)).xyz) * fade;
	h.write(float4(o * u.norm.xyz, cur.w), gid);
}

// ---------------------------------------------------------------------------
// Tiled separable convolution: one threadgroup loads a 16x16 tile with its
// apron once, runs the horizontal taps into threadgroup memory, then the
// vertical taps. Kernels are sums of rank-1 terms v_k v_k^T per layer.

#define SP_TILE 16

struct SP_Acut_Uniforms {
	int    radius;
	uint   _p0, _p1, _p2;
	float4 k;
};

static void sp_tile_load(threadgroup half4* tin, texture2d<float, access::read> src, int2 o, int R, uint2 lid) {
	int2 size = int2(src.get_width(), src.get_height());
	int side = SP_TILE + 2 * R;
	// 2D steps over the apron (no integer division per texel).
	for (int y = int(lid.y); y < side; y += SP_TILE) {
		int qy = clamp(o.y - R + y, 0, size.y - 1);
		for (int x = int(lid.x); x < side; x += SP_TILE) {
			int qx = clamp(o.x - R + x, 0, size.x - 1);
			tin[y * side + x] = half4(src.read(uint2(qx, qy)));
		}
	}
}

// Horizontal taps of rank k into hres[k], rows of the apron, 16 columns.
static void sp_tile_h(threadgroup half4* tin, threadgroup half4* hres, constant float4* w, int R, uint rank, uint li) {
	int side = SP_TILE + 2 * R;
	int n = R + 1;
	int plane = side * SP_TILE;
	for (int i = int(li); i < plane; i += SP_TILE * SP_TILE) {
		int y = i / SP_TILE, x = i % SP_TILE;
		float3 a0 = 0.0, a1 = 0.0, a2 = 0.0;
		for (int t = -R; t <= R; t++) {
			float3 v = float3(tin[y * side + x + R + t].xyz);
			int a = abs(t);
			a0 += v * w[a].xyz;
			if (rank > 1) a1 += v * w[n + a].xyz;
			if (rank > 2) a2 += v * w[2 * n + a].xyz;
		}
		hres[i] = half4(half3(a0), 0.0h);
		if (rank > 1) hres[plane + i] = half4(half3(a1), 0.0h);
		if (rank > 2) hres[2 * plane + i] = half4(half3(a2), 0.0h);
	}
}

static float3 sp_tile_v(threadgroup half4* hres, constant float4* w, int R, uint rank, uint2 lid) {
	int side = SP_TILE + 2 * R;
	int n = R + 1;
	int plane = side * SP_TILE;
	float3 s = 0.0;
	for (int t = -R; t <= R; t++) {
		int i = (int(lid.y) + R + t) * SP_TILE + int(lid.x);
		int a = abs(t);
		s += float3(hres[i].xyz) * w[a].xyz;
		if (rank > 1) s += float3(hres[plane + i].xyz) * w[n + a].xyz;
		if (rank > 2) s += float3(hres[2 * plane + i].xyz) * w[2 * n + a].xyz;
	}
	return s;
}

// Same as sp_tile_h / sp_tile_v with the radius and rank fixed at compile
// time (unrolled taps, weights in registers); same sums in the same order.
template <int R, uint RANK>
static void sp_tile_h_t(threadgroup half4* tin, threadgroup half4* hres, constant float4* w, uint li) {
	constexpr int side = SP_TILE + 2 * R;
	constexpr int n = R + 1;
	constexpr int plane = side * SP_TILE;
	float3 w0[n], w1[n], w2[n];
	for (int a = 0; a < n; a++) {
		w0[a] = w[a].xyz;
		if (RANK > 1) w1[a] = w[n + a].xyz;
		if (RANK > 2) w2[a] = w[2 * n + a].xyz;
	}
	for (int i = int(li); i < plane; i += SP_TILE * SP_TILE) {
		int y = i / SP_TILE, x = i % SP_TILE;
		float3 a0 = 0.0, a1 = 0.0, a2 = 0.0;
		#pragma unroll
		for (int t = -R; t <= R; t++) {
			float3 v = float3(tin[y * side + x + R + t].xyz);
			int a = t < 0 ? -t : t;
			a0 = fma(v, w0[a], a0);
			if (RANK > 1) a1 = fma(v, w1[a], a1);
			if (RANK > 2) a2 = fma(v, w2[a], a2);
		}
		hres[i] = half4(half3(a0), 0.0h);
		if (RANK > 1) hres[plane + i] = half4(half3(a1), 0.0h);
		if (RANK > 2) hres[2 * plane + i] = half4(half3(a2), 0.0h);
	}
}

template <int R, uint RANK>
static float3 sp_tile_v_t(threadgroup half4* hres, constant float4* w, uint2 lid) {
	constexpr int side = SP_TILE + 2 * R;
	constexpr int n = R + 1;
	constexpr int plane = side * SP_TILE;
	float3 s = 0.0;
	#pragma unroll
	for (int t = -R; t <= R; t++) {
		int i = (int(lid.y) + R + t) * SP_TILE + int(lid.x);
		int a = t < 0 ? -t : t;
		s = fma(float3(hres[i].xyz), w[a].xyz, s);
		if (RANK > 1) s = fma(float3(hres[plane + i].xyz), w[n + a].xyz, s);
		if (RANK > 2) s = fma(float3(hres[2 * plane + i].xyz), w[2 * n + a].xyz, s);
	}
	return s;
}

template <int R, uint RANK>
static float3 sp_tile_hv_t(threadgroup half4* tin, threadgroup half4* hres, constant float4* wh, constant float4* wv, uint li, uint2 lid) {
	sp_tile_h_t<R, RANK>(tin, hres, wh, li);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return sp_tile_v_t<R, RANK>(hres, wv, lid);
}

// Stage 2 + 4 tiled: h -> dst (the caller copies dst back into h).
// Threadgroup memory (sized by the caller): (16 + 2R)² half4, then
// rank * (16 + 2R) * 16 half4.
kernel void sp_exposure_tile(texture2d<float, access::read> h [[texture(0)]],
                             texture2d<float, access::write> dst [[texture(1)]],
                             texture2d<float, access::sample> optics [[texture(3)]],
                             texture2d<float, access::sample> hal [[texture(4)]],
                             texture2d<float, access::read> wide0 [[texture(5)]],
                             texture2d<float, access::read> wide1 [[texture(6)]],
                             sampler smp [[sampler(0)]],
                             constant SP_Exposure_Uniforms& u [[buffer(0)]],
                             constant float4* wh [[buffer(1)]],
                             constant float4* wv [[buffer(2)]],
                             threadgroup half4* tin [[threadgroup(0)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint2 lid [[thread_position_in_threadgroup]]) {
	uint li = lid.y * SP_TILE + lid.x;
	int2 o = int2(tg) * SP_TILE;
	int R = u.radius;
	threadgroup half4* hres = tin + (SP_TILE + 2 * R) * (SP_TILE + 2 * R);
	sp_tile_load(tin, h, o, R, lid);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	// Radius 3 (the fit view, sub-pixel PSFs) unrolled. More unrolled radii
	// in this kernel slow the radius 3 case down (2.6 vs 1.4 ms at 2880 px).
	float3 s;
	switch (R * 4 + int(u.slices)) {
	case 3 * 4 + 1: s = sp_tile_hv_t<3, 1>(tin, hres, wh, wv, li, lid); break;
	case 3 * 4 + 2: s = sp_tile_hv_t<3, 2>(tin, hres, wh, wv, li, lid); break;
	case 3 * 4 + 3: s = sp_tile_hv_t<3, 3>(tin, hres, wh, wv, li, lid); break;
	default:
		sp_tile_h(tin, hres, wh, R, u.slices, li);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		s = sp_tile_v(hres, wv, R, u.slices, lid);
	}
	uint2 gid = uint2(o) + lid;
	if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
	if (u.wide > 0) s += u.wide_w[0].xyz * sp_lowres(wide0, gid, u.wide_low[0].xy, u.wide_low[0].z);
	if (u.wide > 1) s += u.wide_w[1].xyz * sp_lowres(wide1, gid, u.wide_low[1].xy, u.wide_low[1].z);
	float2 uv = (u.origin + float2(gid) + 0.5) / u.scale / u.frame_px;
	float3 r = max(s, 0.0) * sp_vignette(uv, u.aspect, u.vignette) + optics.sample(smp, uv, level(0)).xyz + hal.sample(smp, uv, level(0)).xyz;
	dst.write(float4(r * u.norm.xyz, h.read(gid).w), gid);
}

// Stage 7 tiled: D' = D + k (D - G * D), d -> dst.
kernel void sp_acut_tile(texture2d<float, access::read> d [[texture(0)]],
                         texture2d<float, access::write> dst [[texture(1)]],
                         constant SP_Acut_Uniforms& u [[buffer(0)]],
                         constant float4* w [[buffer(1)]],
                         threadgroup half4* tin [[threadgroup(0)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint2 lid [[thread_position_in_threadgroup]]) {
	uint li = lid.y * SP_TILE + lid.x;
	int2 o = int2(tg) * SP_TILE;
	int R = u.radius;
	threadgroup half4* hres = tin + (SP_TILE + 2 * R) * (SP_TILE + 2 * R);
	sp_tile_load(tin, d, o, R, lid);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	// The blur runs in half (error about k * 1e-3 D); D itself stays float.
	sp_tile_h(tin, hres, w, R, 1, li);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	float3 b = sp_tile_v(hres, w, R, 1, lid);
	uint2 gid = uint2(o) + lid;
	if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
	float4 c = d.read(gid);
	dst.write(float4(c.xyz + u.k.xyz * (c.xyz - b), c.w), gid);
}

// ---------------------------------------------------------------------------
// Stage 7: adjacency D' = D + k (D - G * D), vertical pass in place.

kernel void sp_acut(texture2d<float, access::read> src [[texture(0)]],
                    texture2d<float, access::read_write> d [[texture(1)]],
                    constant SP_Acut_Uniforms& u [[buffer(0)]],
                    constant float4* w [[buffer(1)]],
                    uint2 gid [[thread_position_in_grid]]) {
	int2 size = int2(d.get_width(), d.get_height());
	if (any(int2(gid) >= size)) return;
	float3 b = 0.0;
	for (int i = -u.radius; i <= u.radius; i++) {
		int y = clamp(int(gid.y) + i, 0, size.y - 1);
		b += src.read(uint2(gid.x, y)).xyz * w[abs(i)].xyz;
	}
	float4 c = d.read(gid);
	d.write(float4(c.xyz + u.k.xyz * (c.xyz - b), c.w), gid);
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
	uint   use_src;  // read D from src (else from d)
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
static inline float4 sp_grain_row(constant float4* t, int layer, float D, float d_max) {
	float x = clamp(D / d_max, 0.0, 1.0) * float(SP_TABLE_N - 1);
	int i = min(int(x), SP_TABLE_N - 2);
	float f = x - float(i);
	return mix(t[layer * SP_TABLE_N + i], t[layer * SP_TABLE_N + i + 1], f);
}


// Granule tails: sign(z) |z|^p with p per side, mean and variance renormalised
// for a unit Gaussian z, so the RMS stays put. Off when t.w is 0.
static inline float sp_grain_tail(float z, float4 t) {
	if (t.w <= 0.0) return z;
	float f = z > 0.0 ? pow(z, t.x) : -pow(-z, t.y);
	return (f - t.z) * t.w;
}

static inline float3 sp_white_at(float2 x, float cl, uint seed, uint key, float4 tail) {
	int2 i = int2(floor(x / cl));
	uint4 h = sp_pcg4d(uint4(uint(i.x), uint(i.y), seed ^ 0x9e3779b9u, key));
	return float3(sp_grain_tail(sp_gauss(h.y), tail), sp_grain_tail(sp_gauss(h.z), tail), sp_grain_tail(sp_gauss(h.w), tail));
}



// Impulse of a lattice cell: jittered position (µm) and B, G, R amplitudes.
// Jitter and amplitudes are half precision, as stored in threadgroup memory.
static inline void sp_impulse(int2 cell, uint seed, uint key, float4 tail, thread half2& jit, thread half4& a) {
	uint4 h = sp_pcg4d(uint4(uint(cell.x), uint(cell.y), seed, key));
	jit = half2(float2(float(h.x & 0xffffu), float(h.x >> 16)) * (1.0 / 65536.0));
	a = half4(half(sp_grain_tail(sp_gauss(h.y), tail)), half(sp_grain_tail(sp_gauss(h.z), tail)), half(sp_grain_tail(sp_gauss(h.w), tail)), 0.0h);
}

#define SP_GA 18 // tile + 1 pixel apron

// Views into the dynamic threadgroup memory: cap cells of (half2 jitter,
// half4 amplitude), then two 18x18 half4 noise planes.
struct SP_Grain_Shared {
	threadgroup half2* cjit;
	threadgroup half4* camp;
	threadgroup half4* xi0;
	threadgroup half4* xi1;
	int cap;
};

// Sparse part of field s as the pixel sees it (W(0) = 1 at weight 1 - t).
// Every thread of the group calls this with the same arguments except x, so
// the barriers are uniform.
static float3 sp_field_sparse(SP_Grain_Shared sh, float2 x, int2 o, float2 origin, float w, float se2,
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
	if (nb * nb <= sh.cap) {
		int nx = c1.x - c0.x + 1;
		int ncell = nx * (c1.y - c0.y + 1);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		for (int i = int(li); i < ncell; i += SP_TILE * SP_TILE) {
			half2 jit;
			half4 am;
			sp_impulse(c0 + int2(i % nx, i / nx), seed, key, tail, jit, am);
			sh.cjit[i] = jit;
			sh.camp[i] = am;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		for (int j = pc0.y; j <= pc1.y; j++) {
			for (int i = pc0.x; i <= pc1.x; i++) {
				int k = (j - c0.y) * nx + (i - c0.x);
				float2 dv = x - (float2(i, j) + float2(sh.cjit[k])) * c;
				acc += exp(dot(dv, dv) * inv) * float3(sh.camp[k].xyz);
			}
		}
	} else {
		for (int j = pc0.y; j <= pc1.y; j++) {
			for (int i = pc0.x; i <= pc1.x; i++) {
				half2 jit;
				half4 am;
				sp_impulse(int2(i, j), seed, key, tail, jit, am);
				float2 dv = x - (float2(i, j) + float2(jit)) * c;
				acc += exp(dot(dv, dv) * inv) * float3(am.xyz);
			}
		}
	}
	// Unit variance is c / sqrt(pi se2); W(0) = 1 needs another 1 / sqrt(4 pi se2).
	return acc * (c / (2.0 * SP_PI * se2));
}

// 3-tap side weight with variance factor a = (h0² + 2 h1²) per axis.
static inline float3 sp_tap_from_var(float3 a) {
	return clamp((4.0 - sqrt(max(16.0 - 24.0 * (1.0 - a), 0.0))) / 12.0, 0.0, 0.25);
}

// Stage 7 (adjacency, when acut_r > 0) and stage 8 in one pass: src -> d.
// Threadgroup memory: the stage 7 tile first, reused for the grain cells and
// noise planes after it.
kernel void sp_grain(texture2d<float, access::read_write> d [[texture(0)]],
                     texture2d<float, access::read> sub [[texture(1)]],
                     texture2d<float, access::read> src [[texture(2)]],
                     constant SP_Grain_Uniforms& u [[buffer(0)]],
                     constant float4* table [[buffer(1)]],
                     constant float4* acut_w [[buffer(2)]],
                     texture2d<float, access::read> low [[texture(3)]],
                     threadgroup uchar* tgm [[threadgroup(0)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint2 lid [[thread_position_in_threadgroup]]) {
	int cap = int(u.gc_cap);
	SP_Grain_Shared sh;
	sh.cjit = (threadgroup half2*)tgm;
	sh.camp = (threadgroup half4*)(tgm + cap * 4);
	sh.xi0 = (threadgroup half4*)(tgm + cap * 12);
	sh.xi1 = sh.xi0 + SP_GA * SP_GA;
	sh.cap = cap;
	uint li = lid.y * SP_TILE + lid.x;
	int2 o = int2(tg) * SP_TILE;
	uint2 gid = uint2(o) + lid;
	bool inside = gid.x < d.get_width() && gid.y < d.get_height();
	float4 cur = 0.0;
	if (inside) cur = u.use_src != 0 ? src.read(gid) : d.read(gid);
	float3 D = cur.xyz;
	if (u.acut_r > 0) {
		threadgroup half4* tin = (threadgroup half4*)tgm;
		int R = u.acut_r;
		threadgroup half4* hres = tin + (SP_TILE + 2 * R) * (SP_TILE + 2 * R);
		sp_tile_load(tin, src, o, R, lid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		sp_tile_h(tin, hres, acut_w, R, 1, li);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		float3 blur = sp_tile_v(hres, acut_w, R, 1, lid);
		D += u.acut_k.xyz * (D - blur);
	} else if (u.acut_low != 0 && inside) {
		D += u.acut_k.xyz * (D - sp_lowres(low, gid, u.low.xy, u.low.z));
	}
	float w = u.um_per_px;
	float2 x = (u.origin + float2(gid) + 0.5) * w;
	float sp2 = w * w * (0.25 / SP_PI);

	// Per-layer G of each field at this density; the aperture factor keeps the
	// 48 µm granularity at the datasheet value.
	float3 Gf, Gm, Gs, Gc;
	float3 fsub = u.use_sub != 0 && inside ? sub.read(gid).xyz : float3(-1.0);
	#pragma unroll
	for (int i = 0; i < 3; i++) {
		float4 row = sp_grain_row(table, i, D[i], u.d_max);
		float3 shr = row.yzw;
		if (fsub[i] >= 0.0) {
			float rest = shr.y + shr.z;
			float f = saturate(fsub[i]);
			shr = rest > 0.0 ? float3(f, (1.0 - f) * shr.y / rest, (1.0 - f) * shr.z / rest) : float3(1.0, 0.0, 0.0);
		}
		float3 wt = shr * u.dsq.xyz;
		float tot = wt.x + wt.y + wt.z;
		float3 g2 = (tot > 0.0 ? wt / tot : float3(0.0, 1.0, 0.0)) * (1.0 - u.dsq.w);
		float k = dot(g2, u.kappa.xyz) + u.dsq.w * u.kappa.w;
		float G2 = row.x * row.x / max(k, 1e-3);
		float3 gs = sqrt(g2 * G2);
		Gf[i] = gs.x;
		Gm[i] = gs.y;
		Gs[i] = gs.z;
		Gc[i] = sqrt(G2 * u.dsq.w);
	}

	float c_mix = u.gain.w;
	float c_norm = rsqrt(max(c_mix * c_mix + (1.0 - c_mix) * (1.0 - c_mix), 1e-6));
	float3 total = 0.0;
	// White parts of all fields share one plane of independent pixel values;
	// the per-layer 3-tap shaping keeps both W(0) and the variance.
	float3 var_w = 0.0, var_q = 0.0;
	#pragma unroll
	for (uint s = 0; s < 4; s++) {
		float c = u.cell[s];
		if (c <= 0.0) continue;
		float3 G = s == 0 ? Gf : s == 1 ? Gm : s == 2 ? Gs : Gc;
		// Cells up to 1.5 px show no structure: the shaped white plane (PF2).
		float t = smoothstep(0.5, 0.67, w / c);
		var_w += G * G * t;
		var_q += G * G * (t * u.q[s]);
		if (t >= 1.0) continue;
		float sk = u.sigma[s];
		float3 n = sp_field_sparse(sh, x, o, u.origin, w, sk * sk + sp2, c, u.seed, s * 0x01000193u + 17u, li, u.tail) * sqrt(1.0 - t);
		n.x = (c_mix * n.x + (1.0 - c_mix) * n.y) * c_norm;
		n.z = (c_mix * n.z + (1.0 - c_mix) * n.y) * c_norm;
		total += n * G;
	}
	if (u.merged != 0) {
		// Power-of-two µm lattice of about pixel size, octaves crossfaded.
		float l = log2(max(w, 1e-3));
		float L = floor(l);
		float b = 1.0 - smoothstep(0.0, 0.25, l - L);
		float cl = exp2(L);
		uint k0 = 0x2545f491u + uint(int(L) + 64) * 64u;
		uint k1 = 0x2545f491u + uint(int(L) + 63) * 64u;
		float3 n;
		if (u.merged == 1u) {
			n = sp_white_at(x, cl, u.seed, k0, u.tail);
			if (b > 0.0) n = sqrt(1.0 - b) * n + sqrt(b) * sp_white_at(x, 0.5 * cl, u.seed, k1, u.tail);
		} else {
			threadgroup_barrier(mem_flags::mem_threadgroup);
			for (int i = int(li); i < SP_GA * SP_GA; i += SP_TILE * SP_TILE) {
				float2 xp = (u.origin + float2(o - 1 + int2(i % SP_GA, i / SP_GA)) + 0.5) * w;
				sh.xi0[i] = half4(half3(sp_white_at(xp, cl, u.seed, k0, u.tail)), 0.0h);
				if (b > 0.0) sh.xi1[i] = half4(half3(sp_white_at(xp, 0.5 * cl, u.seed, k1, u.tail)), 0.0h);
			}
			threadgroup_barrier(mem_flags::mem_threadgroup);
			float3 h1 = sp_tap_from_var(sqrt(select(float3(1.0), var_q / max(var_w, 1e-12), var_w > 0.0)));
			float3 h0 = 1.0 - 2.0 * h1;
			float3 v0 = 0.0, v1 = 0.0;
			for (int j = -1; j <= 1; j++) {
				for (int i = -1; i <= 1; i++) {
					float3 wt = (i == 0 ? h0 : h1) * (j == 0 ? h0 : h1);
					int k = (int(lid.y) + 1 + j) * SP_GA + int(lid.x) + 1 + i;
					v0 += wt * float3(sh.xi0[k].xyz);
					if (b > 0.0) v1 += wt * float3(sh.xi1[k].xyz);
				}
			}
			n = b > 0.0 ? sqrt(1.0 - b) * v0 + sqrt(b) * v1 : v0;
		}
		n.x = (c_mix * n.x + (1.0 - c_mix) * n.y) * c_norm;
		n.z = (c_mix * n.z + (1.0 - c_mix) * n.y) * c_norm;
		total += n * sqrt(var_w) / w;
	}
	if (!inside) return;
	float3 out = D + total * u.gain.xyz;
	out = max(out, min(D, 0.0));
	d.write(float4(out, cur.w), gid);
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

kernel void sp_grain_bool(texture2d<float, access::read_write> d [[texture(0)]],
                          texture2d<float, access::read> src [[texture(2)]],
                          constant SP_Bool_Uniforms& u [[buffer(0)]],
                          constant float4* table [[buffer(1)]],
                          uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= d.get_width() || gid.y >= d.get_height()) return;
	float4 cur = u.use_src != 0 ? src.read(gid) : d.read(gid);
	float w = u.um_per_px;
	float2 x = (u.origin + float2(gid) + 0.5) * w;
	float sf2 = w * w * (0.25 / SP_PI) + u.blur_um * u.blur_um;
	float3 out = cur.xyz;
	bool silver = u.gain.w > 0.5;
	for (int L = silver ? 1 : 0; L < (silver ? 2 : 3); L++) {
		float D = max(cur[L], 0.0);
		if (D <= 0.0 || u.gain[L] <= 0.0) continue;
		float4 row = sp_grain_row(table, L, D, u.d_max);
		row.x *= u.gain[L];
		float3 wt = row.yzw * u.dsq.xyz;
		float tot = max(wt.x + wt.y + wt.z, 1e-9);
		float logT = 0.0;
		for (int s = 0; s < 3; s++) {
			// Grain area from Nutting: G_s² = 0.4343 a_s D_s.
			float Ds = row[s + 1] * D;
			float Gs2 = row.x * row.x * wt[s] / tot;
			float a = Ds > 1e-6 ? Gs2 / (0.4343 * Ds) : 0.0;
			float c = u.cell[s];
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
			for (int j = c0.y; j <= c1.y; j++) {
				for (int i = c0.x; i <= c1.x; i++) {
					uint4 h = sp_pcg4d(uint4(uint(i), uint(j), u.seed ^ uint(L * 3 + s) * 0x85ebca6bu, 0x27d4eb2du));
					// Poisson count by inversion.
					float uu = sp_u01(h.x);
					float pk = e, cdf = e;
					int n = 0;
					while (uu > cdf && n < 24) { n++; pk *= mean / float(n); cdf += pk; }
					for (int g = 0; g < n; g++) {
						uint4 hg = sp_pcg4d(h + uint4(uint(g) * 0x9e3779b9u, 1u, 2u, 3u));
						float2 dv = x - (float2(i, j) + float2(sp_u01(hg.x), sp_u01(hg.y))) * c;
						float p = p0 * exp(dot(dv, dv) * inv);
						logT += log(1.0 - min(p, 0.999));
					}
				}
			}
		}
		out[L] = -logT * 0.4342945;
	}
	if (silver) out = cur.xyz + (out.y - cur.y);
	d.write(float4(out, cur.w), gid);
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

static inline float sp_rbox(float2 p, float2 b, float r) {
	float2 q = abs(p) - b + r;
	return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}

static inline float sp_vnoise(float x, uint seed) {
	float i = floor(x);
	float f = x - i;
	float a = sp_u01(sp_pcg4d(uint4(uint(int(i)), seed, 7u, 11u)).x);
	float b = sp_u01(sp_pcg4d(uint4(uint(int(i) + 1), seed, 7u, 11u)).x);
	return mix(a, b, f * f * (3.0 - 2.0 * f)) - 0.5;
}

static inline float sp_rough(float x, uint seed) {
	return sp_vnoise(x / 900.0, seed) + 0.5 * sp_vnoise(x / 210.0, seed + 1u) + 0.25 * sp_vnoise(x / 47.0, seed + 2u);
}

kernel void sp_border(texture2d<float, access::write> out [[texture(0)]],
                      texture2d<float, access::sample> glyphs [[texture(1)]],
                      sampler smp [[sampler(0)]],
                      constant SP_Border_Uniforms& u [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= out.get_width() || gid.y >= out.get_height()) return;
	uint kind = u.flags.x;
	float2 src = (u.geo.xy + float2(gid) + 0.5) / u.geo.z;
	float2 p = (src - u.frame.xy * 0.5) * u.geo.w;
	if (u.flags.y != 0) p = float2(p.y, -p.x);
	float aa = max(u.geo.w / u.geo.z, 1.0) * 0.5;
	float2 half_img = u.frame.zw;

	// Exposed frame: the soft shadow of the gate, slightly rounded corners.
	float df = sp_rbox(p, half_img, u.film.w);
	float notch = u.perf2.w;
	if (kind == 2u && notch > 0.0) {
		// 120 cameras (Hasselblad V) leave a V notch of exposure in the frame edge.
		float2 n = float2(p.x - half_img.x * 0.42, -p.y - half_img.y);
		df = min(df, max(abs(n.x) * 1.4 + n.y - notch, -n.y - u.film.z));
	}
	float exposed = 1.0 - smoothstep(-u.film.z, u.film.z, df);

	float film = 1.0;
	if (u.film.y > 0.0) film *= 1.0 - smoothstep(-aa, aa, abs(p.y) - u.film.y);
	if (u.film.x > 0.0) film *= 1.0 - smoothstep(-aa, aa, abs(p.x) - u.film.x);
	if (u.perf.x > 0.0) {
		float along = p.x - u.perf2.y;
		float k = along - u.perf.x * floor(along / u.perf.x + 0.5);
		float yc = u.film.y - u.perf2.x - u.perf.z * 0.5;
		// One-sided gauges (Super 8, Super 16) perforate the top edge only.
		float dy = u.perf2.z > 1.5 ? abs(p.y) - yc : (p.y < 0.0 ? -p.y - yc : 1e6);
		float dh = sp_rbox(float2(k, dy), u.perf.yz * 0.5, u.perf.w);
		film *= smoothstep(-aa, aa, dh);
	}
	if (kind == 3u && notch > 0.0) {
		// Sheet film notch code: up to 4 shapes in the long edge near a corner.
		for (uint i = 0; i < 4; i++) {
			uint t = (u.flags.w >> (i * 2)) & 3u;
			if (t == 0u) continue;
			float cx = u.film.x - 5000.0 - float(i) * 3000.0;
			float2 q = float2(p.x - cx, p.y - u.film.y);
			float dn;
			if (t == 1u) dn = abs(q.x) * 0.9 - notch - q.y;                 // V
			else if (t == 2u) dn = sp_rbox(q, float2(650.0, notch), 640.0); // U
			else dn = sp_rbox(q, float2(550.0, notch), 0.0);                // square
			film *= smoothstep(-aa, aa, dn);
		}
	}

	float opaque = 0.0;
	if (u.carr.x > 0.0) {
		float2 m = half_img + u.carr.x;
		uint s = u.flags.z;
		float rx = u.carr.y * (p.x > 0.0 ? sp_rough(p.y, s) : sp_rough(p.y, s + 8u));
		float ry = u.carr.y * (p.y > 0.0 ? sp_rough(p.x, s + 16u) : sp_rough(p.x, s + 24u));
		float dc = max(abs(p.x) - m.x - rx, abs(p.y) - m.y - ry);
		opaque = smoothstep(-aa, aa, dc);
	}

	float print = 0.0;
	if (u.flags2.x != 0 && u.print.z > 0.0) {
		// Texture rows: top band (above the image) first, then the bottom band.
		float tv = (abs(p.y) - u.print.y) / u.print.w;
		float tu = (p.x - u.print.x) / u.print.z;
		if (tv >= 0.0 && tv <= 1.0 && tu >= 0.0 && tu <= 1.0) {
			float2 t = float2(tu, (p.y < 0.0 ? 1.0 - tv : 1.0 + tv) * 0.5);
			print = glyphs.sample(smp, t, level(0)).x;
		}
	}
	print *= film * (1.0 - exposed);
	out.write(float4(film, exposed * film, print, opaque), gid);
}
