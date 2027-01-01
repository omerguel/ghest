// Ghest develop pipeline. Working space: linear Rec.2020, 1.0 = SDR diffuse white.
#include <metal_stdlib>
using namespace metal;

constant float3 LUMA_2020 = float3(0.2627, 0.6780, 0.0593);
// Offset for log luminance; keeps local operators calm near black.
constant float LOG_EPS = 1.0 / 4096.0;

static inline float3 mul3(constant float4* m, float3 c) {
	return float3(dot(m[0].xyz, c), dot(m[1].xyz, c), dot(m[2].xyz, c));
}

static inline float2 affine(constant float4* a, float2 p) {
	return float2(dot(a[0].xy, p) + a[0].z, dot(a[1].xy, p) + a[1].z);
}

// Projective map: rows hold (m00, m01, m02, 0), ...; divide by the w row.
static inline float2 proj_apply(constant float4* m, float2 p) {
	float3 h = float3(p, 1.0);
	return float2(dot(m[0].xyz, h), dot(m[1].xyz, h)) / dot(m[2].xyz, h);
}

static inline float max3(float3 c) { return max(c.r, max(c.g, c.b)); }
static inline float min3(float3 c) { return min(c.r, min(c.g, c.b)); }

static inline float log_lum(float3 c) {
	return log2(max(dot(c, LUMA_2020), 0.0) + LOG_EPS);
}

static inline float srgb_encode(float x) {
	return x <= 0.0031308 ? x * 12.92 : 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}
static inline float srgb_decode(float x) {
	return x <= 0.04045 ? x / 12.92 : pow((x + 0.055) / 1.055, 2.4);
}
static inline float3 srgb_encode3(float3 c) { return float3(srgb_encode(c.r), srgb_encode(c.g), srgb_encode(c.b)); }
static inline float3 srgb_decode3(float3 c) { return float3(srgb_decode(c.r), srgb_decode(c.g), srgb_decode(c.b)); }
// Signed sRGB curve for the mixes between nodes: sign(x) * encode(abs(x)), extended above 1.
static inline float curve_s(float x) { return copysign(srgb_encode(abs(x)), x); }
static inline float curve_s_inv(float x) { return copysign(srgb_decode(abs(x)), x); }
static inline float3 encode_s3(float3 c) { return float3(curve_s(c.r), curve_s(c.g), curve_s(c.b)); }
static inline float3 decode_s3(float3 c) { return float3(curve_s_inv(c.r), curve_s_inv(c.g), curve_s_inv(c.b)); }

// ---------------------------------------------------------------------------
// Ingest: 16-bit encoded source -> linear Rec.2020 half float.

enum : uint {
	TF_LINEAR = 0,
	TF_SRGB   = 1,
	TF_REC709 = 2,
	TF_PQ     = 3,
	TF_HLG    = 4,
	TF_GAMMA  = 5, // pure power law (Adobe RGB 2.2, ProPhoto 1.8)
};

struct Ingest_Uniforms {
	float4 to_2020[3];
	uint2  src_size;
	uint2  dst_size;
	uint   transfer;
	uint   src_stride; // pixels per row
	float  scale;      // source pixels per destination pixel, >= 1
	float  gamma;
	uint   row0;       // first destination row of this dispatch
	uint   src_row0;   // Windows: first source row in the band buffer (Metal: 0)
	uint2  _pad;
};

static float decode_channel(float x, uint tf, float gamma) {
	switch (tf) {
	case TF_SRGB:
		return srgb_decode(x);
	case TF_REC709:
		return pow(x, 2.4); // BT.1886 display EOTF
	case TF_PQ: {
		const float m1 = 0.1593017578125, m2 = 78.84375;
		const float c1 = 0.8359375, c2 = 18.8515625, c3 = 18.6875;
		float p = pow(x, 1.0 / m2);
		float nits = 10000.0 * pow(max(p - c1, 0.0) / (c2 - c3 * p), 1.0 / m1);
		return nits / 203.0;
	}
	case TF_HLG: {
		const float a = 0.17883277, b = 0.28466892, c = 0.55991073;
		return x <= 0.5 ? x * x / 3.0 : (exp((x - c) / a) + b) / 12.0;
	}
	case TF_GAMMA:
		return pow(x, gamma);
	default:
		return x;
	}
}

static float3 decode_pixel(ushort4 v, constant Ingest_Uniforms& u) {
	float3 c = float3(v.rgb) / 65535.0;
	c = float3(decode_channel(c.r, u.transfer, u.gamma), decode_channel(c.g, u.transfer, u.gamma), decode_channel(c.b, u.transfer, u.gamma));
	if (u.transfer == TF_HLG) {
		// HLG OOTF for a 1000 nit display, scaled so 203 nits = 1.0.
		float ys = max(dot(c, LUMA_2020), 0.0);
		c *= pow(ys, 0.2) * (1000.0 / 203.0);
	}
	return mul3(u.to_2020, c);
}

kernel void ingest(device const ushort4* src [[buffer(0)]],
                   constant Ingest_Uniforms& u [[buffer(1)]],
                   texture2d<half, access::write> dst [[texture(0)]],
                   uint2 tid [[thread_position_in_grid]]) {
	uint2 gid = uint2(tid.x, tid.y + u.row0);
	if (any(gid >= u.dst_size)) return;
	float3 c;
	if (u.scale <= 1.0) {
		c = decode_pixel(src[gid.y * u.src_stride + gid.x], u);
	} else {
		// Area average of the source footprint, in linear light.
		float2 p0 = float2(gid) * u.scale;
		float2 p1 = p0 + u.scale;
		uint2 a = uint2(floor(p0));
		uint2 b = min(uint2(ceil(p1)), u.src_size);
		float3 acc = 0.0;
		float wsum = 0.0;
		for (uint y = a.y; y < b.y; y++) {
			float wy = min(float(y + 1), p1.y) - max(float(y), p0.y);
			for (uint x = a.x; x < b.x; x++) {
				float w = wy * (min(float(x + 1), p1.x) - max(float(x), p0.x));
				acc += decode_pixel(src[y * u.src_stride + x], u) * w;
				wsum += w;
			}
		}
		c = acc / max(wsum, 1e-6);
	}
	dst.write(half4(half3(c), 1.0h), gid);
}

// ---------------------------------------------------------------------------
// Resample: geometry (orientation, straighten, crop) and scaling from the
// source mip chain. Rows map a canvas pixel center to source texel coordinates.

// Lensfun profile polynomial at s (lens/model.blood): 1 + s (d1 + s (d2 + s (d3 + s d4))).
static inline float lens_profile(float s, float4 pd) {
	return 1.0 + s * (pd.x + s * (pd.y + s * (pd.z + s * pd.w)));
}

struct Resample_Uniforms {
	float4 proj[3];     // canvas px + anchor -> oriented px (projective rows)
	float4 src_rows[2]; // oriented px -> source texels
	float4 lens_c;      // lens: center xy, k1, k2 (oriented px)
	float4 lens_ca;     // lens: 1 / half diagonal, red and blue chromatic aberration, w = 1 when the lens model is on
	float2 src_size;    // level 0 size in texels
	float  lod;
	float  footprint;   // canvas pixel size in texels of level `lod`
	uint2  dst_size;
	int2   anchor;      // anchored region: frame px of canvas (0, 0)
	float4 lens_pd;     // lens profile distortion: s^1..s^4 terms
	float4 lens_pt[2];  // lens profile TCA, red then blue: factor - 1, s, s^2
};

// Source texel of a canvas px center for one channel: tca is the profile TCA of the
// channel (see lens_pt), ca its lateral chromatic aberration from the sliders.
static inline float2 resample_warp(constant Resample_Uniforms& u, float2 c, float3 tca, float ca) {
	float2 q = proj_apply(u.proj, c);
	if (u.lens_ca.w != 0.0) {
		// Lens model (geometry.blood lens_distort): sliders, profile, then the channel's chromatic aberration.
		float2 d = q - u.lens_c.xy;
		float s = length(d) * u.lens_ca.x;
		float s2 = s * s;
		float f = (1.0 + s2 * (u.lens_c.z + s2 * u.lens_c.w)) * lens_profile(s, u.lens_pd);
		f *= (1.0 + tca.x + s * (tca.y + s * tca.z)) * (1.0 + ca * s2);
		q = u.lens_c.xy + d * f;
	}
	return affine(u.src_rows, q);
}

// One channel's color at canvas px c, from the source mip with the footprint taps.
static inline half3 resample_fetch(texture2d<half, access::sample> src, sampler smp, constant Resample_Uniforms& u, float2 c, float3 tca, float ca) {
	float2 p = resample_warp(u, c, tca, ca);
	float2 inv = 1.0 / u.src_size;
	float2 uv = p * inv;
	if (u.footprint <= 1.001) return src.sample(smp, uv, level(floor(u.lod))).rgb;
	// 2x2 bilinear taps spread over the pixel footprint (level is prefiltered).
	float2 ax = (resample_warp(u, c + float2(1, 0), tca, ca) - p) * inv * 0.25;
	float2 ay = (resample_warp(u, c + float2(0, 1), tca, ca) - p) * inv * 0.25;
	return (src.sample(smp, uv - ax - ay, level(floor(u.lod))).rgb +
	        src.sample(smp, uv + ax - ay, level(floor(u.lod))).rgb +
	        src.sample(smp, uv - ax + ay, level(floor(u.lod))).rgb +
	        src.sample(smp, uv + ax + ay, level(floor(u.lod))).rgb) * 0.25h;
}

kernel void resample(texture2d<half, access::sample> src [[texture(0)]],
                     texture2d<half, access::write> dst [[texture(1)]],
                     sampler smp [[sampler(0)]],
                     constant Resample_Uniforms& u [[buffer(0)]],
                     uint2 gid [[thread_position_in_grid]]) {
	if (any(gid >= u.dst_size)) return;
	float2 c = float2(gid) + float2(u.anchor) + 0.5;
	float2 p = resample_warp(u, c, float3(0.0), 0.0);
	bool inside = all(p >= -0.5) && all(p <= u.src_size + 0.5);
	half3 col;
	if (any(u.lens_ca.yz != 0.0) || any(u.lens_pt[0].xyz != 0.0) || any(u.lens_pt[1].xyz != 0.0)) {
		// Chromatic aberration: each channel comes from its own scaled position.
		col = half3(resample_fetch(src, smp, u, c, u.lens_pt[0].xyz, u.lens_ca.y).r,
		            resample_fetch(src, smp, u, c, float3(0.0), 0.0).g,
		            resample_fetch(src, smp, u, c, u.lens_pt[1].xyz, u.lens_ca.z).b);
	} else {
		col = resample_fetch(src, smp, u, c, float3(0.0), 0.0);
	}
	dst.write(half4(col, inside ? 1.0h : 0.0h), gid);
}

// ---------------------------------------------------------------------------
// Lens blur (develop/depth.blood), a canvas stage before the film. lens_coc writes the
// blur radius of each canvas px: zero inside the depth range, the ellipse or the band,
// growing outside it. A blur is a gather of the samples inside that radius, on a
// golden-angle disc. A sample counts when its own radius reaches the pixel, so sharp
// foreground does not take blurred background. Radii up to 2 factor are gathered at full
// resolution (lens_blur), larger ones on a copy at 1 / factor (lens_down, lens_gather)
// that lens_blur scales up.

struct Lens_Coc_Uniforms {
	float4 range; // radius of the full blur (canvas px), sharp depth from and to, focus: 0 depth, 1 round, 2 band
	float4 place; // round, band: center, unit x axis (stored px)
	float4 size;  // round, band: 1 / radii (stored px), 1 / feather
	float4 full;  // stored size, px
};

struct Lens_Blur_Uniforms {
	int2 lo;      // the image in canvas px [lo, hi)
	int2 hi;
	int2 origin;  // frame px of canvas px (0, 0)
	int  shape;   // 0 circle, 1 bubble, 2 five blades
	int  factor;  // canvas px per px of the small copy, 1 = no copy
};

kernel void lens_coc(texture2d<float, access::sample> depth [[texture(0)]],
                     texture2d<half, access::write> dst [[texture(1)]],
                     sampler smp [[sampler(0)]],
                     constant Resample_Uniforms& u [[buffer(0)]],
                     constant Lens_Coc_Uniforms& k [[buffer(1)]],
                     uint2 gid [[thread_position_in_grid]]) {
	if (any(gid >= u.dst_size)) return;
	float2 uv = resample_warp(u, float2(gid) + float2(u.anchor) + 0.5, float3(0.0), 0.0) / u.src_size;
	float t;
	if (k.range.w < 0.5) {
		// Depth 1 = nearest. The full blur is a quarter of the depth outside the sharp range.
		float d = depth.sample(smp, uv, level(0.0)).r;
		t = smoothstep(0.0, 0.25, max(k.range.y - d, 0.0) + max(d - k.range.z, 0.0));
	} else {
		float2 d = uv * k.full.xy - k.place.xy;
		float2 q = float2(dot(d, k.place.zw), dot(d, float2(-k.place.w, k.place.z))) * k.size.xy;
		float r = k.range.w > 1.5 ? abs(q.y) : length(q);
		t = pow(saturate((r - 1.0) * k.size.z), 1.15);
	}
	dst.write(half4(half(k.range.x * t)), gid);
}

// Shape weight of a sample at offset o (px) of a blur with radius R. Five blades: a
// regular pentagon of circumradius R. Bubble: bright samples count more.
static inline float lens_shape_w(float2 o, float R, float luma, int shape) {
	if (shape == 2) {
		const float sector = 1.2566371; // 2 pi / 5
		float phi = fmod(atan2(o.y, o.x) - 0.6283185 + 6.2831853, sector) - 0.5 * sector;
		float edge = R * 0.8090170 / cos(phi); // apothem cos(pi / 5) over the edge normal
		return 1.0 - smoothstep(edge - 1.0, edge + 1.0, length(o));
	}
	if (shape == 1) return 1.0 + 4.0 * luma * luma * luma * luma;
	return 1.0;
}

// The small copy: mean color, a = mean blur radius (canvas px).
kernel void lens_down(texture2d<half, access::read> src [[texture(0)]],
                      texture2d<half, access::read> coc [[texture(1)]],
                      texture2d<half, access::write> dst [[texture(2)]],
                      constant Lens_Blur_Uniforms& u [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
	uint2 m = uint2(src.get_width() - 1, src.get_height() - 1);
	float4 acc = 0.0;
	for (int j = 0; j < u.factor; j++) {
		for (int i = 0; i < u.factor; i++) {
			uint2 q = min(gid * uint(u.factor) + uint2(i, j), m);
			acc += float4(max(float3(src.read(q).rgb), 0.0), float(coc.read(q).r));
		}
	}
	dst.write(half4(acc / float(u.factor * u.factor)), gid);
}

kernel void lens_gather(texture2d<half, access::sample> src [[texture(0)]],
                        texture2d<half, access::write> dst [[texture(1)]],
                        sampler smp [[sampler(0)]],
                        constant Lens_Blur_Uniforms& u [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
	float2 inv = 1.0 / float2(src.get_width(), src.get_height());
	float4 center = float4(src.sample(smp, (float2(gid) + 0.5) * inv, level(0.0)));
	float f = float(u.factor);
	float R = center.a;
	if (R < f) {
		dst.write(half4(center), gid);
		return;
	}
	float2 at = (float2(gid) + 0.5) * f;
	int n = clamp(int(R / f * 12.0), 48, 192);
	float3 acc = center.rgb;
	float wsum = 1.0;
	for (int i = 0; i < n; i++) {
		float r = sqrt((float(i) + 0.5) / float(n));
		float th = float(i) * 2.3999632;
		float2 o = float2(cos(th), sin(th)) * (r * R);
		float2 q = at + o;
		if (any(q < float2(u.lo)) || any(q >= float2(u.hi))) continue;
		float4 c = float4(src.sample(smp, q / f * inv, level(0.0)));
		float w = saturate((c.a - r * R) / f + 1.0);
		if (w <= 0.0) continue;
		w *= lens_shape_w(o, R, dot(c.rgb, LUMA_2020), u.shape);
		acc += c.rgb * w;
		wsum += w;
	}
	dst.write(half4(half3(acc / wsum), half(R)), gid);
}

kernel void lens_blur(texture2d<half, access::read> src [[texture(0)]],
                      texture2d<half, access::read> coc [[texture(1)]],
                      texture2d<half, access::write> dst [[texture(2)]],
                      texture2d<half, access::read> wide_src [[texture(3)]],
                      constant Lens_Blur_Uniforms& u [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
	int2 size = int2(src.get_width(), src.get_height());
	if (any(int2(gid) >= size)) return;
	half4 center = src.read(gid);
	float R = float(coc.read(gid).r);
	if (R < 0.5) {
		dst.write(center, gid);
		return;
	}
	float f = float(u.factor);
	float mixed = u.factor > 1 ? smoothstep(f, 2.0 * f, R) : 0.0;
	float3 fine = 0.0, wide = 0.0;
	if (mixed < 1.0) {
		// Turned per frame px, so all regions of a frame agree.
		float2 fp = float2(int2(gid) + u.origin);
		float ang = 6.2831853 * fract(52.9829189 * fract(0.06711056 * fp.x + 0.00583715 * fp.y));
		int n = clamp(int(R * 6.0), 16, 64);
		float3 acc = max(float3(center.rgb), 0.0);
		float asum = 1.0;
		for (int k = 0; k < n; k++) {
			float r = sqrt((float(k) + 0.5) / float(n));
			float th = float(k) * 2.3999632 + ang;
			float2 o = float2(cos(th), sin(th)) * (r * R);
			int2 q = int2(floor(float2(gid) + 0.5 + o));
			// Samples past the edge of the image do not count: the gather stays one-sided there.
			if (any(q < u.lo) || any(q >= u.hi) || any(q < 0) || any(q >= size)) continue;
			float w = saturate(float(coc.read(uint2(q)).r) - r * R + 1.0);
			if (w <= 0.0) continue;
			float3 c = max(float3(src.read(uint2(q)).rgb), 0.0);
			w *= lens_shape_w(o, R, dot(c, LUMA_2020), u.shape);
			acc += c * w;
			asum += w;
		}
		fine = acc / asum;
	}
	if (mixed > 0.0) {
		// Bilinear, without the texels that are sharper than this px.
		float2 p = (float2(gid) + 0.5) / f - 0.5;
		int2 p0 = int2(floor(p));
		float2 t = p - float2(p0);
		int2 last = int2(wide_src.get_width(), wide_src.get_height()) - 1;
		float bsum = 0.0;
		for (int j = 0; j <= 1; j++) {
			for (int i = 0; i <= 1; i++) {
				float4 b = float4(wide_src.read(uint2(clamp(p0 + int2(i, j), int2(0), last))));
				float k2 = min(b.a / R, 1.0);
				float wb = (i == 1 ? t.x : 1.0 - t.x) * (j == 1 ? t.y : 1.0 - t.y) * (k2 * k2 + 1e-3);
				wide += b.rgb * wb;
				bsum += wb;
			}
		}
		wide /= max(bsum, 1e-6);
	}
	dst.write(half4(half3(mix(fine, wide, mixed)), center.a), gid);
}

// ---------------------------------------------------------------------------
// Retouch spots (develop/retouch.blood). Spot_Gpu: geom (center, radius, feather),
// src (offset, opacity, kind: 0 heal, 1 clone, 2 red eye, 3 remove), fit (heal:
// fit[0].w ring sample count; remove: patch first texel, width, height), red (pupil
// scale, darken).

struct Spot_Gpu {
	float4 geom;
	float4 src;
	float4 fit[3];
	float4 red;
	float4 box;   // stroke: min xy, max xy (texels, radius included)
	float4 path;  // stroke: point count (0 or 1 = circle), first index in the points buffer
};

struct Retouch_Uniforms {
	float2 src_size;
	uint   count;
	float  lod;   // the canvas mip (Resample_Uniforms.lod): the heal fit samples at it
};

// Source color at canvas px c moved by shift (texels), with the footprint taps.
static inline float3 retouch_fetch(texture2d<half, access::sample> src, sampler smp, constant Resample_Uniforms& u, float2 c, float2 shift) {
	float2 p = resample_warp(u, c, float3(0.0), 0.0) + shift;
	float2 inv = 1.0 / u.src_size;
	float2 uv = p * inv;
	if (u.footprint <= 1.001) return float3(src.sample(smp, uv, level(floor(u.lod))).rgb);
	float2 ax = (resample_warp(u, c + float2(1, 0), float3(0.0), 0.0) - resample_warp(u, c, float3(0.0), 0.0)) * inv * 0.25;
	float2 ay = (resample_warp(u, c + float2(0, 1), float3(0.0), 0.0) - resample_warp(u, c, float3(0.0), 0.0)) * inv * 0.25;
	return float3((src.sample(smp, uv - ax - ay, level(floor(u.lod))).rgb +
	               src.sample(smp, uv + ax - ay, level(floor(u.lod))).rgb +
	               src.sample(smp, uv - ax + ay, level(floor(u.lod))).rgb +
	               src.sample(smp, uv + ax + ay, level(floor(u.lod))).rgb) * 0.25h);
}

// Heal: the ring samples of each spot. Per sample: the position (texels, the circle
// edge or the stroke band) and the difference of the source at the sample and at
// the sample moved by the shift (src(q) - src(q + shift)). The apply interpolates
// these differences inside the spot (heal_correction), taken from 8 times coarser
// mips so that only the color and brightness offset is carried. Slot i of the ring buffer
// holds RETOUCH_BAND samples, two float4 each. fit[0].w is the sample count.
// One thread per spot.
#define RETOUCH_RING 64
#define RETOUCH_BAND 128
#define RETOUCH_RING_LOD 3.0 // the ring differences are read 3 mips up: the color offset, not the texture

kernel void retouch_fit(texture2d<half, access::sample> src [[texture(0)]],
                        device Spot_Gpu* spots [[buffer(0)]],
                        sampler smp [[sampler(0)]],
                        constant Retouch_Uniforms& u [[buffer(1)]],
                        device const float2* pts [[buffer(2)]],
                        device float4* ring [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
	uint i = gid.x; // dispatch is (count, 1): the helper uses a 2D threadgroup
	if (i >= u.count) return;
	Spot_Gpu s = spots[i];
	if (s.src.w != 0.0) return;
	float long_edge = max(u.src_size.x, u.src_size.y);
	float2 center = s.geom.xy * u.src_size;
	float R = s.geom.z * long_edge;
	float2 shift = s.src.xy * u.src_size;
	// Sample positions (texels): the circle edge, or per stroke point the band
	// sides at 1.15 and 1.45 radii along the path normal.
	float2 q_list[RETOUCH_BAND];
	int nq = 0;
	int np = int(s.path.x);
	if (np < 2) {
		for (int k = 0; k < RETOUCH_RING; k++) {
			float a = 6.2831853 * float(k) / float(RETOUCH_RING);
			q_list[nq++] = center + R * float2(cos(a), sin(a));
		}
	} else {
		uint first = uint(s.path.y);
		for (int j = 0; j < np; j++) {
			float2 pj = pts[first + j] * u.src_size;
			float2 t = pts[first + min(j + 1, np - 1)] * u.src_size - pts[first + max(j - 1, 0)] * u.src_size;
			float tl = length(t);
			float2 nrm = tl > 1e-6 ? float2(-t.y, t.x) / tl : float2(0.0, 1.0);
			for (int b = 0; b < 2; b++) {
				float d = R * (b == 0 ? 1.15 : 1.45);
				if (nq + 2 <= RETOUCH_BAND) {
					q_list[nq++] = pj + nrm * d;
					q_list[nq++] = pj - nrm * d;
				}
			}
		}
	}
	spots[i].fit[0].w = float(nq);
	device float4* out = ring + i * RETOUCH_BAND * 2;
	for (int k = 0; k < nq; k++) {
		float2 q = q_list[k];
		float3 d = float3(src.sample(smp, q / u.src_size, level(floor(u.lod + RETOUCH_RING_LOD))).rgb) - float3(src.sample(smp, (q + shift) / u.src_size, level(floor(u.lod + RETOUCH_RING_LOD))).rgb);
		out[2 * k] = float4(q, 0.0, 0.0);
		out[2 * k + 1] = float4(d, 0.0);
	}
}

// Remove: the patch at source texel p, bilinear over the patch texels. The box
// (texels) maps onto the patch's w x h texels.
static inline float3 remove_fetch(device const float4* patch, float2 p, Spot_Gpu s) {
	float2 wh = s.fit[0].yz;
	float2 t = (p - s.box.xy) / max(s.box.zw - s.box.xy, float2(1e-3)) * wh - 0.5;
	float2 fl = floor(t);
	float2 f = t - fl;
	float2 hi = wh - 1.0;
	float2 t0 = clamp(fl, float2(0.0), hi);
	float2 t1 = clamp(fl + 1.0, float2(0.0), hi);
	uint w = uint(wh.x);
	uint base = uint(s.fit[0].x);
	float3 a = patch[base + uint(t0.y) * w + uint(t0.x)].rgb;
	float3 b = patch[base + uint(t0.y) * w + uint(t1.x)].rgb;
	float3 c = patch[base + uint(t1.y) * w + uint(t0.x)].rgb;
	float3 d = patch[base + uint(t1.y) * w + uint(t1.x)].rgb;
	return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// Heal correction at source texel p: the Gaussian mean of the ring differences
// (sigma = R / 2, normalized, the nearest sample as the reference so no weight
// underflows). On the ring it is the ring difference, so the heal joins the photo
// with no seam, and inside it is smooth: no plane, no gray disc.
static inline float3 heal_correction(device const float4* ring, int n, float2 p, float R) {
	float dmin2 = 3.4e38;
	for (int k = 0; k < n; k++) {
		float2 e = p - ring[2 * k].xy;
		dmin2 = min(dmin2, dot(e, e));
	}
	float ks = 2.0 / max(R * R, 1.0);
	float ws = 0.0;
	float3 acc = 0.0;
	for (int k = 0; k < n; k++) {
		float2 e = p - ring[2 * k].xy;
		float w = exp(-(dot(e, e) - dmin2) * ks);
		ws += w;
		acc += w * ring[2 * k + 1].rgb;
	}
	return ws > 0.0 ? acc / ws : float3(0.0);
}

// Retouch: c.raw -> c.lin. Spots apply in order; each one blends its source
// (heal adds the fitted correction, remove takes its patch) with feathered alpha.
kernel void retouch(texture2d<half, access::read> base [[texture(0)]],
                    texture2d<half, access::sample> src [[texture(1)]],
                    texture2d<half, access::write> dst [[texture(2)]],
                    sampler smp [[sampler(0)]],
                    constant Resample_Uniforms& u [[buffer(0)]],
                    constant Retouch_Uniforms& r [[buffer(1)]],
                    device const Spot_Gpu* spots [[buffer(2)]],
                    device const float2* pts [[buffer(3)]],
                    device const float4* patch [[buffer(4)]],
                    device const float4* ring [[buffer(5)]],
                    uint2 gid [[thread_position_in_grid]]) {
	if (any(gid >= u.dst_size)) return;
	half4 b = base.read(gid);
	float2 c = float2(gid) + float2(u.anchor) + 0.5;
	float2 p = resample_warp(u, c, float3(0.0), 0.0);
	float long_edge = max(r.src_size.x, r.src_size.y);
	float3 col = float3(b.rgb);
	for (uint i = 0; i < r.count; i++) {
		Spot_Gpu s = spots[i];
		bool red = s.src.w == 2.0;
		bool remove = s.src.w == 3.0;
		float R = s.geom.z * long_edge * (red ? s.red.x : 1.0);
		float2 center = s.geom.xy * r.src_size;
		float dist;
		int np = int(s.path.x);
		// Pixels outside the box skip the spot.
		if (p.x < s.box.x || p.y < s.box.y || p.x > s.box.z || p.y > s.box.w) continue;
		if (np >= 2) {
			// Stroke: distance to the capsule chain.
			uint first = uint(s.path.y);
			float d2 = 1e30;
			for (int j = 0; j < np - 1; j++) {
				float2 a = pts[first + j] * r.src_size, ab = pts[first + j + 1] * r.src_size - a;
				float t = saturate(dot(p - a, ab) / max(dot(ab, ab), 1e-9));
				float2 e = p - (a + ab * t);
				d2 = min(d2, dot(e, e));
			}
			dist = sqrt(d2) / max(R, 1e-3);
		} else {
			dist = length(p - center) / max(R, 1e-3);
		}
		float edge = 1.0 / max(R, 1.0);
		float inner = min(1.0 - s.geom.w, 1.0 - edge);
		float a = (1.0 - smoothstep(inner, 1.0, dist)) * s.src.z;
		if (a <= 0.0) continue;
		if (red) {
			float ex = col.r - max(col.g, col.b);
			float w = saturate(ex / max(col.r, 1e-4) * 2.0 - 0.3);
			float Y = dot(col, LUMA_2020);
			col = mix(col, float3(Y * (1.0 - s.red.y)), w * a);
		} else {
			float3 v = remove ? remove_fetch(patch, p, s) : retouch_fetch(src, smp, u, c, s.src.xy * r.src_size);
			if (s.src.w == 0.0) v += heal_correction(ring + i * RETOUCH_BAND * 2, int(s.fit[0].w), p, R);
			col = mix(col, v, a);
		}
	}
	dst.write(half4(half3(col), b.a), gid);
}

// Proxy readback for the heal source search (develop/heal_search.blood): the
// ingested source at a smaller size, linear Rec.2020, one float4 per texel.
struct Proxy_Uniforms {
	uint2 size;
	float lod;
	uint  _pad;
};

kernel void proxy_read(texture2d<half, access::sample> src [[texture(0)]],
                       device float4* out [[buffer(0)]],
                       sampler smp [[sampler(0)]],
                       constant Proxy_Uniforms& u [[buffer(1)]],
                       uint2 gid [[thread_position_in_grid]]) {
	if (any(gid >= u.size)) return;
	float2 uv = (float2(gid) + 0.5) / float2(u.size);
	out[gid.y * u.size.x + gid.x] = float4(float3(src.sample(smp, uv, level(floor(u.lod))).rgb), 1.0);
}

// Region readback for generative remove (develop/remove.blood): texels origin ..
// origin + size of the ingested source at mip 0, linear Rec.2020, one float4 per texel.
struct Region_Uniforms {
	uint2 origin;
	uint2 size;
	float2 src_size;
	float2 _pad;
};

kernel void region_read(texture2d<half, access::sample> src [[texture(0)]],
                        device float4* out [[buffer(0)]],
                        sampler smp [[sampler(0)]],
                        constant Region_Uniforms& u [[buffer(1)]],
                        uint2 gid [[thread_position_in_grid]]) {
	if (any(gid >= u.size)) return;
	float2 uv = (float2(gid + u.origin) + 0.5) / u.src_size;
	out[gid.y * u.size.x + gid.x] = float4(float3(src.sample(smp, uv, level(0.0)).rgb), 1.0);
}

// ---------------------------------------------------------------------------
// Guided filter building blocks. Guide textures hold (I, I*I, p, I*p) with
// I = log2 luminance. Self-guided filters use p = I.

// Self-guided input (I, I*I) at half resolution: 2x2 box of the source.
kernel void guide_pack(texture2d<half, access::read> src [[texture(0)]],
                       texture2d<float, access::write> dst [[texture(1)]],
                       uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
	uint2 m = uint2(src.get_width() - 1, src.get_height() - 1);
	uint2 p = gid * 2;
	float4 acc = 0.0;
	for (uint j = 0; j < 2; j++) {
		for (uint i = 0; i < 2; i++) {
			float I = log_lum(float3(src.read(min(p + uint2(i, j), m)).rgb));
			acc += float4(I, I * I, 0.0, 0.0);
		}
	}
	dst.write(acc * 0.25, gid);
}

// Proxy guide with the dark channel (min over a 7x7 patch of rgb / airlight) as p.
kernel void dark_pack(texture2d<half, access::read> src [[texture(0)]],
                      texture2d<float, access::write> dst [[texture(1)]],
                      device const float4* air [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
	int2 size = int2(src.get_width(), src.get_height());
	if (any(int2(gid) >= size)) return;
	float3 inv_a = 1.0 / max(air[0].rgb, float3(0.02));
	float d = 1e9;
	for (int dy = -3; dy <= 3; dy++) {
		for (int dx = -3; dx <= 3; dx++) {
			int2 q = clamp(int2(gid) + int2(dx, dy), int2(0), size - 1);
			d = min(d, min3(float3(src.read(uint2(q)).rgb) * inv_a));
		}
	}
	d = saturate(d);
	float I = log_lum(float3(src.read(gid).rgb));
	dst.write(float4(I, I * I, d, I * d), gid);
}

kernel void downsample(texture2d<float, access::read> src [[texture(0)]],
                       texture2d<float, access::write> dst [[texture(1)]],
                       uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
	uint2 m = uint2(src.get_width() - 1, src.get_height() - 1);
	uint2 p = gid * 2;
	float4 a = src.read(min(p, m)) + src.read(min(p + uint2(1, 0), m)) +
	           src.read(min(p + uint2(0, 1), m)) + src.read(min(p + uint2(1, 1), m));
	dst.write(a * 0.25, gid);
}

struct Blur_Uniforms {
	int2  dir;
	int   radius;
	float inv_two_sigma2;
};

kernel void blur(texture2d<float, access::read> src [[texture(0)]],
                 texture2d<float, access::write> dst [[texture(1)]],
                 constant Blur_Uniforms& u [[buffer(0)]],
                 uint2 gid [[thread_position_in_grid]]) {
	int2 size = int2(src.get_width(), src.get_height());
	if (any(int2(gid) >= size)) return;
	float4 acc = 0.0;
	float wsum = 0.0;
	for (int i = -u.radius; i <= u.radius; i++) {
		int2 q = clamp(int2(gid) + u.dir * i, int2(0), size - 1);
		float w = exp(-float(i * i) * u.inv_two_sigma2);
		acc += src.read(uint2(q)) * w;
		wsum += w;
	}
	dst.write(acc / wsum, gid);
}

struct GF_Uniforms {
	float eps;
	uint  self_guided;
};

kernel void gf_coeffs(texture2d<float, access::read> m [[texture(0)]],
                      texture2d<float, access::write> ab [[texture(1)]],
                      constant GF_Uniforms& u [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= ab.get_width() || gid.y >= ab.get_height()) return;
	float4 v = m.read(gid);
	float mi = v.x, mii = v.y;
	float mp = u.self_guided ? v.x : v.z;
	float mip = u.self_guided ? v.y : v.w;
	float var = max(mii - mi * mi, 0.0);
	float a = (mip - mi * mp) / (var + u.eps);
	float b = mp - a * mi;
	ab.write(float4(a, b, 0.0, 0.0), gid);
}

// Airlight estimate: color of the brightest dark channel pixel of a small mip.
kernel void airlight(texture2d<half, access::read> src [[texture(0)]],
                     device float4* out [[buffer(0)]],
                     constant uint& lod [[buffer(1)]],
                     uint lid [[thread_index_in_threadgroup]]) {
	threadgroup float best_d[256];
	threadgroup float4 best_c[256];
	uint w = src.get_width(lod), h = src.get_height(lod);
	float bd = -1.0;
	float4 bc = float4(1.0);
	for (uint i = lid; i < w * h; i += 256) {
		float3 c = float3(src.read(uint2(i % w, i / w), lod).rgb);
		float d = min3(c);
		if (d > bd) {
			bd = d;
			bc = float4(c, 1.0);
		}
	}
	best_d[lid] = bd;
	best_c[lid] = bc;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (uint s = 128; s > 0; s >>= 1) {
		if (lid < s && best_d[lid + s] > best_d[lid]) {
			best_d[lid] = best_d[lid + s];
			best_c[lid] = best_c[lid + s];
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	if (lid == 0) {
		float3 a = best_c[0].rgb;
		// Keep the airlight bright and not too saturated.
		float m = max(max3(a), 0.25);
		a = mix(float3(m), max(a, 0.0), 0.6);
		out[0] = float4(a, 1.0);
	}
}

// ---------------------------------------------------------------------------
// Detail: noise reduction and sharpening on the canvas (linear light).

// Box downsample by an integer factor (color noise reduction input).
kernel void box_down(texture2d<half, access::read> src [[texture(0)]],
                     texture2d<half, access::write> dst [[texture(1)]],
                     constant uint& factor [[buffer(0)]],
                     uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
	uint2 m = uint2(src.get_width() - 1, src.get_height() - 1);
	float3 acc = 0.0;
	for (uint j = 0; j < factor; j++) {
		for (uint i = 0; i < factor; i++) {
			acc += max(float3(src.read(min(gid * factor + uint2(i, j), m)).rgb), 0.0);
		}
	}
	dst.write(half4(half3(acc / float(factor * factor)), 1.0h), gid);
}

// Low resolution chroma, luminance weighted: rgb sum / Y sum over a 5x5 patch.
kernel void chroma_low(texture2d<half, access::read> src [[texture(0)]],
                       texture2d<half, access::write> dst [[texture(1)]],
                       uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
	int2 size = int2(src.get_width(), src.get_height());
	float3 center = float3(src.read(gid).rgb);
	float ic = log_lum(center);
	float3 acc = 0.0;
	float ysum = 0.0;
	for (int dy = -2; dy <= 2; dy++) {
		for (int dx = -2; dx <= 2; dx++) {
			int2 q = clamp(int2(gid) + int2(dx, dy), int2(0), size - 1);
			float3 c = max(float3(src.read(uint2(q)).rgb), 0.0);
			float y = dot(c, LUMA_2020);
			float di = log2(y + LOG_EPS) - ic;
			float w = exp(-float(dx * dx + dy * dy) / 4.5 - di * di * 2.0);
			acc += c * w;
			ysum += y * w;
		}
	}
	float3 chroma = ysum > 1e-7 ? acc / ysum : float3(1.0);
	dst.write(half4(half3(chroma), half(ic)), gid);
}

struct Detail_Uniforms {
	float lum_amount;  // 0..1, 0 = off
	float lum_sigma;   // range sigma in stops
	float color_amount;
	uint  flags;       // 1 = luminance NR, 2 = color NR
	float2 lo_scale;   // canvas px -> chroma_lo px
	float2 _pad;
};

kernel void detail(texture2d<half, access::read> src [[texture(0)]],
                   texture2d<half, access::read> chroma [[texture(1)]],
                   texture2d<half, access::write> dst [[texture(2)]],
                   constant Detail_Uniforms& u [[buffer(0)]],
                   uint2 gid [[thread_position_in_grid]]) {
	int2 size = int2(src.get_width(), src.get_height());
	if (any(int2(gid) >= size)) return;
	half4 s = src.read(gid);
	float3 rgb = max(float3(s.rgb), 0.0);
	float y = dot(rgb, LUMA_2020);
	float I = log2(y + LOG_EPS);

	if (u.flags & 1) {
		// Edge-aware 5x5 bilateral on log luminance.
		float inv_r = 1.0 / (2.0 * u.lum_sigma * u.lum_sigma);
		float acc = 0.0, wsum = 0.0;
		for (int dy = -2; dy <= 2; dy++) {
			for (int dx = -2; dx <= 2; dx++) {
				int2 q = clamp(int2(gid) + int2(dx, dy), int2(0), size - 1);
				float iq = log_lum(float3(src.read(uint2(q)).rgb));
				float d = iq - I;
				float w = exp(-float(dx * dx + dy * dy) / 4.5 - d * d * inv_r);
				acc += iq * w;
				wsum += w;
			}
		}
		float In = mix(I, acc / wsum, u.lum_amount);
		float yn = max(exp2(In) - LOG_EPS, 0.0);
		rgb *= y > 1e-7 ? yn / y : 1.0;
		y = yn;
		I = In;
	}

	if (u.flags & 2) {
		// Joint bilateral upsampling of the low resolution chroma.
		float2 lp = (float2(gid) + 0.5) * u.lo_scale - 0.5;
		int2 l0 = int2(floor(lp));
		float2 f = lp - float2(l0);
		int2 lsize = int2(chroma.get_width(), chroma.get_height());
		float3 acc = 0.0;
		float wsum = 0.0;
		for (int j = 0; j <= 1; j++) {
			for (int i = 0; i <= 1; i++) {
				int2 q = clamp(l0 + int2(i, j), int2(0), lsize - 1);
				half4 c = chroma.read(uint2(q));
				float wb = (i ? f.x : 1.0 - f.x) * (j ? f.y : 1.0 - f.y);
				float d = float(c.a) - I;
				float w = wb * exp(-d * d * 4.0) + 1e-5;
				acc += float3(c.rgb) * w;
				wsum += w;
			}
		}
		float3 denoised = (acc / wsum) * y;
		rgb = mix(rgb, denoised, u.color_amount);
	}
	dst.write(half4(half3(rgb), s.a), gid);
}

// Film base (develop/film.blood film chroma): the canvas without its sensor
// noise, the film input. Luminance: a sigma filter whose range follows the
// noise at the pixel (sigma^2 = a Y + b), so edges and texture above the noise
// stay. Chroma: the low resolution chroma (luminance guided), as far as the
// noise is a visible share of the pixel.
struct Film_Base_Uniforms {
	float2 lo_scale; // canvas px -> chroma px
	float2 noise;    // sigma^2 = x Y + y, canvas units at the canvas scale
};

kernel void film_base(texture2d<half, access::read> src [[texture(0)]],
                      texture2d<half, access::read> chroma [[texture(1)]],
                      texture2d<half, access::write> dst [[texture(2)]],
                      constant Film_Base_Uniforms& u [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
	int2 size = int2(src.get_width(), src.get_height());
	if (any(int2(gid) >= size)) return;
	half4 s = src.read(gid);
	float3 rgb = max(float3(s.rgb), 0.0);
	float y = dot(rgb, LUMA_2020);
	float var = u.noise.x * y + u.noise.y;
	float inv_r = 1.0 / (8.0 * var); // range sigma 2 sigma
	float acc = 0.0, wsum = 0.0;
	for (int dy = -3; dy <= 3; dy++) {
		for (int dx = -3; dx <= 3; dx++) {
			int2 q = clamp(int2(gid) + int2(dx, dy), int2(0), size - 1);
			float yq = dot(max(float3(src.read(uint2(q)).rgb), 0.0), LUMA_2020);
			float d = yq - y;
			float w = exp(-float(dx * dx + dy * dy) / 8.0 - d * d * inv_r);
			acc += yq * w;
			wsum += w;
		}
	}
	float yb = acc / wsum;
	float I = log2(yb + LOG_EPS);

	float2 lp = (float2(gid) + 0.5) * u.lo_scale - 0.5;
	int2 l0 = int2(floor(lp));
	float2 f = lp - float2(l0);
	int2 lsize = int2(chroma.get_width(), chroma.get_height());
	float3 cacc = 0.0;
	float cw = 0.0;
	for (int j = 0; j <= 1; j++) {
		for (int i = 0; i <= 1; i++) {
			int2 q = clamp(l0 + int2(i, j), int2(0), lsize - 1);
			half4 c = chroma.read(uint2(q));
			float wb = (i ? f.x : 1.0 - f.x) * (j ? f.y : 1.0 - f.y);
			float d = float(c.a) - I;
			float w = wb * exp(-d * d * 4.0) + 1e-5;
			cacc += float3(c.rgb) * w;
			cw += w;
		}
	}
	float3 cs = cacc / cw;
	float3 cf = y > 1e-7 ? rgb / y : cs;
	float rel = sqrt(var) / max(y, sqrt(u.noise.y) + 1e-6);
	float3 c = mix(cf, cs, smoothstep(0.01, 0.04, rel));
	dst.write(half4(half3(c * yb), s.a), gid);
}

// The noise back onto the film result of the base: per channel canvas / base,
// so the film's per-layer curves and interlayer effects neither amplify it nor
// turn luminance noise into colour noise. Gain 1 (as the hue-preserving
// film-off tone shows it), less where the film shows the pixel brighter than
// film-off (its lifted shadows): the noise is never more in display light than
// without the film. floor: the read noise.
struct Film_Restore_Uniforms {
	float floor;
	float off_gain; // film-off exposure: canvas -> display linear (before its tone)
	float noise;    // 1 = restore the noise
	float skin;     // lab skin handling: chroma ratio cap, 0 = off
	float4 wb[3];   // canvas -> scene white balance (rows)
	float4 lms[3];  // Rec.2020 -> OkLab LMS (rows)
	float4 rgb[3];  // OkLab LMS -> Rec.2020 (rows)
	float4 skin_hue; // x: hue drift limit; y: use the person matte; x=0: legacy
};

// OkLab L, C, hue (degrees) of linear Rec.2020.
static float3 restore_oklch(float3 rgb, constant Film_Restore_Uniforms& u) {
	float3 lms = max(float3(dot(u.lms[0].xyz, rgb), dot(u.lms[1].xyz, rgb), dot(u.lms[2].xyz, rgb)), 0.0);
	lms = pow(lms, float3(1.0 / 3.0));
	float L = dot(lms, float3(0.2104542553, 0.7936177850, -0.0040720468));
	float a = dot(lms, float3(1.9779984951, -2.4285922050, 0.4505937099));
	float b = dot(lms, float3(0.0259040371, 0.7827717662, -0.8086757660));
	return float3(L, sqrt(a * a + b * b), atan2(b, a) * 57.29578);
}

// Lab skin handling: classify the smooth input, then bound skin hue drift and
// chroma in OkLab without changing film lightness. Saturated orange objects
// are outside the mask. Older edits keep the chroma-only RGB correction.
static float3 restore_skin(float3 o, float3 scene, float person, constant Film_Restore_Uniforms& u) {
	float3 sc = restore_oklch(scene, u);
	float3 oc = restore_oklch(o, u);
	if (sc.x < 1e-3 || oc.x < 1e-3 || oc.y < 1e-4) return o;
	float rs = sc.y / sc.x;
	// Skin hue 30-80 deg OkLab. V6 keeps more naturally coloured skin at full
	// weight, with the same cutoff that excludes saturated orange objects.
	float w = smoothstep(15.0, 30.0, sc.z) * (1.0 - smoothstep(80.0, 95.0, sc.z));
	w *= u.skin_hue.z > 0.0 ? 1.0 - smoothstep(0.22, 0.25, rs) :
	     (u.skin_hue.x > 0.0 ? 1.0 - smoothstep(0.18, 0.25, rs) : 1.0 - smoothstep(0.2, 0.3, rs));
	w *= smoothstep(0.02, 0.05, rs);
	w *= person;
	float cap = rs * u.skin * oc.x;
	if (u.skin_hue.x > 0.0) {
		if (w <= 0.0) return o;
		// Match the input hue, with a small stock-dependent departure allowed.
		// Use the shortest arc so the hue wrap cannot cause a discontinuity.
		float d = oc.z - sc.z;
		d -= 360.0 * floor((d + 180.0) / 360.0);
		float h = oc.z + w * (u.skin_hue.x * tanh(d / u.skin_hue.x) - d);
		float limited = min(oc.y, cap);
		if (u.skin_hue.z > 0.0) {
			// A continuous shoulder keeps colour differences in cheeks and
			// highlights instead of flattening them at a hard chroma ceiling.
			float knee = 0.8 * cap, span = max(cap - knee, 1e-6);
			limited = oc.y <= knee ? oc.y : knee + span * (1.0 - exp(-(oc.y - knee) / span));
		}
		float C = mix(oc.y, limited, w);
		float a = C * cos(h * 0.017453293), b = C * sin(h * 0.017453293);
		float3 lms = float3(oc.x + 0.3963377774 * a + 0.2158037573 * b,
		                    oc.x - 0.1055613458 * a - 0.0638541728 * b,
		                    oc.x - 0.0894841775 * a - 1.2914855480 * b);
		lms = lms * lms * lms;
		return max(float3(dot(u.rgb[0].xyz, lms), dot(u.rgb[1].xyz, lms), dot(u.rgb[2].xyz, lms)), 0.0);
	}
	if (w <= 0.0 || oc.y <= cap) return o;
	float k = mix(1.0, cap / oc.y, w);
	float y = dot(o, float3(0.2627, 0.6780, 0.0593));
	return max(y + (o - y) * k, 0.0);
}

// The noise back onto the film result of the base: per channel canvas / base,
// so the film's per-layer curves and interlayer effects neither amplify it nor
// turn luminance noise into colour noise. Gain 1 (as the hue-preserving
// film-off tone shows it), less where the film shows the pixel brighter than
// film-off (its lifted shadows): the noise is never more in display light than
// without the film. floor: the read noise. Then the lab skin handling.
kernel void film_restore(texture2d<float, access::read> film [[texture(0)]],
                         texture2d<half, access::read> full [[texture(1)]],
                         texture2d<half, access::read> base [[texture(2)]],
                         texture2d<float, access::write> dst [[texture(3)]],
                         texture2d<half, access::read> person [[texture(4)]],
                         constant Film_Restore_Uniforms& u [[buffer(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
	float4 o = film.read(gid);
	float3 f = max(float3(full.read(gid).rgb), 0.0);
	float3 b = max(float3(base.read(gid).rgb), 0.0);
	float3 r = o.rgb;
	if (u.noise > 0.0) {
		float yo = dot(max(o.rgb, 0.0), LUMA_2020);
		float g = min(1.0, dot(b, LUMA_2020) * u.off_gain / max(yo, 1e-6));
		r = o.rgb * (1.0 + g * ((f + u.floor) / (b + u.floor) - 1.0));
	}
	if (u.skin > 0.0) {
		// The scene colour from the smooth base (noise does not vote).
		float3 sc = float3(dot(u.wb[0].xyz, b), dot(u.wb[1].xyz, b), dot(u.wb[2].xyz, b));
		r = restore_skin(r, sc, u.skin_hue.y > 0.0 ? float(person.read(gid).r) : 1.0, u);
	}
	dst.write(float4(r, o.a), gid);
}

struct Sharpen_Uniforms {
	int   radius;  // <= SHARPEN_MAX_RADIUS
	float inv_two_sigma2;
	float amount;
	float limit;   // halo limit in stops (from detail)
	float mask_lo; // edge mask threshold, gradient in stops per pixel
	float mask_hi;
	float2 _pad;
};

#define SHARPEN_TG 16
#define SHARPEN_MAX_RADIUS 8
#define SHARPEN_TILE (SHARPEN_TG + 2 * SHARPEN_MAX_RADIUS)

// Unsharp mask on log luminance in one pass: the tile of log luminance and the
// horizontal blur live in threadgroup memory. Dispatch with 16x16 threadgroups.
kernel void sharpen(texture2d<half, access::read> src [[texture(0)]],
                    texture2d<half, access::write> dst [[texture(1)]],
                    constant Sharpen_Uniforms& u [[buffer(0)]],
                    uint2 gid [[thread_position_in_grid]],
                    uint2 tid [[thread_position_in_threadgroup]],
                    uint2 tg [[threadgroup_position_in_grid]]) {
	threadgroup float tile[SHARPEN_TILE * SHARPEN_TILE];
	threadgroup float hblur[SHARPEN_TILE * SHARPEN_TG];
	int2 size = int2(src.get_width(), src.get_height());
	int r = u.radius;
	int span = SHARPEN_TG + 2 * r;
	int2 base = int2(tg) * SHARPEN_TG - r;
	uint lid = tid.y * SHARPEN_TG + tid.x;
	for (int i = int(lid); i < span * span; i += SHARPEN_TG * SHARPEN_TG) {
		int2 q = clamp(base + int2(i % span, i / span), int2(0), size - 1);
		tile[i] = log_lum(float3(src.read(uint2(q)).rgb));
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (int row = int(tid.y); row < span; row += SHARPEN_TG) {
		float acc = 0.0, wsum = 0.0;
		for (int i = -r; i <= r; i++) {
			float w = exp(-float(i * i) * u.inv_two_sigma2);
			acc += tile[row * span + int(tid.x) + r + i] * w;
			wsum += w;
		}
		hblur[row * SHARPEN_TG + tid.x] = acc / wsum;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (any(int2(gid) >= size)) return;
	float acc = 0.0, wsum = 0.0;
	for (int i = -r; i <= r; i++) {
		float w = exp(-float(i * i) * u.inv_two_sigma2);
		acc += hblur[(int(tid.y) + r + i) * SHARPEN_TG + tid.x] * w;
		wsum += w;
	}
	int c = (int(tid.y) + r) * span + int(tid.x) + r;
	float I = tile[c];
	float d = I - acc / wsum;
	d = u.limit * tanh(d / u.limit);
	float mask = 1.0;
	if (u.mask_hi > 0.0) {
		float gx = tile[c + 1] - tile[c - 1];
		float gy = tile[c + span] - tile[c - span];
		mask = smoothstep(u.mask_lo, u.mask_hi, 0.5 * length(float2(gx, gy)));
	}
	half4 s = src.read(gid);
	dst.write(half4(half3(float3(s.rgb) * exp2(u.amount * d * mask)), s.a), gid);
}

// ---------------------------------------------------------------------------
// Develop: all per-pixel adjustments, writes linear output (Display P3 for view).

enum : uint {
	F_DEHAZE   = 1u << 0,
	F_TEXTURE  = 1u << 1,
	F_CLARITY  = 1u << 2,
	F_TONE_LOC = 1u << 3,
	F_CURVES   = 1u << 4,
	F_COLOR    = 1u << 5,
	F_GRADE    = 1u << 6,
	F_VIGNETTE = 1u << 7,
	F_GRAIN    = 1u << 8,
	F_EXPORT   = 1u << 9,
	F_FILM     = 1u << 10, // read the film result instead of scene edits + tone
	F_EXPAND   = 1u << 11, // film scene pass: display-referred source, reopen its compressed highlights
	F_ANCHORED = 1u << 12, // zoomed view: c2p, c2o, c2v map frame px; canvas px + anchor = frame px
	F_LENS_DISTORT  = 1u << 14, // lens_c: radial distortion of the source
	F_LENS_VIGNETTE = 1u << 15, // lens_opt: optical vignette, before tone
	F_DEFRINGE      = 1u << 16, // def_p, def_g: purple and green chroma reduction
	F_MASKS         = 1u << 17, // mask_head, mask_adj, mask_ext: local adjustments (develop/mask.blood)
	F_LOCAL_SHARP   = 1u << 18, // local_sharp: local sharpness (develop/passes.blood encode_local)
	F_LOCAL_NOISE   = 1u << 19, // nr_full: local luminance noise reduction
	F_SHADOW_TINT   = 1u << 20, // calibration shadows tint (look_misc.x)
	F_POINT         = 1u << 21, // point color samples (point, point_info)
	F_PROOF         = 1u << 22, // soft proof table (proof.blood), before the output
	F_CAMERA        = 1u << 23, // camera profile tables (dcp_hsm, dcp_lt, dcp_info, buffer 5)
	F_SPOT_VIEW     = 1u << 24, // retouch spots view: high-pass edges of the canvas (develop_t)
	F_CUBE          = 1u << 25, // creative LUT after the local colors (cube_*, buffer 6)
	F_CUBE_SCENE    = 1u << 26, // camera LUT in the place of the base tone (cube_*, buffer 6)
	F_CUBE_ORDER    = 1u << 27, // a creative LUT is set (any Amount): camera profile first
	F_NODE          = 1u << 28, // node pass of the graph: input texture (slot 6), key and mix in the kernel
	F_GRADE_TOOLS   = 1u << 29, // density, roll-off and color curves
};

struct Develop_Uniforms {
	float4 wb[3];           // WB and exposure, Rec.2020 rows
	float4 out_m[3];        // Rec.2020 -> output linear rows
	float4 out_luma;
	float4 lms_from_rgb[3]; // OkLab M1 for Rec.2020 input
	float4 rgb_from_lms[3];
	float4 c2p[2];          // canvas px -> proxy uv
	float4 c2o[3];          // canvas px -> oriented image px before the lens model (projective rows)
	float4 c2v[2];          // canvas px -> crop space [-1, 1] (vignette)
	float4 lens_c;          // lens: center xy, k1, k2 (oriented px)
	float4 lens_opt;        // optical vignette: amount, midpoint (0..1), 1 / half diagonal
	float4 def_p;           // purple fringe: hue lo, hi (radians), amount, 0
	float4 def_g;           // green fringe: same
	float4 hsl_center[2];   // band hue centers (radians, ascending)
	float4 hsl_hue[2];      // hue shift (radians)
	float4 hsl_sat[2];      // chroma scale - 1
	float4 hsl_lum[2];      // stops
	float4 grade[4];        // shadows, midtones, highlights, global: (a, b, stops, 0)
	float4 tex_uv;          // canvas px -> ab_tex uv (xy)
	int2   image_origin;    // output px of the frame origin
	int2   image_size;      // frame size in output px
	int2   canvas_origin;   // frame px of canvas (0, 0)
	int2   canvas_size;
	float  log_gain;        // log2 luminance gain of WB + exposure (for bases)
	float  texture;
	float  clarity;
	float  dehaze;
	float  shadows;
	float  highlights;
	float  tone_k, tone_w, tone_t, tone_p;
	uint   tone_mode;       // 0 identity, 1 compress, 2 expand
	float  contrast_gamma;
	float  contrast_pivot;  // perceptual pivot (relative to T)
	float  blacks;
	float  vibrance;
	float  saturation;
	float  grade_width;
	float  grade_balance;   // exponent on L
	float  vig_amount, vig_start, vig_width;
	float  grain_amount, grain_cell, grain_gain;
	uint   flags;
	float  scene_whites;    // film mode: highlight gain in stops
	int2   anchor;          // F_ANCHORED: frame px of canvas (0, 0), else 0
	float4 scene_pts;       // film mode: frame 1 %, median, 99 % points (stops vs 0.18); w = 1 when known
	int2   dst_offset;      // F_ANCHORED develop pass: dst texel of thread (0, 0)
	int2   _pad2;
	float4 dodge;           // film mode: printer's dodge, x strength, y knee (stops under the median), z max lift (stops), w bright edge margin (stops)
	float4 burn;            // film mode: printer's burn, x strength, y knee (stops over the median), z max (stops), w dark edge margin (stops)
	float4 print_mask;      // film mode: x share of the dodge's slope a pixel's deviation from the local base gets, y soft limit of that deviation (stops)
	float4 mask_head[16];   // local adjustments: component count per group (develop/mask.blood)
	float4 mask_adj[80];    // local adjustment values per group, 5 float4 (LOCAL_* order)
	float4 overlay;         // mask overlay: rgb, group index + 1 + 16 * (component + 1) (0 = off)
	float4 look_misc;       // shadow tint (-1..1), vignette roundness (-1..1), vignette highlights (0..1), grain roughness (0..1)
	float4 expand;          // film scene pass, JPEG / HEIC: highlight reopening, toe reopening (1 - log slope), saturation
	float4 vig_aspect;      // vignette roundness: oriented image size / larger side (xy)
	float4 point_info;      // point color: sample count, visualized sample + 1 (0 = off)
	float4 pc_rec[24];       // point color: per sample, OkLab color; shifts (hue, sat, lum); range (hue, sat, lum), variance
	float4 dcp_hsm;         // camera profile hue, sat, value divisions of the HueSatMap (0 = none)
	float4 dcp_lt;          // same for the LookTable
	float4 dcp_info;        // camera profile: amount (0..2), HueSatMap and LookTable offsets (floats)
	float4 lens_pd;         // lens profile distortion: s^1..s^4 terms
	float4 lens_vig;        // lens profile vignette: gain s^2, s^4, s^6 terms, amount
	float4 lens_blur;       // w: 4 or more shows the depth map (depth.blood)
	float4 lens_depth_q[2]; // oriented px -> depth map uv (affine rows)
	float4 cube_in[3];      // Rec.2020 -> linear input of the LUT
	float4 cube_out[3];     // linear output of the LUT -> Rec.2020
	float4 cube_res[3];     // outside the domain: linear input -> linear output (cubelut.fit_residual)
	float4 cube_d1;         // 1D: domain low, w = entries (0 = none)
	float4 cube_k1;         // 1D: (entries - 1) / (high - low)
	float4 cube_d3;         // 3D: domain low, w = nodes per side (0 = none)
	float4 cube_k3;         // 3D: (nodes - 1) / (high - low)
	float4 cube_lo;         // first table: domain low, w = amount 0..1 (1 in the scene stage)
	float4 cube_hi;         // first table: domain high, w = input curve + 16 * output curve
	float4 cube_scene;      // scene stage: x contrast gamma, y blacks, z whites, w amount 0..1
	uint   node_key_mask[12]; // node pass: group bit mask of each key chain entry, outer to inner
	uint   node_key_inv[12];  // node pass: invert flag of each key chain entry
	uint   node_keys;       // node pass: key chain entries (0 = key 1)
	float  node_amount;     // node pass: grade amount 0..100
	uint   node_mode;       // 0 off, 1 mix with input image, 2 graded color + key in alpha
	uint   node_src;        // 0 color from canvas, 1 color from input texture (slot 6)
	uint   node_last;       // 1 last pass (output transform and tail), 0 intermediate image
	uint   node_pad[3];
	float  pivot_stops;     // user contrast pivot, stops around middle gray
	float  density;         // Density slider / 100
	float  rolloff_hi;      // highlight roll-off, 0..1
	float  rolloff_lo;      // shadow roll-off, 0..1
	float4 srgb_from_rgb[3]; // Rec.2020 -> linear sRGB
	float4 rgb_from_srgb[3]; // linear sRGB -> Rec.2020
};

static float shoulder(float x, constant Develop_Uniforms& u) {
	if (u.tone_mode == 0 || x <= u.tone_k) return x;
	float u01 = (x - u.tone_k) / (u.tone_w - u.tone_k);
	if (u01 >= 1.0) return u.tone_t;
	float h = u.tone_mode == 1 ? 1.0 - pow(1.0 - u01, u.tone_p)
	                           : u01 * u.tone_p + (1.0 - u.tone_p) * u01 * u01;
	return u.tone_k + (u.tone_t - u.tone_k) * h;
}

// Scalar display tone function on linear values: shoulder, blacks, contrast.
static float tone(float x, constant Develop_Uniforms& u) {
	x = shoulder(max(x, 0.0), u);
	if (u.blacks == 0.0 && u.contrast_gamma == 1.0) return x;
	float t = u.tone_t;
	float v = pow(x / t, 1.0 / 2.2);
	if (u.blacks != 0.0) {
		// Endpoint move of the darkest tones in perceptual space.
		float w = saturate(1.0 - v / 0.45);
		v = max(v + u.blacks * w * w, 0.0);
	}
	if (u.contrast_gamma != 1.0 && v < 1.0) {
		float p = u.contrast_pivot;
		v = v < p ? p * pow(v / p, u.contrast_gamma)
		          : 1.0 - (1.0 - p) * pow((1.0 - v) / (1.0 - p), u.contrast_gamma);
	}
	return pow(v, 2.2) * t;
}

// Display tone position (0..1 perceptual) of a scene luminance, for tonal weights.
static float tone_position(float y, constant Develop_Uniforms& u) {
	return pow(saturate(shoulder(y, u) / u.tone_t), 1.0 / 2.2);
}

static float4 sample_bspline(texture2d<float, access::sample> t, sampler s, float2 uv) {
	float2 size = float2(t.get_width(), t.get_height());
	float2 p = uv * size - 0.5;
	float2 i = floor(p);
	float2 f = p - i;
	float2 f2 = f * f, f3 = f2 * f;
	float2 w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
	float2 w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
	float2 w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
	float2 w3 = f3 / 6.0;
	float2 g0 = w0 + w1, g1 = w2 + w3;
	float2 h0 = (i - 0.5 + w1 / g0) / size;
	float2 h1 = (i + 1.5 + w3 / g1) / size;
	return g0.y * (g0.x * t.sample(s, h0) + g1.x * t.sample(s, float2(h1.x, h0.y))) +
	       g1.y * (g0.x * t.sample(s, float2(h0.x, h1.y)) + g1.x * t.sample(s, h1));
}

// sample_bspline with q in texel units (texel k covers [k, k + 1)) and exact
// float weights from texel reads: unlike the sampler, the result does not
// depend on the texture size, so regions of any size agree (F_ANCHORED).
static float4 sample_bspline_px(texture2d<float, access::sample> t, float2 q) {
	float2 p = q - 0.5;
	float2 i = floor(p);
	float2 f = p - i;
	float2 f2 = f * f, f3 = f2 * f;
	float4 wx = float4((1.0 - 3.0 * f.x + 3.0 * f2.x - f3.x) / 6.0, (4.0 - 6.0 * f2.x + 3.0 * f3.x) / 6.0,
	                   (1.0 + 3.0 * f.x + 3.0 * f2.x - 3.0 * f3.x) / 6.0, f3.x / 6.0);
	float4 wy = float4((1.0 - 3.0 * f.y + 3.0 * f2.y - f3.y) / 6.0, (4.0 - 6.0 * f2.y + 3.0 * f3.y) / 6.0,
	                   (1.0 + 3.0 * f.y + 3.0 * f2.y - 3.0 * f3.y) / 6.0, f3.y / 6.0);
	int2 m = int2(t.get_width() - 1, t.get_height() - 1);
	int2 b = int2(i) - 1;
	float4 acc = 0.0;
	for (int y = 0; y < 4; y++) {
		float4 row = 0.0;
		int yy = clamp(b.y + y, 0, m.y);
		for (int x = 0; x < 4; x++) row += t.read(uint2(clamp(b.x + x, 0, m.x), yy)) * wx[x];
		acc += row * wy[y];
	}
	return acc;
}

static inline float cbrt_s(float x) { return copysign(pow(abs(x), 1.0 / 3.0), x); }

static float3 to_oklab(float3 rgb, constant Develop_Uniforms& u) {
	float3 lms = mul3(u.lms_from_rgb, rgb);
	lms = float3(cbrt_s(lms.x), cbrt_s(lms.y), cbrt_s(lms.z));
	return float3(0.2104542553 * lms.x + 0.7936177850 * lms.y - 0.0040720468 * lms.z,
	              1.9779984951 * lms.x - 2.4285922050 * lms.y + 0.4505937099 * lms.z,
	              0.0259040371 * lms.x + 0.7827717662 * lms.y - 0.8086757660 * lms.z);
}

static float3 from_oklab(float3 lab, constant Develop_Uniforms& u) {
	float3 lms = float3(lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z,
	                    lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z,
	                    lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z);
	return mul3(u.rgb_from_lms, lms * lms * lms);
}

// Density: subtractive saturation on the sRGB encoded display color. V stays, S is scaled with a
// soft limit to 1, and the effect fades out under OkLab L 0.05.
static float3 grade_density(float3 rgb, constant Develop_Uniforms& u) {
	if (u.density == 0.0) return rgb;
	float t = max(u.tone_t, 1e-6);
	float3 v = srgb_encode3(max(mul3(u.srgb_from_rgb, rgb / t), 0.0));
	float V = max3(v), m = min3(v);
	if (V <= 1.0e-6 || V <= m) return rgb;
	float S = (V - m) / V;
	float k = exp2(u.density * 1.5);
	float S1 = S * k;
	if (k > 1.0) S1 = S1 / (1.0 + (k - 1.0) * S);
	float3 dir = (v - m) / (V - m);
	float3 d = V * (1.0 - S1 * (1.0 - dir));
	float fade = smoothstep(0.0, 0.05, to_oklab(rgb, u).x);
	return fade > 0.0 ? mix(rgb, mul3(u.rgb_from_srgb, srgb_decode3(d)) * t, fade) : rgb;
}

// Oriented px of a canvas px (frame px when anchored): projective map, then the lens model.
static inline float2 lens_src(constant Develop_Uniforms& u, float2 cf) {
	float2 q = proj_apply(u.c2o, cf);
	if (u.flags & F_LENS_DISTORT) {
		float2 d = q - u.lens_c.xy;
		float s = length(d) * u.lens_opt.z;
		float s2 = s * s;
		q = u.lens_c.xy + d * ((1.0 + s2 * (u.lens_c.z + s2 * u.lens_c.w)) * lens_profile(s, u.lens_pd));
	}
	return q;
}

// Fringe weight of an OkLab hue (radians) in a window with a soft edge of 0.25 rad.
static inline float fringe_weight(float h, float4 w) {
	return w.z * smoothstep(w.x - 0.25, w.x, h) * (1.0 - smoothstep(w.y, w.y + 0.25, h));
}

// Optical vignette and defringe on scene light (linear Rec.2020), before tone.
static inline float3 lens_color(float3 rgb, float2 qo, constant Develop_Uniforms& u) {
	if (u.flags & F_LENS_VIGNETTE) {
		// Radius on the source (oriented px); the falloff starts at midpoint 0.2 .. 1.0 of the half diagonal.
		float r = sqrt(dot(qo - u.lens_c.xy, qo - u.lens_c.xy)) * u.lens_opt.z;
		float m0 = 0.2 + 0.8 * u.lens_opt.y;
		rgb *= exp2(u.lens_opt.x * smoothstep(m0, m0 + 0.4, r));
		// Lens profile gain (lens/model.blood): the pixel is divided by it, blended by the amount.
		float s2 = r * r;
		float gain = max(1.0 + s2 * (u.lens_vig.x + s2 * (u.lens_vig.y + s2 * u.lens_vig.z)), 0.1);
		rgb *= mix(1.0, 1.0 / gain, u.lens_vig.w);
	}
	if (u.flags & F_DEFRINGE) {
		float3 lab = to_oklab(rgb, u);
		float h = atan2(lab.z, lab.y);
		if (h < 0.0) h += 6.2831853;
		float k = saturate(max(fringe_weight(h, u.def_p), fringe_weight(h, u.def_g)));
		lab.yz *= 1.0 - k;
		rgb = max(from_oklab(lab, u), 0.0);
	}
	return rgb;
}

// Camera profile tables (camera.blood). HSV of a color and back, linear light.
static float3 rgb_to_hsv(float3 c) {
	float mx = max3(c), d = mx - min3(c);
	float h = 0.0;
	if (d > 1e-9) {
		if (mx == c.r) h = (c.g - c.b) / d + (c.g < c.b ? 6.0 : 0.0);
		else if (mx == c.g) h = (c.b - c.r) / d + 2.0;
		else h = (c.r - c.g) / d + 4.0;
		h /= 6.0;
	}
	return float3(h, mx > 1e-9 ? d / mx : 0.0, mx);
}

static float3 hsv_to_rgb(float3 c) {
	float3 p = abs(fract(float3(c.x) + float3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0;
	return c.z * mix(float3(1.0), saturate(p), c.y);
}

// Entry of a table at float offset off: hue shift (degrees), saturation scale,
// value scale, interpolated trilinearly at hsv (hue wraps; dims: hue, sat, value).
static float3 camera_entry(device const float* t, uint off, float3 dims, float3 hsv) {
	int H = int(dims.x), S = int(dims.y), V = int(dims.z);
	float hx = hsv.x * float(H);
	float fh = hx - floor(hx);
	int h0 = int(floor(hx)) % H, h1 = (h0 + 1) % H;
	float sx = saturate(hsv.y) * float(max(S - 1, 0));
	int s0 = min(int(floor(sx)), max(S - 2, 0));
	float fs = sx - float(s0);
	int s1 = min(s0 + 1, S - 1);
	float vx = saturate(hsv.z) * float(max(V - 1, 0));
	int v0 = min(int(floor(vx)), max(V - 2, 0));
	float fv = vx - float(v0);
	int v1 = min(v0 + 1, V - 1);
	float3 acc = 0.0;
	for (int k = 0; k < 8; k++) {
		bool bh = (k & 1) != 0, bs = (k & 2) != 0, bv = (k & 4) != 0;
		int hi = bh ? h1 : h0, si = bs ? s1 : s0, vi = bv ? v1 : v0;
		float w = (bh ? fh : 1.0 - fh) * (bs ? fs : 1.0 - fs) * (bv ? fv : 1.0 - fv);
		uint e = off + uint(((vi * S + si) * H + hi) * 3);
		acc += float3(t[e], t[e + 1], t[e + 2]) * w;
	}
	return acc;
}

// Camera profile: the HueSatMap, then the LookTable, at the HSV of the pixel;
// each entry scaled by the profile amount (0..2: above 1 pushes the tables).
static float3 camera_tables(float3 rgb, constant Develop_Uniforms& u, device const float* t) {
	float3 hsv = rgb_to_hsv(max(rgb, 0.0));
	if (hsv.z <= 1e-6) return rgb;
	float3 o = hsv;
	float a = u.dcp_info.x; // amount scales each entry: hue shift times a, scales to the power a
	if (u.dcp_hsm.x > 0.0) {
		float3 e = camera_entry(t, uint(u.dcp_info.y), u.dcp_hsm.xyz, o);
		o = float3(fract(o.x + a * e.x / 360.0), saturate(o.y * pow(max(e.y, 0.0), a)), o.z * pow(max(e.z, 0.0), a));
	}
	if (u.dcp_lt.x > 0.0) {
		float3 e = camera_entry(t, uint(u.dcp_info.z), u.dcp_lt.xyz, o);
		o = float3(fract(o.x + a * e.x / 360.0), saturate(o.y * pow(max(e.y, 0.0), a)), o.z * pow(max(e.z, 0.0), a));
	}
	return max(hsv_to_rgb(o), 0.0);
}

// Point Color weight of sample i at the OkLab color lab of the pixel's source
// color: hue, chroma and lightness windows (widths from the range sliders) with
// soft edges of variance.
static float point_weight(float3 lab, constant Develop_Uniforms& u, uint i) {
	float3 c = u.pc_rec[3 * i].xyz;
	float4 r = u.pc_rec[3 * i + 2];
	float e = 0.2 + 0.6 * r.w;
	float dc = length(c.yz);
	float dh = atan2(lab.z, lab.y) - atan2(c.z, c.y);
	dh -= 6.2831853 * floor((dh + 3.1415927) / 6.2831853);
	float wh_w = 0.04 + 0.7 * r.x;
	float wc_w = 0.02 + 0.25 * r.y;
	float wl_w = 0.04 + 0.5 * r.z;
	float wh = 1.0 - smoothstep(wh_w * (1.0 - e), wh_w * (1.0 + e), abs(dh));
	wh = mix(1.0, wh, smoothstep(0.0, 0.03, dc)); // grey samples have no hue window
	float wc = 1.0 - smoothstep(wc_w * (1.0 - e), wc_w * (1.0 + e), abs(length(lab.yz) - dc));
	float wl = 1.0 - smoothstep(wl_w * (1.0 - e), wl_w * (1.0 + e), abs(lab.x - c.x));
	return wh * wc * wl;
}

// Point Color: the shifts of every sample in OkLab, weighted by its range. With
// a visualized sample, the pixels outside its range turn grey.
static float3 point_colors(float3 rgb, float3 src, constant Develop_Uniforms& u) {
	float3 lab_src = to_oklab(src, u);
	uint n = uint(u.point_info.x + 0.5);
	uint vis = uint(u.point_info.y + 0.5);
	if (vis > 0u && vis <= n) {
		float w = point_weight(lab_src, u, vis - 1u);
		return mix(float3(dot(rgb, LUMA_2020)), rgb, w);
	}
	float3 lab = to_oklab(rgb, u);
	for (uint i = 0; i < n; i++) {
		float w = point_weight(lab_src, u, i);
		if (w <= 0.0) continue;
		float4 sh = u.pc_rec[3 * i + 1];
		float h = atan2(lab.z, lab.y) + w * sh.x * 0.5235988; // +-30 degrees at +-100
		float C = length(lab.yz) * max(1.0 + w * sh.y, 0.0);
		lab.x += w * sh.z * 0.2;
		lab.yz = C * float2(cos(h), sin(h));
	}
	return max(from_oklab(lab, u), 0.0);
}

// Vignette radius of a crop-space point: roundness below 0 squares the shape
// (superellipse, exponent 2 .. 6), above 0 blends toward a circle in image px.
static float vig_radius(float2 q, constant Develop_Uniforms& u) {
	float r = u.look_misc.y;
	if (r > 0.0) return mix(length(q), length(q * u.vig_aspect.xy), r);
	if (r < 0.0) {
		float n = 2.0 - 4.0 * r;
		return pow(pow(abs(q.x), n) + pow(abs(q.y), n), 1.0 / n);
	}
	return length(q);
}

// Local curve of mask group g (develop/mask.blood MASK_CURVE_BASE): 256 samples, 4 per float4.
constant uint MASK_CURVE_BASE = 16u * 6u * 11u;
static float mask_curve(device const float4* mrec, uint g, float v) {
	float x = saturate(v) * 255.0;
	uint i = min(uint(x), 254u);
	uint b = MASK_CURVE_BASE + g * 64u;
	float a = mrec[b + (i >> 2)][i & 3u], c = mrec[b + ((i + 1u) >> 2)][(i + 1u) & 3u];
	return mix(a, c, x - float(i)) + max(v - 1.0, 0.0);
}

static float curve_lookup(device const float4* lut, float v, uint ch) {
	float x = saturate(v) * 4095.0;
	uint i = min(uint(x), 4094u);
	float f = x - float(i);
	float r = mix(lut[i][ch], lut[i + 1][ch], f);
	return r + max(v - 1.0, 0.0);
}

// Color curve k (HueHue, HueSat, HueLum, LumSat, SatSat), 256 entries after the tone tables.
static float color_curve(device const float4* lut, uint k, float v) {
	float x = saturate(v) * 255.0;
	uint i = min(uint(x), 254u);
	uint b = 4096u + k * 64u;
	float a = lut[b + (i >> 2)][i & 3u];
	float c = lut[b + ((i + 1u) >> 2)][(i + 1u) & 3u];
	return mix(a, c, x - float(i));
}

// Creative LUT (develop/cube.blood): packed RGB f32, the 1D table first, then the 3D table.

// Linear to code value. Display curves continue oddly below 0 (the part
// outside the domain goes to the residual in cube_apply).
static inline float cube_oetf(float x, uint c) {
	float a = abs(x);
	switch (c) {
	case 0: return copysign(a <= 0.0031308 ? a * 12.92 : 1.055 * pow(a, 1.0 / 2.4) - 0.055, x);
	case 1: return copysign(pow(a, 1.0 / 2.4), x);
	case 2: return x > 0.010591 ? 0.247190 * log10(5.555556 * x + 0.052272) + 0.385537 : 5.367655 * x + 0.092809;
	case 3: return x >= 0.01125 ? (420.0 + log10((x + 0.01) / 0.19) * 261.5) / 1023.0 : (x * (171.2102946929 - 95.0) / 0.01125 + 95.0) / 1023.0;
	case 4: return x >= 0.01 ? 0.241514 * log10(x + 0.00873) + 0.598206 : 5.6 * x + 0.125;
	case 5: {
		float k = x / 0.9; // Canon Log 3 takes reflectance / 0.9
		if (k < -0.014) return -0.36726845 * log10(1.0 - k * 14.98325) + 0.12783901;
		if (k <= 0.014) return 1.9754798 * k + 0.12512219;
		return 0.36726845 * log10(k * 14.98325 + 1.0) + 0.12240537;
	}
	case 6: return x >= 0.00089 ? 0.344676 * log10(0.555556 * x + 0.009468) + 0.790453 : 8.735631 * x + 0.092864;
	default: return x < 0.018 ? 4.5 * x : 1.099 * pow(x, 0.45) - 0.099;
	}
}

// Code value to linear, display curves only (0 sRGB, 1 gamma 2.4).
static inline float cube_eotf(float x, uint c) {
	float a = abs(x);
	if (c == 0u) return copysign(a <= 0.04045 ? a / 12.92 : pow((a + 0.055) / 1.055, 2.4), x);
	return copysign(pow(a, 2.4), x);
}

// The tables at code value x (clamped to the first domain): linear 1D, tetrahedral 3D.
static float3 cube_table(float3 x, constant Develop_Uniforms& u, device const packed_float3* t) {
	uint n1 = uint(u.cube_d1.w), n3 = uint(u.cube_d3.w);
	float3 v = x;
	if (n1 > 0u) {
		float3 p = clamp((v - u.cube_d1.xyz) * u.cube_k1.xyz, 0.0, float(n1 - 1u));
		uint3 i = min(uint3(p), uint3(n1 - 2u));
		float3 f = p - float3(i);
		v = float3(mix(t[i.x].x, t[i.x + 1u].x, f.x), mix(t[i.y].y, t[i.y + 1u].y, f.y), mix(t[i.z].z, t[i.z + 1u].z, f.z));
	}
	if (n3 == 0u) return v;
	float3 p = clamp((v - u.cube_d3.xyz) * u.cube_k3.xyz, 0.0, float(n3 - 1u));
	uint3 i = min(uint3(p), uint3(n3 - 2u));
	float3 f = p - float3(i);
	uint dy = n3, dz = n3 * n3;
	uint b = n1 + i.z * dz + i.y * dy + i.x;
	float3 c000 = float3(t[b]), c111 = float3(t[b + 1u + dy + dz]);
	// One tetrahedron of the six around the main diagonal: 4 reads, exact float weights,
	// the same math in every region (F_ANCHORED) and on both systems.
	if (f.x >= f.y) {
		if (f.y >= f.z) return (1.0 - f.x) * c000 + (f.x - f.y) * float3(t[b + 1u]) + (f.y - f.z) * float3(t[b + 1u + dy]) + f.z * c111;
		if (f.x >= f.z) return (1.0 - f.x) * c000 + (f.x - f.z) * float3(t[b + 1u]) + (f.z - f.y) * float3(t[b + 1u + dz]) + f.y * c111;
		return (1.0 - f.z) * c000 + (f.z - f.x) * float3(t[b + dz]) + (f.x - f.y) * float3(t[b + 1u + dz]) + f.y * c111;
	}
	if (f.x >= f.z) return (1.0 - f.y) * c000 + (f.y - f.x) * float3(t[b + dy]) + (f.x - f.z) * float3(t[b + 1u + dy]) + f.z * c111;
	if (f.y >= f.z) return (1.0 - f.y) * c000 + (f.y - f.z) * float3(t[b + dy]) + (f.z - f.x) * float3(t[b + dy + dz]) + f.x * c111;
	return (1.0 - f.z) * c000 + (f.z - f.y) * float3(t[b + dz]) + (f.y - f.x) * float3(t[b + dy + dz]) + f.x * c111;
}

// Linear Rec.2020 through the LUT. 1.0 = SDR white, as for the tone curves (no tone_t).
// Amount mixes in code values: half the amount is half the look, no gray fade.
static float3 cube_apply(float3 rgb, constant Develop_Uniforms& u, device const packed_float3* t) {
	uint cc = uint(u.cube_hi.w), ci = cc & 15u, co = cc >> 4u;
	float a = u.cube_lo.w;
	float3 l = mul3(u.cube_in, rgb);
	float3 e = float3(cube_oetf(l.x, ci), cube_oetf(l.y, ci), cube_oetf(l.z, ci));
	float3 x = clamp(e, u.cube_lo.xyz, u.cube_hi.xyz);
	float3 o = cube_table(x, u, t);
	if (a < 1.0) o = mix(x, o, a);
	// Display input: a table that moves this color by under 1/10 of a 16 bit code leaves it
	// bit for bit, so float rounding cannot carry it over a half float step of the canvas.
	// Outside the domain this needs a residual of I (cube_res[0].w).
	if (ci <= 1u && all(abs(o - x) < 1.5e-6) && (all(x == e) || u.cube_res[0].w > 0.5)) return rgb;
	float3 q = float3(cube_eotf(o.x, co), cube_eotf(o.y, co), cube_eotf(o.z, co));
	if (ci <= 1u && any(x != e)) {
		// The part outside the domain, in linear light. An identity LUT adds it back whole.
		float3 r = l - float3(cube_eotf(x.x, ci), cube_eotf(x.y, ci), cube_eotf(x.z, ci));
		q += mix(r, mul3(u.cube_res, r), a);
	}
	return max(mul3(u.cube_out, q), 0.0);
}

// Scene stage: Basic tone sliders as scene gains, the math of develop_scene.
static float3 cube_scene_gains(float3 rgb, constant Develop_Uniforms& u) {
	float y = dot(rgb, LUMA_2020);
	float gamma = u.cube_scene.x, blacks = u.cube_scene.y, whites = u.cube_scene.z;
	if (y <= 1e-9 || (gamma == 1.0 && blacks == 0.0 && whites == 0.0)) return rgb;
	float ly = log2(y / 0.18);
	float g = (gamma - 1.0) * (ly - u.pivot_stops) + whites * smoothstep(0.5, 2.5, ly) + blacks * (1.0 - smoothstep(-6.0, -2.0, ly));
	return rgb * exp2(g);
}

static inline float band_value(constant float4* arr, uint i) { return arr[i >> 2][i & 3]; }

static uint hash_u(uint x) {
	x ^= x >> 16; x *= 0x7feb352du;
	x ^= x >> 15; x *= 0x846ca68bu;
	x ^= x >> 16;
	return x;
}

static float2 grad2(int2 p) {
	uint h = hash_u(uint(p.x) * 1597334677u ^ hash_u(uint(p.y) * 3812015801u));
	float a = float(h) * (6.2831853 / 4294967296.0);
	return float2(cos(a), sin(a));
}

static float gradient_noise(float2 x) {
	float2 i = floor(x);
	float2 f = x - i;
	float2 w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
	int2 ii = int2(i);
	float a = dot(grad2(ii), f);
	float b = dot(grad2(ii + int2(1, 0)), f - float2(1, 0));
	float c = dot(grad2(ii + int2(0, 1)), f - float2(0, 1));
	float d = dot(grad2(ii + int2(1, 1)), f - float2(1, 1));
	return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

// Local adjustments (develop/mask.blood): the 18 values of the mask groups at
// content px q, each group weighted by its mask. Value i is v[i / 4][i % 4]
// (LOCAL_* order: 0 temperature, 1 tint, 2 exposure, 3 contrast, 4 highlights,
// 5 shadows, 6 whites, 7 blacks, 8 texture, 9 clarity, 10 dehaze, 11 hue,
// 12 saturation, 13 sharpness, 14 noise, 15 color hue, 16 color amount, 17 grain).
struct Local_Vals {
	float4 v[5];
};

static inline float lv(Local_Vals l, uint i) { return l.v[i >> 2][i & 3]; }

// Weight of the components of group g at content px q (combined by op).
// sc: scene colour of the pixel (linear Rec.2020, before the edits) for the range kinds.
static float mask_group_weight(float2 q, float3 sc, uint g, constant Develop_Uniforms& u, device const float4* mrec, texture2d<float, access::sample> brush, sampler smp, uint only) {
	uint n = uint(u.mask_head[g].x);
	float m = 0.0;
	bool first = true; // the first component seen starts m (with only, that is not k == 0)
	for (uint k = 0; k < n; k++) {
		if (only != 0u && k + 1u != only) continue; // masking tool: one component (overlay)
		uint i = (g * 6 + k) * 11;
		float4 geom = mrec[i], shape = mrec[i + 1];
		uint code = uint(shape.x + 0.5);
		uint kind = code & 7u, op = (code >> 3) & 3u;
		float c;
		if (kind == 0u) {
			float2 d = geom.zw - geom.xy;
			c = 1.0 - smoothstep(0.0, 1.0, saturate(dot(q - geom.xy, d) / max(dot(d, d), 1e-6)));
		} else if (kind == 1u) {
			float2 e = geom.zw;
			float ee = max(dot(e, e), 1e-6);
			float2 d = q - geom.xy;
			float a = dot(d, e) / ee;
			float b = dot(d, float2(-e.y, e.x)) / (ee * max(shape.z, 1e-4));
			float r = sqrt(a * a + b * b);
			c = shape.y <= 0.001 ? (r < 1.0 ? 1.0 : 0.0) : 1.0 - smoothstep(1.0 - shape.y, 1.0, r);
		} else if (kind == 2u) {
			// Display luma (sRGB encoded) between lo and hi, soft edges of feather.
			float4 r = mrec[i + 2];
			float v = srgb_encode(saturate(dot(sc, LUMA_2020)));
			float w = max(r.z * 0.5, 1e-3);
			c = smoothstep(r.x - w, r.x + w, v) * (1.0 - smoothstep(r.y - w, r.y + w, v));
		} else if (kind == 3u) {
			// Closest color sample in Oklab; the tolerance is the distance of zero weight.
			float4 r = mrec[i + 2];
			float3 lab = to_oklab(sc, u);
			float dmin = 1e3;
			for (uint j = 0; j < uint(r.y + 0.5); j++) dmin = min(dmin, length(lab - mrec[i + 6 + j].xyz));
			c = 1.0 - smoothstep(0.0, max(r.x * 0.3, 1e-3), dmin);
		} else {
			// Brush: the atlas value at the uv of this content px (develop/brush.blood).
			float4 r0 = mrec[i + 3], r1 = mrec[i + 4], rect = mrec[i + 5];
			float2 uv = float2(dot(r0.xy, q) + r0.z, dot(r1.xy, q) + r1.z);
			float2 n = (uv - rect.xy) / rect.zw;
			c = 0.0;
			if (all(n >= 0.0) && all(n <= 1.0)) {
				float2 texel = float2(r0.w, r1.w);
				c = brush.sample(smp, clamp(uv, rect.xy + 0.5 * texel, rect.xy + rect.zw - 0.5 * texel), level(0)).r;
			}
		}
		c *= shape.w;
		if (code >= 32u) c = 1.0 - c;
		if (first) {
			m = c;
			first = false;
		} else if (op == 0u) m = m + c - m * c;
		else if (op == 1u) m *= 1.0 - c;
		else m *= c;
	}
	return m;
}

// Key of a node pass: the key chain of mask group unions (outer to inner), each entry own = 1 -
// product(1 - weight * amount) over its groups, then own * (invert ? 1 - child : child).
static float node_key(float2 qo, half4 s, constant Develop_Uniforms& u, device const float4* mrec, texture2d<float, access::sample> brush, sampler smp) {
	uint n = min(u.node_keys, 12u);
	if (n == 0u) return 1.0;
	float own[12];
	for (uint e = 0; e < n; e++) {
		uint bits = u.node_key_mask[e];
		float prod = 1.0;
		bool any = false;
		for (uint g = 0; g < 16; g++) {
			if (((bits >> g) & 1u) == 0u || u.mask_head[g].x < 0.5) continue;
			float w = mask_group_weight(qo, max(float3(s.rgb), 0.0), g, u, mrec, brush, smp, 0u) * u.mask_head[g].y;
			prod *= 1.0 - w;
			any = true;
		}
		own[e] = any ? 1.0 - prod : 1.0;
	}
	float k = own[n - 1u];
	for (int e = int(n) - 2; e >= 0; e--) {
		float c = u.node_key_inv[e] != 0u ? 1.0 - k : k;
		k = own[e] * c;
	}
	return k;
}

// Local sharpness and noise at canvas px cp, on the scene colour sc (the detail
// output). Noise mixes toward the full-strength reduction; sharpness raises the
// ratio of lsharp to the detail output to the local amount (sharpen is a
// multiplier exp2(d) per pixel, so the ratio is exp2(d) and the power scales d).
static float3 local_detail(float3 sc, uint2 cp, Local_Vals L, constant Develop_Uniforms& u, texture2d<half, access::read> lsharp, texture2d<half, access::read> nrf) {
	float es = (u.flags & F_LOCAL_SHARP) ? clamp(lv(L, 13), -100.0, 100.0) * 0.01 : 0.0;
	float en = (u.flags & F_LOCAL_NOISE) ? saturate(lv(L, 14) * 0.01) : 0.0;
	if (es == 0.0 && en == 0.0) return sc;
	float3 o = sc;
	if (en > 0.0) o = mix(sc, max(float3(nrf.read(cp).rgb), 0.0), en);
	if (es != 0.0) {
		float k = (float(lsharp.read(cp).g) + 1e-6) / (sc.g + 1e-6);
		o *= pow(max(k, 1e-4), es);
	}
	return o;
}

static Local_Vals local_values(float2 q, float3 sc, constant Develop_Uniforms& u, device const float4* mrec, texture2d<float, access::sample> brush, sampler smp) {
	Local_Vals out;
	for (uint j = 0; j < 5; j++) out.v[j] = 0.0;
	if (!(u.flags & F_MASKS)) return out;
	for (uint g = 0; g < 16; g++) {
		if (u.mask_head[g].x < 0.5) continue;
		float m = mask_group_weight(q, sc, g, u, mrec, brush, smp, 0u) * u.mask_head[g].y; // y: group amount 0..1
		for (uint j = 0; j < 5; j++) out.v[j] += m * u.mask_adj[g * 5 + j];
	}
	return out;
}

// Local hue, saturation and color tint in OkLab, after the tone map.
static float3 local_color(float3 rgb, Local_Vals L, constant Develop_Uniforms& u) {
	float hl = lv(L, 11), sl = lv(L, 12), ca = lv(L, 16);
	if (hl == 0.0 && sl == 0.0 && ca == 0.0) return rgb;
	float3 lab = to_oklab(rgb, u);
	float C = length(lab.yz);
	float h = atan2(lab.z, lab.y) + hl * 0.01 * 0.5235988; // +-30 degrees at +-100
	C *= max(1.0 + sl * 0.01, 0.0);
	lab.yz = C * float2(cos(h), sin(h));
	if (ca > 0.0) {
		float target = lv(L, 15) * 0.0174533;
		float2 dir = max(C, 0.06) * float2(cos(target), sin(target));
		lab.yz = mix(lab.yz, dir, ca * 0.005);
	}
	return max(from_oklab(lab, u), 0.0);
}

// Scene-referred edits: white balance, exposure, dehaze and local tone.
// c: canvas px (texture base); qo: content px (masks); A: anchored region, texture in texel units.
template <bool A>
static float3 scene_edits(float3 rgb0, float2 c, float2 qo, float2 puv, float i0, Local_Vals L,
                          texture2d<float, access::sample> ab_local,
                          texture2d<float, access::sample> ab_clarity,
                          texture2d<float, access::sample> ab_dehaze,
                          texture2d<float, access::sample> ab_texture,
                          sampler smp, constant Develop_Uniforms& u, device const float4* air) {
	float3 rgb = mul3(u.wb, rgb0);
	if (u.flags & F_MASKS) {
		// Local exposure, white balance (channel gains, approximate) and contrast.
		float tt = lv(L, 0) * 0.004, tn = lv(L, 1) * 0.0025;
		rgb *= exp2(lv(L, 2)) * float3(exp2(tt + 0.5 * tn), exp2(-tn), exp2(-tt + 0.5 * tn));
		float y0 = dot(rgb, LUMA_2020);
		if (y0 > 1e-9 && lv(L, 3) != 0.0) rgb *= exp2(lv(L, 3) * 0.003 * log2(y0 / 0.18));
	}
	// Node pass: luminance of the node's input after WB and exposure, for the tone positions.
	const bool node_pass = (u.flags & F_NODE) != 0u;
	float y_in = dot(rgb, LUMA_2020);

	if (u.flags & F_DEHAZE) {
		float2 ab = sample_bspline(ab_dehaze, smp, puv).xy;
		float dark = saturate(ab.x * i0 + ab.y);
		float3 a = mul3(u.wb, air[0].rgb);
		if (node_pass) {
			// Node pass: the scene airlight scaled into the node input's tone (ratio of the node input
			// to the photo scene after gain; 1 on a JPEG source).
			a *= exp2(clamp(log2(y_in + LOG_EPS) - i0 - u.log_gain, -4.0, 4.0));
		}
		float dh = u.dehaze + lv(L, 10) * 0.01;
		if (dh > 0.0) {
			float t = max(1.0 - 0.9 * dh * dark, 0.2);
			float3 j = (rgb - a) / t + a;
			// Keep the overall brightness in check, dehaze adds contrast not darkness.
			float yj = dot(max(j, 0.0), LUMA_2020), yi = dot(rgb, LUMA_2020);
			float keep = 0.35 * dh;
			j *= exp2(keep * (log2(yi + LOG_EPS) - log2(yj + LOG_EPS)));
			rgb = max(j, 0.0);
		} else {
			float k = -dh * 0.75 * (1.0 - 0.5 * dark);
			rgb = mix(rgb, a, k);
		}
	}

	// Local tone in log2 luminance.
	if (u.flags & (F_TEXTURE | F_CLARITY | F_TONE_LOC)) {
		float y = dot(rgb, LUMA_2020);
		float di = 0.0;
		if (u.flags & F_TEXTURE) {
			float2 ab = A ? sample_bspline_px(ab_texture, c * u.tex_uv.xy).xy : sample_bspline(ab_texture, smp, c * u.tex_uv.xy).xy;
			float band = i0 - (ab.x * i0 + ab.y);
			float w = smoothstep(-11.0, -7.0, i0); // spare the noise floor
			di += (u.texture + lv(L, 8) * 0.009) * band * w;
		}
		if (u.flags & F_CLARITY) {
			float2 ab = sample_bspline(ab_clarity, smp, puv).xy;
			float base = ab.x * i0 + ab.y;
			// Node pass: the photo's local base scaled to the node input (y_in / canvas luminance),
			// which is base + log_gain for a Source pass and the display input scale for a JPEG.
			float pos = node_pass ? base + log2(y_in + LOG_EPS) - i0 : base + u.log_gain;
			float v = tone_position(exp2(pos), u);
			float w = smoothstep(0.0, 0.3, v) * (1.0 - smoothstep(0.7, 1.0, v));
			di += (u.clarity + lv(L, 9) * 0.0065) * (i0 - base) * w;
		}
		if (u.flags & F_TONE_LOC) {
			float2 ab = sample_bspline(ab_local, smp, puv).xy;
			float base = ab.x * i0 + ab.y;
			// Node pass: tone position from the node input luminance, not base + log_gain of the scene.
			float pos = node_pass ? base + log2(y_in + LOG_EPS) - i0 : base + u.log_gain;
			float b = mix(pos, log2(y + LOG_EPS), 0.3);
			float v = tone_position(exp2(b), u);
			float ws = 1.0 - smoothstep(0.05, 0.7, v);
			ws *= smoothstep(0.0, 0.06, v) * 0.6 + 0.4;
			// Peaks in the upper tones, eases off toward pure white.
			float dv = (v - 0.8) / 0.22;
			float wh = v < 0.8 ? exp(-dv * dv) : 1.0 - 0.55 * saturate(dv * dv * 1.21);
			float lh = lv(L, 4);
			float hl = u.highlights + (lh > 0.0 ? lh * 0.0045 : lh * 0.007);
			di += (u.shadows + lv(L, 5) * 0.014) * ws + hl * wh;
		}
		rgb *= exp2(di);
	}
	if ((u.flags & F_MASKS) && (lv(L, 6) != 0.0 || lv(L, 7) != 0.0)) {
		// Local whites and blacks: scene gains around the frame's own tones.
		float yw = dot(rgb, LUMA_2020);
		if (yw > 1e-9) {
			float ly = log2(yw / 0.18);
			rgb *= exp2(lv(L, 6) * 0.008 * smoothstep(0.5, 2.5, ly) + lv(L, 7) * 0.008 * (1.0 - smoothstep(-6.0, -2.0, ly)));
		}
	}
	return rgb;
}

// Printer's dodge / burn amount (stops) at t stops past the knee: strength x
// the depth, soft start over half a stop, soft cap at mx.
static float mask_part(float t, float strength, float mx) {
	float r = t <= 0.0 ? 0.0 : (t < 0.5 ? t * t : t - 0.25);
	float v = strength * r / mx;
	return mx * v / sqrt(sqrt(1.0 + v * v * v * v));
}

// Film mode: the scene part of the pipeline for every canvas pixel, with the
// basic tone sliders as scene-referred luminance gains (the film is the tone map).
template <bool A>
static void develop_scene_t(texture2d<half, access::read> src, texture2d<float, access::sample> ab_local, texture2d<float, access::sample> ab_clarity, texture2d<float, access::sample> ab_dehaze, texture2d<float, access::sample> ab_texture, texture2d<half, access::write> dst, texture2d<float, access::sample> local_mean, sampler smp, constant Develop_Uniforms& u, device const float4* air, device const float4* mrec, texture2d<float, access::sample> brush, uint2 gid) {
	if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
	half4 s = src.read(gid);
	float3 rgb0 = max(float3(s.rgb), 0.0);
	float2 c = float2(gid) + 0.5;
	// Anchored: frame px (the maps are in frame px).
	float2 qo = lens_src(u, A ? float2(int2(gid) + u.anchor) + 0.5 : c);
	float2 puv = affine(u.c2p, qo);
	rgb0 = lens_color(rgb0, qo, u);
	float i0 = log2(dot(rgb0, LUMA_2020) + LOG_EPS);
	if (u.flags & F_EXPAND) {
		// A JPEG / HEIC has been tone mapped: its top half holds about two stops
		// of scene highlights, its toe is already steep and its colours are
		// boosted. Undo part of each (white -> 1 + expand.x, log slope
		// 1 - expand.y below mid gray, chroma x expand.z) so the film's own toe,
		// shoulder and colour act instead of stacking on the camera's.
		float y0 = dot(rgb0, LUMA_2020);
		if (y0 > 1e-6) {
			float t = saturate((y0 - 0.5) / 0.5);
			float g = 1.0 + u.expand.x * t * t * t;
			float ly = log2(y0 / 0.18);
			if (ly < 0.0) g *= exp2(-u.expand.y * ly);
			rgb0 = max(mix(float3(y0), rgb0, u.expand.z), 0.0) * g;
		}
	}
	float3 rgb = max(scene_edits<A>(rgb0, c, qo, puv, i0, local_values(qo, max(float3(s.rgb), 0.0), u, mrec, brush, smp), ab_local, ab_clarity, ab_dehaze, ab_texture, smp, u, air), 0.0);
	if (u.dodge.x > 0.0 || u.burn.x > 0.0) {
		// Printer's dodge and burn (develop/film.blood film_dodge): areas whose
		// local base lies more than the knee under the frame median get light
		// held back on the print (a lift of the scene exposure by strength x
		// the depth past the knee, soft start over half a stop, soft cap),
		// areas more than the burn knee over it get more light. The base is
		// the local tone's edge-aware model at the local mean log luminance
		// (8 x 8 proxy blocks), not at the pixel: the mask is smooth, so the
		// texture inside a dodged area keeps the print's full contrast. Small
		// details keep their tone. The base stays within the edge margins of
		// the pixel's own base: a bright pixel next to a dark area (the sky
		// over the trees) keeps a bright base, a dark one next to a bright
		// area keeps a dark base, so the mask does not bleed over an edge.
		float2 ab = sample_bspline(ab_local, smp, puv).xy;
		float im = local_mean.sample(smp, puv, level(0)).x;
		float own = ab.x * i0;
		float b0 = clamp(ab.x * im, own - u.dodge.w, own + u.burn.w) + ab.y - log2(0.18);
		if ((u.flags & F_EXPAND) && b0 < 0.0) b0 *= 1.0 - u.expand.y; // the toe reopened above, as the scene points
		float x = b0 + u.log_gain - u.scene_pts.y;
		float m = 0.0;
		if (u.dodge.x > 0.0) {
			float t = -u.dodge.y - x;
			float md = mask_part(t, u.dodge.x, u.dodge.z);
			if (u.print_mask.x > 0.0) {
				// The lab's dodge keeps a dodged area's own contrast near the
				// scene's: a pixel's deviation from the local base gets a part
				// of the mask's slope there (darker detail a little more lift,
				// brighter detail a little less), so the area does not print at
				// the full paper gamma on top of its lift.
				float xp = i0 - log2(0.18);
				if ((u.flags & F_EXPAND) && xp < 0.0) xp *= 1.0 - u.expand.y;
				xp += u.log_gain - u.scene_pts.y;
				float sl = (mask_part(t + 0.05, u.dodge.x, u.dodge.z) - mask_part(t - 0.05, u.dodge.x, u.dodge.z)) * 10.0;
				float lim = u.print_mask.y;
				float dev = lim * precise::tanh((xp - x) / lim);
				md = max(md - u.print_mask.x * sl * dev, 0.0);
			}
			m += md;
		}
		if (u.burn.x > 0.0) m -= mask_part(x - u.burn.y, u.burn.x, u.burn.z);
		rgb *= exp2(m);
	}
	float y = dot(rgb, LUMA_2020);
	if (y > 1e-9 && (u.contrast_gamma != 1.0 || u.blacks != 0.0 || u.scene_whites != 0.0)) {
		float ly = log2(y / 0.18);
		float g = (u.contrast_gamma - 1.0) * (ly - u.pivot_stops);
		if (u.scene_pts.w > 0.0) {
			// Relative to the frame: Whites from above the median up to the 99 %
			// point, Blacks from the 1 % point up toward the median.
			float lo = u.scene_pts.x, md = u.scene_pts.y, hi = u.scene_pts.z;
			hi = max(hi, md + 0.5);
			lo = min(lo, md - 0.5);
			g += u.scene_whites * smoothstep(mix(md, hi, 0.4), hi, ly);
			g += u.blacks * (1.0 - smoothstep(lo, mix(lo, md, 0.6), ly));
		} else {
			g += u.scene_whites * smoothstep(0.5, 2.5, ly);
			g += u.blacks * (1.0 - smoothstep(-6.0, -2.0, ly));
		}
		rgb *= exp2(g);
	}
	dst.write(half4(half3(rgb), s.a), gid);
}

kernel void develop_scene(texture2d<half, access::read> src [[texture(0)]],
                          texture2d<float, access::sample> ab_local [[texture(1)]],
                          texture2d<float, access::sample> ab_clarity [[texture(2)]],
                          texture2d<float, access::sample> ab_dehaze [[texture(3)]],
                          texture2d<float, access::sample> ab_texture [[texture(4)]],
                          texture2d<half, access::write> dst [[texture(5)]],
                          texture2d<float, access::sample> local_mean [[texture(6)]],
                          sampler smp [[sampler(0)]],
                          constant Develop_Uniforms& u [[buffer(0)]],
                          device const float4* air [[buffer(1)]],
                          device const float4* mrec [[buffer(3)]],
                          texture2d<float, access::sample> brush [[texture(7)]],
                          uint2 gid [[thread_position_in_grid]]) {
	develop_scene_t<false>(src, ab_local, ab_clarity, ab_dehaze, ab_texture, dst, local_mean, smp, u, air, mrec, brush, gid);
}

// Anchored region (zoomed view): see canvas_affine.
kernel void develop_scene_anchored(texture2d<half, access::read> src [[texture(0)]],
                                   texture2d<float, access::sample> ab_local [[texture(1)]],
                                   texture2d<float, access::sample> ab_clarity [[texture(2)]],
                                   texture2d<float, access::sample> ab_dehaze [[texture(3)]],
                                   texture2d<float, access::sample> ab_texture [[texture(4)]],
                                   texture2d<half, access::write> dst [[texture(5)]],
                                   texture2d<float, access::sample> local_mean [[texture(6)]],
                                   sampler smp [[sampler(0)]],
                                   constant Develop_Uniforms& u [[buffer(0)]],
                                   device const float4* air [[buffer(1)]],
                                   device const float4* mrec [[buffer(3)]],
                                   texture2d<float, access::sample> brush [[texture(7)]],
                                   uint2 gid [[thread_position_in_grid]]) {
	develop_scene_t<true>(src, ab_local, ab_clarity, ab_dehaze, ab_texture, dst, local_mean, smp, u, air, mrec, brush, gid);
}

// Soft proof (proof.blood): trilinear lookup of the output table at the
// sqrt-encoded display value. w = 1 marks the gamut warning (flat magenta).
static float3 proof_colors(float3 o, device const float4* proof) {
	const int N = 33;
	float3 x = sqrt(saturate(o)) * float(N - 1);
	int3 i0 = min(int3(floor(x)), int3(N - 2));
	float3 f = x - float3(i0);
	float4 acc = 0.0;
	for (int k = 0; k < 8; k++) {
		int3 d = int3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
		float3 wt = mix(1.0 - f, f, float3(d));
		int3 q = i0 + d;
		acc += proof[(q.z * N + q.y) * N + q.x] * (wt.x * wt.y * wt.z);
	}
	if (acc.w > 0.5) return float3(1.0, 0.0, 1.0);
	return max(acc.rgb, 0.0);
}

template <bool A>
static void develop_t(texture2d<half, access::read> src, texture2d<float, access::sample> ab_local, texture2d<float, access::sample> ab_clarity, texture2d<float, access::sample> ab_dehaze, texture2d<float, access::sample> ab_texture, texture2d<half, access::write> dst, texture2d<half, access::read> film, texture2d<half, access::read> film_node, sampler smp, constant Develop_Uniforms& u, device const float4* air, device const float4* lut, device const float4* mrec, texture2d<float, access::sample> brush, texture2d<half, access::read> lsharp, texture2d<half, access::read> nrf, device const float4* proof, device const float* dcp, device const packed_float3* cube, texture2d<float, access::sample> depth, uint2 tid) {
	// Anchored: a window of dst (the zoomed view's cache).
	uint2 gid = A ? tid + uint2(u.dst_offset) : tid;
	bool node_mid = (u.flags & F_NODE) != 0u && u.node_last == 0u;
	int2 cp;
	if (node_mid) {
		// Intermediate image between nodes: one texel per canvas px (no output window).
		if (tid.x >= dst.get_width() || tid.y >= dst.get_height()) return;
		cp = int2(tid);
	} else {
		if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
		int2 f = int2(gid) - u.image_origin;
		if (any(f < 0) || any(f >= u.image_size)) {
			dst.write(half4(0.0h), gid);
			return;
		}
		cp = f - u.canvas_origin;
	}
	half4 s = src.read(uint2(cp));
	float2 c = float2(cp) + 0.5;
	if (u.flags & F_SPOT_VIEW) {
		// High-pass of the canvas (luma): flat areas mid grey, dust and edges dark or light.
		int2 hi = int2(src.get_width(), src.get_height()) - 1;
		float yn = dot(float3(src.read(uint2(clamp(cp + int2(1, 0), int2(0), hi))).rgb), LUMA_2020)
		         + dot(float3(src.read(uint2(clamp(cp + int2(-1, 0), int2(0), hi))).rgb), LUMA_2020)
		         + dot(float3(src.read(uint2(clamp(cp + int2(0, 1), int2(0), hi))).rgb), LUMA_2020)
		         + dot(float3(src.read(uint2(clamp(cp + int2(0, -1), int2(0), hi))).rgb), LUMA_2020);
		float hp = 4.0 * dot(float3(s.rgb), LUMA_2020) - yn;
		dst.write(half4(half3(float3(saturate(0.5 + hp * 8.0))), 1.0h), gid);
		return;
	}
	// Anchored: frame px for the maps, canvas px for the texture base.
	float2 cf = A ? float2(cp + u.anchor) + 0.5 : c;
	float2 qo = lens_src(u, cf);
	if (u.lens_blur.w >= 4.0) {
		// Visualize: the depth map (lens_blur.w >= 4).
		float d = depth.sample(smp, affine(u.lens_depth_q, qo)).r;
		dst.write(half4(half3(d), 1.0h), gid);
		return;
	}
	Local_Vals L = local_values(qo, max(float3(s.rgb), 0.0), u, mrec, brush, smp);
	const bool node_pass = (u.flags & F_NODE) != 0u;
	float3 node_in = node_pass && u.node_src != 0u ? max(float3(film.read(uint2(cp)).rgb), 0.0) : float3(0.0);
	float3 rgb;

	if (u.flags & F_FILM) {
		// Display-referred film result, 1 = paper white.
		half4 fp = node_pass ? film_node.read(uint2(cp)) : film.read(uint2(cp));
		rgb = float3(fp.rgb);
	} else {
		float3 rgb0;
		float i0;
		float2 puv = affine(u.c2p, qo);
		if (node_pass && u.node_src != 0u) {
			// Node reading a node: the input image is the source, the analysis tables stay the photo's.
			rgb0 = lens_color(local_detail(node_in, uint2(cp), L, u, lsharp, nrf), qo, u);
			i0 = log2(dot(max(float3(s.rgb), 0.0), LUMA_2020) + LOG_EPS);
		} else {
			rgb0 = lens_color(local_detail(max(float3(s.rgb), 0.0), uint2(cp), L, u, lsharp, nrf), qo, u);
			i0 = node_pass ? log2(dot(max(float3(s.rgb), 0.0), LUMA_2020) + LOG_EPS) : log2(dot(rgb0, LUMA_2020) + LOG_EPS);
		}
		rgb = scene_edits<A>(rgb0, c, qo, puv, i0, L, ab_local, ab_clarity, ab_dehaze, ab_texture, smp, u, air);

		// A camera LUT reads the scene and is the tone map, as a film stock is.
		float3 cam = 0.0;
		if (u.flags & F_CUBE_SCENE) {
			rgb = cube_scene_gains(rgb, u);
			cam = cube_apply(rgb, u, cube);
		}

		// Base tone, applied hue-preserving to max and min channels (Adobe style).
		float mx = max3(rgb), mn = max(min3(rgb), 0.0);
		float fmx = tone(mx, u), fmn = tone(mn, u);
		rgb = mx > mn ? fmn + (max(rgb, 0.0) - mn) * ((fmx - fmn) / (mx - mn)) : float3(fmx);

		if (u.flags & F_CUBE_SCENE) {
			float a = u.cube_scene.w;
			rgb = a >= 1.0 ? cam : srgb_decode3(mix(srgb_encode3(max(rgb, 0.0)), srgb_encode3(cam), a));
		}
	}

	if (u.flags & F_MASKS) rgb = local_color(rgb, L, u);

	// A camera profile (DCP) belongs under the look: with a LUT its tables run before it.
	// Amount 0 keeps the order, so the Amount slider has no jump.
	bool cam_first = (u.flags & F_CAMERA) && (u.flags & (F_CUBE | F_CUBE_ORDER));
	if (cam_first) rgb = camera_tables(rgb, u, dcp);
	if (u.flags & F_CUBE) rgb = cube_apply(rgb, u, cube);

	if (u.flags & F_CURVES) {
		float3 v = srgb_encode3(max(rgb, 0.0));
		v = float3(curve_lookup(lut, v.r, 3), curve_lookup(lut, v.g, 3), curve_lookup(lut, v.b, 3));
		v = float3(curve_lookup(lut, v.r, 0), curve_lookup(lut, v.g, 1), curve_lookup(lut, v.b, 2));
		rgb = srgb_decode3(v);
	}
	if (u.flags & F_MASKS) {
		// Local curves, after the global curves, each mixed in by the weight of its mask.
		for (uint g = 0; g < 16; g++) {
			if (u.mask_head[g].z < 0.5) continue;
			float m = mask_group_weight(qo, max(float3(s.rgb), 0.0), g, u, mrec, brush, smp, 0u) * u.mask_head[g].y;
			if (m <= 0.0) continue;
			float3 v = srgb_encode3(max(rgb, 0.0));
			float3 w = float3(mask_curve(mrec, g, v.r), mask_curve(mrec, g, v.g), mask_curve(mrec, g, v.b));
			rgb = srgb_decode3(mix(v, w, m));
		}
	}

	if (u.flags & F_SHADOW_TINT) {
		// Green (-) to magenta (+) in the darks, fading out by mid gray.
		float3 lab = to_oklab(rgb, u);
		lab.y += u.look_misc.x * (1.0 - smoothstep(0.1, 0.6, lab.x)) * 0.06;
		rgb = max(from_oklab(lab, u), 0.0);
	}
	if (u.flags & F_POINT) rgb = point_colors(rgb, max(float3(s.rgb), 0.0), u);
	if ((u.flags & F_CAMERA) && !cam_first) rgb = camera_tables(rgb, u, dcp);

	if (u.flags & (F_COLOR | F_GRADE | F_GRADE_TOOLS)) {
		if (u.flags & F_GRADE_TOOLS) rgb = grade_density(rgb, u);
		float3 lab = to_oklab(rgb, u);
		float C = length(lab.yz);
		float h = atan2(lab.z, lab.y);
		if (h < 0.0) h += 6.2831853;
		float L = lab.x;
		float sL = L, sC = C, sh = h;
		if (u.flags & F_COLOR) {
			// HSL: two overlapping bands with cos^2 weights (partition of unity).
			uint i = 7;
			for (uint k = 0; k < 8; k++) {
				if (h >= band_value(u.hsl_center, k)) i = k;
			}
			uint j = (i + 1) & 7;
			float c0 = band_value(u.hsl_center, i);
			float c1 = band_value(u.hsl_center, j);
			float hh = h < c0 ? h + 6.2831853 : h;
			if (c1 <= c0) c1 += 6.2831853;
			float t = saturate((hh - c0) / (c1 - c0));
			float w0 = cos(t * 1.5707963);
			w0 *= w0;
			float w1 = 1.0 - w0;
			float dh = w0 * band_value(u.hsl_hue, i) + w1 * band_value(u.hsl_hue, j);
			float ds = w0 * band_value(u.hsl_sat, i) + w1 * band_value(u.hsl_sat, j);
			float dl = w0 * band_value(u.hsl_lum, i) + w1 * band_value(u.hsl_lum, j);
			float cw = smoothstep(0.0, 0.08, C);
			h += dh * cw;
			C *= max(1.0 + ds, 0.0);
			L *= exp2(dl * cw / 3.0);

			// Vibrance: favors muted colors, protects skin.
			if (u.vibrance > 0.0) {
				float skin = exp(-pow((h - 0.95) / 0.35, 2.0));
				float muted = 1.0 - smoothstep(0.0, 0.22, C);
				C *= 1.0 + u.vibrance * muted * (1.0 - 0.6 * skin);
			} else if (u.vibrance < 0.0) {
				C *= 1.0 + u.vibrance * (0.5 + 0.5 * smoothstep(0.0, 0.15, C));
			}
			C *= max(1.0 + u.saturation, 0.0);
		}
		lab = float3(L, C * cos(h), C * sin(h));
		if (u.flags & F_GRADE) {
			float lb = pow(saturate(lab.x), u.grade_balance);
			float w = u.grade_width;
			float ws = 1.0 - smoothstep(0.38 - w, 0.38 + w, lb);
			float wh = smoothstep(0.62 - w, 0.62 + w, lb);
			float wm = max(1.0 - ws - wh, 0.0);
			float4 g = ws * u.grade[0] + wm * u.grade[1] + wh * u.grade[2] + u.grade[3];
			float fade = saturate(lab.x * 5.0);
			lab.yz += g.xy * fade;
			lab.x *= exp2(g.z / 3.0);
		}
		if (u.flags & F_GRADE_TOOLS) {
			// Color curves read the color before the mixer; roll-off pulls the ends to neutral.
			float Ct = length(lab.yz);
			float ht = atan2(lab.z, lab.y);
			if (ht < 0.0) ht += 6.2831853;
			float cw = smoothstep(0.0, 0.08, sC);
			float uh = (sh - band_value(u.hsl_center, 0)) * 0.15915494309189535;
			uh -= floor(uh);
			ht += color_curve(lut, 0u, uh) * 0.0174532925199433 * cw;
			Ct *= max(1.0 + color_curve(lut, 1u, uh) * cw, 0.0);
			lab.x *= exp2(color_curve(lut, 2u, uh) * cw / 3.0);
			Ct *= max(1.0 + color_curve(lut, 3u, saturate(sL)), 0.0);
			Ct *= max(1.0 + color_curve(lut, 4u, saturate(sC / 0.32)), 0.0);
			float Lt = lab.x;
			Ct *= (1.0 - u.rolloff_hi * smoothstep(0.72, 1.0, Lt)) * (1.0 - u.rolloff_lo * (1.0 - smoothstep(0.0, 0.25, Lt)));
			lab.yz = Ct * float2(cos(ht), sin(ht));
		}
		rgb = from_oklab(lab, u);
	}

	if (u.flags & F_VIGNETTE) {
		float2 q = affine(u.c2v, cf);
		float m = smoothstep(u.vig_start, u.vig_start + u.vig_width, vig_radius(q, u));
		if (u.vig_amount < 0.0) {
			float y = dot(max(rgb, 0.0), LUMA_2020) / u.tone_t;
			float protect = smoothstep(0.5, 1.0, y) * saturate(u.look_misc.z * 1.5);
			rgb *= exp2(u.vig_amount * 3.0 * m * (1.0 - protect));
		} else {
			rgb = mix(rgb, float3(u.tone_t), u.vig_amount * 0.85 * m);
		}
	}

	if (u.flags & F_GRAIN) {
		float2 o = qo / u.grain_cell;
		float r = u.look_misc.w;
		float n = gradient_noise(o) * 0.75 * (1.5 - r) + gradient_noise(o * 2.17 + 13.7) * 0.4 * (0.5 + r) +
		          gradient_noise(o * 0.47 + 71.3) * 0.25;
		float3 v = srgb_encode3(max(rgb / u.tone_t, 0.0));
		float y = dot(v, LUMA_2020);
		float w = 1.0 - 0.7 * pow(2.0 * y - 1.0, 2.0);
		float ga = max(u.grain_amount + lv(L, 17) * 0.0014, 0.0); // local grain: +-100 = +-the full global range
		v += n * ga * u.grain_gain * w;
		rgb = srgb_decode3(max(v, 0.0)) * u.tone_t;
	}

	if (u.flags & F_NODE) {
		float nk = node_key(qo, s, u, mrec, brush, smp) * clamp(u.node_amount * 0.01, 0.0, 1.0);
		if (u.node_mode == 2u) {
			// Layer input: the graded image without its key; the key times amount goes in alpha.
			if (node_mid) {
				dst.write(half4(half3(max(rgb, 0.0)), half(nk)), gid);
				return;
			}
		} else if (u.node_mode == 1u) {
			if (u.node_src != 0u) {
				if (nk < 1.0) rgb = decode_s3(mix(encode_s3(node_in), encode_s3(rgb), nk));
			} else if (nk < 1.0) {
				float3 inp = max(float3(film.read(uint2(cp)).rgb), 0.0);
				rgb = decode_s3(mix(encode_s3(inp), encode_s3(rgb), nk));
			}
		}
		if (node_mid) {
			dst.write(half4(half3(max(rgb, 0.0)), s.a), gid);
			return;
		}
	}

	// Output space and gamut: hue-preserving desaturation for out-of-range values.
	float3 o = mul3(u.out_m, rgb);
	float y = dot(o, u.out_luma.xyz);
	float mn = min3(o);
	if (mn < 0.0) {
		o = y > 0.0 ? y + (o - y) * (y / (y - mn)) : float3(0.0);
		y = max(y, 0.0);
	}
	float mx = max3(o);
	if (mx > u.tone_t) {
		o = y < u.tone_t ? y + (o - y) * ((u.tone_t - y) / (mx - y)) : float3(u.tone_t);
	}
	if (u.flags & F_PROOF) o = proof_colors(o, proof);
	if (u.overlay.w > 0.5) {
		// Masking tool overlay: the selected group (or one component) tinted over the photo.
		uint ov = uint(u.overlay.w - 0.5);
		float m = mask_group_weight(qo, max(float3(s.rgb), 0.0), ov % 16u, u, mrec, brush, smp, ov / 16u);
		o = mix(o, u.overlay.rgb, 0.5 * m);
	}
	dst.write(half4(half3(max(o, 0.0)), s.a), gid);
}

kernel void develop(texture2d<half, access::read> src [[texture(0)]],
                    texture2d<float, access::sample> ab_local [[texture(1)]],
                    texture2d<float, access::sample> ab_clarity [[texture(2)]],
                    texture2d<float, access::sample> ab_dehaze [[texture(3)]],
                    texture2d<float, access::sample> ab_texture [[texture(4)]],
                    texture2d<half, access::write> dst [[texture(5)]],
                    texture2d<half, access::read> film [[texture(6)]],
                    sampler smp [[sampler(0)]],
                    constant Develop_Uniforms& u [[buffer(0)]],
                    device const float4* air [[buffer(1)]],
                    device const float4* lut [[buffer(2)]],
                    device const float4* mrec [[buffer(3)]],
                    texture2d<float, access::sample> brush [[texture(7)]],
                    texture2d<half, access::read> lsharp [[texture(8)]],
                    texture2d<half, access::read> nrf [[texture(9)]],
                    device const float4* proof [[buffer(4)]],
                    device const float* dcp [[buffer(5)]],
                    device const packed_float3* cube [[buffer(6)]],
                    texture2d<float, access::sample> depth [[texture(10)]],
                    texture2d<half, access::read> film_node [[texture(11)]],
                    uint2 gid [[thread_position_in_grid]]) {
	// (film_node is slot 11: the film result of a node pass, while slot 6 holds the node input image.)
	develop_t<false>(src, ab_local, ab_clarity, ab_dehaze, ab_texture, dst, film, film_node, smp, u, air, lut, mrec, brush, lsharp, nrf, proof, dcp, cube, depth, gid);
}

// Anchored region (zoomed view): see canvas_affine.
kernel void develop_anchored(texture2d<half, access::read> src [[texture(0)]],
                             texture2d<float, access::sample> ab_local [[texture(1)]],
                             texture2d<float, access::sample> ab_clarity [[texture(2)]],
                             texture2d<float, access::sample> ab_dehaze [[texture(3)]],
                             texture2d<float, access::sample> ab_texture [[texture(4)]],
                             texture2d<half, access::write> dst [[texture(5)]],
                             texture2d<half, access::read> film [[texture(6)]],
                             sampler smp [[sampler(0)]],
                             constant Develop_Uniforms& u [[buffer(0)]],
                             device const float4* air [[buffer(1)]],
                             device const float4* lut [[buffer(2)]],
                             device const float4* mrec [[buffer(3)]],
                             texture2d<float, access::sample> brush [[texture(7)]],
                             texture2d<half, access::read> lsharp [[texture(8)]],
                             texture2d<half, access::read> nrf [[texture(9)]],
                             device const float4* proof [[buffer(4)]],
                             device const float* dcp [[buffer(5)]],
                             device const packed_float3* cube [[buffer(6)]],
                             texture2d<float, access::sample> depth [[texture(10)]],
                             texture2d<half, access::read> film_node [[texture(11)]],
                             uint2 gid [[thread_position_in_grid]]) {
	develop_t<true>(src, ab_local, ab_clarity, ab_dehaze, ab_texture, dst, film, film_node, smp, u, air, lut, mrec, brush, lsharp, nrf, proof, dcp, cube, depth, gid);
}

// ---------------------------------------------------------------------------
// Histogram of the display output (sRGB-encoded linear P3), with optional
// clipping overlay written back into the output.

struct Hist_Uniforms {
	uint2 origin;
	uint2 size;
	float white;
	uint  tint;       // 0 none, 1 clipping, 2 false color
	uint2 _pad;
};

// Exposure zones of the display color c (1 = white) as linear P3 colors: crushed purple, dark
// blue, mid gray green, one stop over it pink, nearly white yellow, clipped red. The rest is gray.
static float3 false_color(float3 c) {
	float y = max(dot(c, float3(0.2290, 0.6917, 0.0793)), 0.0);
	float ev = log2(max(y, 1e-6) / 0.18);
	if (max3(c) >= 0.999) return float3(1.0, 0.0, 0.0);
	if (y >= 0.85) return float3(1.0, 0.72, 0.0);
	if (y <= 1.0 / 2048.0) return float3(0.25, 0.0, 0.6);
	if (y <= 0.004) return float3(0.0, 0.12, 0.8);
	if (abs(ev) <= 0.17) return float3(0.02, 0.45, 0.05);
	if (abs(ev - 1.0) <= 0.17) return float3(0.9, 0.25, 0.35);
	return float3(y, y, y);
}

kernel void hist_clear(device uint* hist [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
	if (gid < 1024) hist[gid] = 0;
}

kernel void histogram(texture2d<half, access::read_write> img [[texture(0)]],
                      device atomic_uint* hist [[buffer(0)]],
                      constant Hist_Uniforms& u [[buffer(1)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint2 tid [[thread_position_in_threadgroup]],
                      uint lid [[thread_index_in_threadgroup]]) {
	threadgroup atomic_uint local[1024];
	for (uint i = lid; i < 1024; i += 256) atomic_store_explicit(&local[i], 0, memory_order_relaxed);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const float3 luma_p3 = float3(0.2290, 0.6917, 0.0793);
	for (uint dy = 0; dy < 4; dy++) {
		for (uint dx = 0; dx < 4; dx++) {
			uint2 p = tg * 64 + tid + uint2(dx, dy) * 16;
			if (p.x >= u.size.x || p.y >= u.size.y) continue;
			uint2 q = p + u.origin;
			half4 v = img.read(q);
			if (v.a <= 0.0h) continue;
			float3 c = float3(v.rgb) / u.white;
			float3 e = srgb_encode3(saturate(c));
			uint3 b = uint3(e * 255.0 + 0.5);
			uint l = uint(srgb_encode(saturate(dot(c, luma_p3))) * 255.0 + 0.5);
			atomic_fetch_add_explicit(&local[b.r], 1, memory_order_relaxed);
			atomic_fetch_add_explicit(&local[256 + b.g], 1, memory_order_relaxed);
			atomic_fetch_add_explicit(&local[512 + b.b], 1, memory_order_relaxed);
			atomic_fetch_add_explicit(&local[768 + l], 1, memory_order_relaxed);
			if (u.tint == 2) {
				img.write(half4(half3(false_color(c)), v.a), q);
			} else if (u.tint) {
				if (max3(c) >= 0.999) img.write(half4(1.0h, 0.0h, 0.0h, v.a), q);
				else if (max3(c) <= 1.0 / 2048.0) img.write(half4(0.0h, 0.25h, 1.0h, v.a), q);
			}
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (uint i = lid; i < 1024; i += 256) {
		uint n = atomic_load_explicit(&local[i], memory_order_relaxed);
		if (n) atomic_fetch_add_explicit(&hist[i], n, memory_order_relaxed);
	}
}

// ---------------------------------------------------------------------------
// Export: linear tile -> 16-bit sRGB-encoded pixels in a shared buffer.

struct Encode_Uniforms {
	uint2 tile_origin; // in the output image
	uint2 tile_size;
	uint  out_width;
	uint  transfer;   // 0 sRGB curve, 1 Adobe RGB (gamma 563/256), 2 ProPhoto (gamma 1.8, linear toe)
	uint  _pad[2];
};

// Export transfer curve: linear 0..1 to code value 0..1.
static inline float3 export_encode(float3 c, uint transfer) {
	if (transfer == 1) return pow(c, float3(256.0 / 563.0));
	if (transfer == 2) return select(pow(c, float3(1.0 / 1.8)), c * 16.0, c < float3(1.0 / 512.0));
	return srgb_encode3(c);
}

kernel void encode_u16(texture2d<half, access::read> src [[texture(0)]],
                       device ushort4* out [[buffer(0)]],
                       constant Encode_Uniforms& u [[buffer(1)]],
                       uint2 gid [[thread_position_in_grid]]) {
	if (any(gid >= u.tile_size)) return;
	float3 c = saturate(float3(src.read(gid).rgb));
	float3 e = export_encode(c, u.transfer) * 65535.0 + 0.5;
	uint2 p = gid + u.tile_origin;
	out[p.y * u.out_width + p.x] = ushort4(ushort3(e), 65535);
}

// Film Amount (passes.blood encode_develop): mix of the film-off render (off)
// and the film render (dst) in OKLab.
struct Film_Mix_Uniforms {
	float4 lms_from_out[3];
	float4 out_from_lms[3];
	int2   offset;
	float  amount;
	float  _pad;
};

static inline float3 mix_to_oklab(float3 c, constant Film_Mix_Uniforms& m) {
	float3 lms = float3(dot(m.lms_from_out[0].xyz, c), dot(m.lms_from_out[1].xyz, c), dot(m.lms_from_out[2].xyz, c));
	return sign(lms) * pow(abs(lms), 1.0 / 3.0);
}

static inline float3 mix_from_oklab(float3 l, constant Film_Mix_Uniforms& m) {
	float3 lms = l * l * l;
	return float3(dot(m.out_from_lms[0].xyz, lms), dot(m.out_from_lms[1].xyz, lms), dot(m.out_from_lms[2].xyz, lms));
}

kernel void film_mix(texture2d<half, access::read> off [[texture(0)]],
                     texture2d<half, access::read_write> dst [[texture(1)]],
                     constant Film_Mix_Uniforms& m [[buffer(0)]],
                     uint2 tid [[thread_position_in_grid]]) {
	uint2 gid = tid + uint2(m.offset);
	if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
	half4 f = dst.read(gid);
	float3 a = mix_to_oklab(float3(off.read(gid).rgb), m);
	float3 b = mix_to_oklab(float3(f.rgb), m);
	dst.write(half4(half3(max(mix_from_oklab(mix(a, b, m.amount), m), 0.0)), f.a), gid);
}

// Mixers of the node graph (graph_render.blood): one call per input, ping-pong between
// two textures. All mixes, sums and blends are on signed sRGB-encoded Rec.2020 values.
struct Node_Mix_Uniforms {
	uint   op;       // 0 parallel: a + b - base; 1 layer: mix(a, blend(a, b), k)
	uint   blend;    // core.Blend index
	uint   use_alpha; // layer: k is b.a (grade node layer, key * amount)
	float  weight;   // layer: k when use_alpha is 0
	float4 lms_from_rgb[3];
	float4 rgb_from_lms[3];
};

static float nm_blend_channel(float cb, float cs, uint mode) {
	switch (mode) {
	case 1u: return cb + cs; // Add, not clamped
	case 2u: return max(cb - cs, 0.0); // Subtract
	case 3u: return cb * cs; // Multiply
	case 4u: return cb + cs - cb * cs; // Screen
	case 5u: { // Overlay
		return cb <= 0.5 ? 2.0 * cb * cs : 1.0 - 2.0 * (1.0 - cb) * (1.0 - cs);
	}
	case 6u: { // SoftLight
		if (cs <= 0.5) return cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb);
		float d = cb <= 0.25 ? ((16.0 * cb - 12.0) * cb + 4.0) * cb : sqrt(max(cb, 0.0));
		return cb + (2.0 * cs - 1.0) * (d - cb);
	}
	case 7u: return max(cb, cs); // Lighten
	case 8u: return min(cb, cs); // Darken
	case 9u: return abs(cb - cs); // Difference
	default: return cs; // Normal
	}
}

static float3 nm_to_lab(float3 lin, constant Node_Mix_Uniforms& u) {
	float3 lms = mul3(u.lms_from_rgb, lin);
	lms = float3(cbrt_s(lms.x), cbrt_s(lms.y), cbrt_s(lms.z));
	return float3(0.2104542553 * lms.x + 0.7936177850 * lms.y - 0.0040720468 * lms.z,
	              1.9779984951 * lms.x - 2.4285922050 * lms.y + 0.4505937099 * lms.z,
	              0.0259040371 * lms.x + 0.7827717662 * lms.y - 0.8086757660 * lms.z);
}

static float3 nm_from_lab(float3 lab, constant Node_Mix_Uniforms& u) {
	float3 lms = float3(lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z,
	                    lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z,
	                    lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z);
	return mul3(u.rgb_from_lms, lms * lms * lms);
}

static float3 nm_blend(float3 cb_s, float3 cs_s, uint mode, constant Node_Mix_Uniforms& u) {
	if (mode == 10u || mode == 11u) {
		// Color and Luminosity in OkLab: L, a, b of linear Rec.2020.
		float3 bl = nm_to_lab(decode_s3(cb_s), u);
		float3 sl = nm_to_lab(decode_s3(cs_s), u);
		float3 o = mode == 10u ? float3(bl.x, sl.y, sl.z) : float3(sl.x, bl.y, bl.z);
		return encode_s3(nm_from_lab(o, u));
	}
	return float3(nm_blend_channel(cb_s.r, cs_s.r, mode), nm_blend_channel(cb_s.g, cs_s.g, mode), nm_blend_channel(cb_s.b, cs_s.b, mode));
}

kernel void node_mix(texture2d<half, access::read> a [[texture(0)]],
                     texture2d<half, access::read> b [[texture(1)]],
                     texture2d<half, access::read> base [[texture(2)]],
                     texture2d<half, access::write> dst [[texture(3)]],
                     constant Node_Mix_Uniforms& u [[buffer(0)]],
                     uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
	half4 ca = a.read(gid);
	half4 cb = b.read(gid);
	if (u.op == 2u) { dst.write(cb, gid); return; }
	float3 xa = encode_s3(float3(ca.rgb));
	float3 xb = encode_s3(float3(cb.rgb));
	float3 outv;
	if (u.op == 0u) {
		float3 xbase = encode_s3(float3(base.read(gid).rgb));
		outv = decode_s3(xa + xb - xbase);
	} else {
		float k = u.use_alpha != 0u ? float(cb.a) : u.weight;
		float3 bl = nm_blend(xa, xb, u.blend, u);
		outv = decode_s3(mix(xa, bl, k));
	}
	dst.write(half4(half3(outv), ca.a), gid);
}

// Nearest-neighbor filter of the shown view (viewport.blood pixel_view):
// each view px blends to the input at the center of its source texel.
struct Pixel_Snap_Uniforms {
	float4 src_from_layout[3];
	float4 layout_from_src[3];
	int2   layout_from_view;
	int2   tex_from_layout;
	int2   lo; // rendered texels of the input [lo, hi)
	int2   hi;
	float2 src_size;
	float  amount;
	float  _pad;
};

kernel void pixel_snap(texture2d<half, access::read> src [[texture(0)]],
                       texture2d<half, access::write> dst [[texture(1)]],
                       constant Pixel_Snap_Uniforms& u [[buffer(0)]],
                       uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
	int2 q = int2(gid) + u.layout_from_view;
	int2 k = q + u.tex_from_layout;
	if (any(k < 0) || k.x >= int(src.get_width()) || k.y >= int(src.get_height())) {
		dst.write(half4(0.0h), gid);
		return;
	}
	half4 c = src.read(uint2(k));
	float2 p = float2(q) + 0.5;
	float2 t = proj_apply(u.src_from_layout, p);
	if (all(t >= 0.0) && all(t < u.src_size)) {
		float2 m = floor(t) + 0.5;
		float2 l = proj_apply(u.layout_from_src, m);
		int2 kc = clamp(int2(floor(l)) + u.tex_from_layout, u.lo, u.hi - 1);
		half4 s = src.read(uint2(kc));
		c = u.amount >= 1.0 ? s : mix(c, s, half(u.amount));
	}
	dst.write(c, gid);
}
