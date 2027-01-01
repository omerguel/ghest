// Ghest develop pipeline, HLSL (cs_5_0) port of develop.metal for Windows
// (winmetal). Keep both files in step. Working space: linear Rec.2020,
// 1.0 = SDR diffuse white.
//
// Bindings (src/winmetal/CONTRACT.md): setBytes(i) = cbuffer b<i>,
// setBuffer(i) = ByteAddressBuffer t<i> / RWByteAddressBuffer u<i>,
// setTexture(i) = t<32+i> (read) / u<32+i> (write), sampler(i) = s<i>.
// Half textures are RGBA16Float; the math runs in float.

cbuffer WM_Dispatch : register(b13) {
	uint3 wm_grid;
	uint wm_pad0;
	uint3 wm_groups;
	uint wm_pad1;
};

#define GUARD(id) if (any((id) >= wm_grid.xy)) return

static const float3 LUMA_2020 = float3(0.2627, 0.6780, 0.0593);
// Offset for log luminance; keeps local operators calm near black.
static const float LOG_EPS = 1.0 / 4096.0;

float3 mul3(float4 m0, float4 m1, float4 m2, float3 c) {
	return float3(dot(m0.xyz, c), dot(m1.xyz, c), dot(m2.xyz, c));
}

float2 affine2(float4 a0, float4 a1, float2 p) {
	return float2(dot(a0.xy, p) + a0.z, dot(a1.xy, p) + a1.z);
}

float max3(float3 c) { return max(c.r, max(c.g, c.b)); }
float min3(float3 c) { return min(c.r, min(c.g, c.b)); }

float log_lum(float3 c) {
	return log2(max(dot(c, LUMA_2020), 0.0) + LOG_EPS);
}

float srgb_encode(float x) {
	return x <= 0.0031308 ? x * 12.92 : 1.055 * pow(abs(x), 1.0 / 2.4) - 0.055;
}
float srgb_decode(float x) {
	return x <= 0.04045 ? x / 12.92 : pow(abs((x + 0.055) / 1.055), 2.4);
}
float3 srgb_encode3(float3 c) { return float3(srgb_encode(c.r), srgb_encode(c.g), srgb_encode(c.b)); }
float3 srgb_decode3(float3 c) { return float3(srgb_decode(c.r), srgb_decode(c.g), srgb_decode(c.b)); }
// Signed sRGB curve for the mixes between nodes: sign(x) * encode(abs(x)), extended above 1.
float curve_s(float x) { return sign(x) * srgb_encode(abs(x)); }
float curve_s_inv(float x) { return sign(x) * srgb_decode(abs(x)); }
float3 encode_s3(float3 c) { return float3(curve_s(c.r), curve_s(c.g), curve_s(c.b)); }
float3 decode_s3(float3 c) { return float3(curve_s_inv(c.r), curve_s_inv(c.g), curve_s_inv(c.b)); }

uint2 tex_dim(Texture2D<float4> t) {
	uint w, h;
	t.GetDimensions(w, h);
	return uint2(w, h);
}
uint2 rw_dim(RWTexture2D<float4> t) {
	uint w, h;
	t.GetDimensions(w, h);
	return uint2(w, h);
}

SamplerState smp : register(s0);

// Round to the nearest half before a store to an RGBA16Float texture: D3D11
// may convert float to half toward zero (Metal rounds to nearest), which
// biased an identity export by -1/255 over many pixels.
float4 rh(float4 v) { return f16tof32(f32tof16(v)); }

// ---------------------------------------------------------------------------
// Ingest: 16-bit encoded source -> linear Rec.2020 half float.

#define TF_LINEAR 0
#define TF_SRGB   1
#define TF_REC709 2
#define TF_PQ     3
#define TF_HLG    4
#define TF_GAMMA  5 // pure power law (Adobe RGB 2.2, ProPhoto 1.8)

struct Ingest_Uniforms {
	float4 to_2020[3];
	uint2  src_size;
	uint2  dst_size;
	uint   transfer;
	uint   src_stride; // pixels per row
	float  scale;      // source pixels per destination pixel, >= 1
	float  gamma;
	uint   row0;       // first destination row of this dispatch
	uint   src_row0;   // Windows: first source row in the band buffer (Metal: padding, 0)
	uint2  _pad;
};

float decode_channel(float x, uint tf, float gamma) {
	switch (tf) {
	case TF_SRGB:
		return srgb_decode(x);
	case TF_REC709:
		return pow(abs(x), 2.4); // BT.1886 display EOTF
	case TF_PQ: {
		const float m1 = 0.1593017578125, m2 = 78.84375;
		const float c1 = 0.8359375, c2 = 18.8515625, c3 = 18.6875;
		float p = pow(abs(x), 1.0 / m2);
		float nits = 10000.0 * pow(max(p - c1, 0.0) / (c2 - c3 * p), 1.0 / m1);
		return nits / 203.0;
	}
	case TF_HLG: {
		const float a = 0.17883277, b = 0.28466892, c = 0.55991073;
		return x <= 0.5 ? x * x / 3.0 : (exp((x - c) / a) + b) / 12.0;
	}
	case TF_GAMMA:
		return pow(abs(x), gamma);
	default:
		return x;
	}
}

ByteAddressBuffer ingest_src : register(t0);
cbuffer Ingest_CB : register(b1) { Ingest_Uniforms iu; };
RWTexture2D<float4> ingest_dst : register(u32);

float3 decode_pixel(uint idx) {
	uint2 v = ingest_src.Load2(idx * 8);
	float3 c = float3(v.x & 0xffff, v.x >> 16, v.y & 0xffff) / 65535.0;
	c = float3(decode_channel(c.r, iu.transfer, iu.gamma), decode_channel(c.g, iu.transfer, iu.gamma), decode_channel(c.b, iu.transfer, iu.gamma));
	if (iu.transfer == TF_HLG) {
		// HLG OOTF for a 1000 nit display, scaled so 203 nits = 1.0.
		float ys = max(dot(c, LUMA_2020), 0.0);
		c *= pow(ys, 0.2) * (1000.0 / 203.0);
	}
	return mul3(iu.to_2020[0], iu.to_2020[1], iu.to_2020[2], c);
}

[numthreads(16, 16, 1)]
void ingest(uint3 tid : SV_DispatchThreadID) {
	GUARD(tid.xy);
	uint2 gid = uint2(tid.x, tid.y + iu.row0);
	if (any(gid >= iu.dst_size)) return;
	float3 c;
	if (iu.scale <= 1.0) {
		c = decode_pixel((gid.y - iu.src_row0) * iu.src_stride + gid.x);
	} else {
		// Area average of the source footprint, in linear light.
		float2 p0 = float2(gid) * iu.scale;
		float2 p1 = p0 + iu.scale;
		uint2 a = uint2(floor(p0));
		uint2 b = min(uint2(ceil(p1)), iu.src_size);
		float3 acc = 0.0;
		float wsum = 0.0;
		for (uint y = a.y; y < b.y; y++) {
			float wy = min(float(y + 1), p1.y) - max(float(y), p0.y);
			for (uint x = a.x; x < b.x; x++) {
				float w = wy * (min(float(x + 1), p1.x) - max(float(x), p0.x));
				acc += decode_pixel((y - iu.src_row0) * iu.src_stride + x) * w;
				wsum += w;
			}
		}
		c = acc / max(wsum, 1e-6);
	}
	ingest_dst[gid] = rh(float4(c, 1.0));
}

// ---------------------------------------------------------------------------
// Resample: geometry (orientation, straighten, crop) and scaling from the
// source mip chain. Rows map a canvas pixel center to source texel coordinates.

// Lensfun profile polynomial at s (lens/model.blood): 1 + s (d1 + s (d2 + s (d3 + s d4))).
float lens_profile(float s, float4 pd) {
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

Texture2D<float4> rs_src : register(t32);
RWTexture2D<float4> rs_dst : register(u33);
cbuffer Resample_CB : register(b0) { Resample_Uniforms ru; };

// Bilinear sample of mip level lod with float weights. The D3D11 sampler
// has 8-bit sub-texel weights: a pixel center a rounding error off the texel
// center took 1/256 of its neighbour (identity exports off by up to 9/255
// at hard edges); Metal filters at higher precision.
float3 bilinear_lod(Texture2D<float4> t, float2 uv, float lod) {
	uint w, h, levels;
	t.GetDimensions(0, w, h, levels);
	uint l = min(uint(lod), levels - 1);
	t.GetDimensions(l, w, h, levels);
	float2 p = uv * float2(w, h) - 0.5;
	float2 i = floor(p);
	float2 f = p - i;
	int2 m = int2(w, h) - 1;
	int2 a = clamp(int2(i), int2(0, 0), m), b = clamp(int2(i) + 1, int2(0, 0), m);
	float3 v00 = t.Load(int3(a.x, a.y, l)).rgb, v10 = t.Load(int3(b.x, a.y, l)).rgb;
	float3 v01 = t.Load(int3(a.x, b.y, l)).rgb, v11 = t.Load(int3(b.x, b.y, l)).rgb;
	return lerp(lerp(v00, v10, f.x), lerp(v01, v11, f.x), f.y);
}

// Source texel of a canvas px center for one channel: tca is the profile TCA of the
// channel (see lens_pt), ca its lateral chromatic aberration from the sliders.
float2 resample_warp(float2 c, float3 tca, float ca) {
	float3 h = float3(c, 1.0);
	float2 q = float2(dot(ru.proj[0].xyz, h), dot(ru.proj[1].xyz, h)) / dot(ru.proj[2].xyz, h);
	if (ru.lens_ca.w != 0.0) {
		// Lens model (geometry.blood lens_distort): sliders, profile, then the channel's chromatic aberration.
		float2 d = q - ru.lens_c.xy;
		float s = length(d) * ru.lens_ca.x;
		float s2 = s * s;
		float f = (1.0 + s2 * (ru.lens_c.z + s2 * ru.lens_c.w)) * lens_profile(s, ru.lens_pd);
		f *= (1.0 + tca.x + s * (tca.y + s * tca.z)) * (1.0 + ca * s2);
		q = ru.lens_c.xy + d * f;
	}
	return affine2(ru.src_rows[0], ru.src_rows[1], q);
}

// One channel's color at canvas px c, from the source mip with the footprint taps.
float3 resample_fetch(float2 c, float3 tca, float ca) {
	float2 p = resample_warp(c, tca, ca);
	float2 inv = 1.0 / ru.src_size;
	float2 uv = p * inv;
	if (ru.footprint <= 1.001) return bilinear_lod(rs_src, uv, ru.lod);
	// 2x2 bilinear taps spread over the pixel footprint (level is prefiltered).
	float2 ax = (resample_warp(c + float2(1, 0), tca, ca) - p) * inv * 0.25;
	float2 ay = (resample_warp(c + float2(0, 1), tca, ca) - p) * inv * 0.25;
	return (bilinear_lod(rs_src, uv - ax - ay, ru.lod) +
	        bilinear_lod(rs_src, uv + ax - ay, ru.lod) +
	        bilinear_lod(rs_src, uv - ax + ay, ru.lod) +
	        bilinear_lod(rs_src, uv + ax + ay, ru.lod)) * 0.25;
}

[numthreads(16, 16, 1)]
void resample(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	GUARD(gid);
	if (any(gid >= ru.dst_size)) return;
	float2 c = float2(gid) + float2(ru.anchor) + 0.5;
	float2 p = resample_warp(c, float3(0.0, 0.0, 0.0), 0.0);
	bool inside = all(p >= -0.5) && all(p <= ru.src_size + 0.5);
	float3 col;
	if (any(ru.lens_ca.yz != 0.0) || any(ru.lens_pt[0].xyz != 0.0) || any(ru.lens_pt[1].xyz != 0.0)) {
		// Chromatic aberration: each channel comes from its own scaled position.
		col = float3(resample_fetch(c, ru.lens_pt[0].xyz, ru.lens_ca.y).r,
		             resample_fetch(c, float3(0.0, 0.0, 0.0), 0.0).g,
		             resample_fetch(c, ru.lens_pt[1].xyz, ru.lens_ca.z).b);
	} else {
		col = resample_fetch(c, float3(0.0, 0.0, 0.0), 0.0);
	}
	rs_dst[gid] = rh(float4(col, inside ? 1.0 : 0.0));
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

cbuffer Lens_Coc_CB : register(b1) { Lens_Coc_Uniforms lcu; };
cbuffer Lens_Blur_CB : register(b0) { Lens_Blur_Uniforms lbu; };
Texture2D<float4> lb_coc : register(t33);
RWTexture2D<float4> lb_dst : register(u34);
Texture2D<float4> lb_wide : register(t35);

[numthreads(16, 16, 1)]
void lens_coc(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	GUARD(gid);
	if (any(gid >= ru.dst_size)) return;
	float2 uv = resample_warp(float2(gid) + float2(ru.anchor) + 0.5, float3(0.0, 0.0, 0.0), 0.0) / ru.src_size;
	float t;
	if (lcu.range.w < 0.5) {
		// Depth 1 = nearest. The full blur is a quarter of the depth outside the sharp range.
		float d = rs_src.SampleLevel(smp, uv, 0).r;
		t = smoothstep(0.0, 0.25, max(lcu.range.y - d, 0.0) + max(d - lcu.range.z, 0.0));
	} else {
		float2 d = uv * lcu.full.xy - lcu.place.xy;
		float2 q = float2(dot(d, lcu.place.zw), dot(d, float2(-lcu.place.w, lcu.place.z))) * lcu.size.xy;
		float r = lcu.range.w > 1.5 ? abs(q.y) : length(q);
		t = pow(saturate((r - 1.0) * lcu.size.z), 1.15);
	}
	rs_dst[gid] = rh((lcu.range.x * t).xxxx);
}

// Shape weight of a sample at offset o (px) of a blur with radius R. Five blades: a
// regular pentagon of circumradius R. Bubble: bright samples count more.
float lens_shape_w(float2 o, float R, float luma, int shape) {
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
[numthreads(16, 16, 1)]
void lens_down(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	GUARD(gid);
	if (any(gid >= rw_dim(lb_dst))) return;
	uint2 m = tex_dim(rs_src) - 1;
	float4 acc = 0.0;
	[loop]
	for (int j = 0; j < lbu.factor; j++) {
		[loop]
		for (int i = 0; i < lbu.factor; i++) {
			uint2 q = min(gid * uint(lbu.factor) + uint2(i, j), m);
			acc += float4(max(rs_src[q].rgb, 0.0), lb_coc[q].r);
		}
	}
	lb_dst[gid] = rh(acc / float(lbu.factor * lbu.factor));
}

[numthreads(16, 16, 1)]
void lens_gather(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	GUARD(gid);
	if (any(gid >= rw_dim(rs_dst))) return;
	float4 center = rs_src[gid];
	float f = float(lbu.factor);
	float R = center.a;
	if (R < f) {
		rs_dst[gid] = center;
		return;
	}
	float2 inv = 1.0 / float2(tex_dim(rs_src));
	float2 at = (float2(gid) + 0.5) * f;
	int n = clamp(int(R / f * 12.0), 48, 192);
	float3 acc = center.rgb;
	float wsum = 1.0;
	[loop]
	for (int i = 0; i < n; i++) {
		float r = sqrt((float(i) + 0.5) / float(n));
		float th = float(i) * 2.3999632;
		float2 o = float2(cos(th), sin(th)) * (r * R);
		float2 q = at + o;
		if (any(q < float2(lbu.lo)) || any(q >= float2(lbu.hi))) continue;
		float4 c = rs_src.SampleLevel(smp, q / f * inv, 0);
		float w = saturate((c.a - r * R) / f + 1.0);
		if (w <= 0.0) continue;
		w *= lens_shape_w(o, R, dot(c.rgb, LUMA_2020), lbu.shape);
		acc += c.rgb * w;
		wsum += w;
	}
	rs_dst[gid] = rh(float4(acc / wsum, R));
}

[numthreads(16, 16, 1)]
void lens_blur(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	GUARD(gid);
	int2 size = int2(tex_dim(rs_src));
	if (any(int2(gid) >= size)) return;
	float4 center = rs_src[gid];
	float R = lb_coc[gid].r;
	if (R < 0.5) {
		lb_dst[gid] = center;
		return;
	}
	float f = float(lbu.factor);
	float mixed = lbu.factor > 1 ? smoothstep(f, 2.0 * f, R) : 0.0;
	float3 fine = 0.0, wide = 0.0;
	if (mixed < 1.0) {
		// Turned per frame px, so all regions of a frame agree.
		float2 fp = float2(int2(gid) + lbu.origin);
		float ang = 6.2831853 * frac(52.9829189 * frac(0.06711056 * fp.x + 0.00583715 * fp.y));
		int n = clamp(int(R * 6.0), 16, 64);
		float3 acc = max(center.rgb, 0.0);
		float asum = 1.0;
		[loop]
		for (int k = 0; k < n; k++) {
			float r = sqrt((float(k) + 0.5) / float(n));
			float th = float(k) * 2.3999632 + ang;
			float2 o = float2(cos(th), sin(th)) * (r * R);
			int2 q = int2(floor(float2(gid) + 0.5 + o));
			// Samples past the edge of the image do not count: the gather stays one-sided there.
			if (any(q < lbu.lo) || any(q >= lbu.hi) || any(q < 0) || any(q >= size)) continue;
			float w = saturate(lb_coc[uint2(q)].r - r * R + 1.0);
			if (w <= 0.0) continue;
			float3 c = max(rs_src[uint2(q)].rgb, 0.0);
			w *= lens_shape_w(o, R, dot(c, LUMA_2020), lbu.shape);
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
		int2 last = int2(tex_dim(lb_wide)) - 1;
		float bsum = 0.0;
		for (int j = 0; j <= 1; j++) {
			for (int i = 0; i <= 1; i++) {
				float4 b = lb_wide[uint2(clamp(p0 + int2(i, j), int2(0, 0), last))];
				float k2 = min(b.a / R, 1.0);
				float wb = (i == 1 ? t.x : 1.0 - t.x) * (j == 1 ? t.y : 1.0 - t.y) * (k2 * k2 + 1e-3);
				wide += b.rgb * wb;
				bsum += wb;
			}
		}
		wide /= max(bsum, 1e-6);
	}
	lb_dst[gid] = rh(float4(lerp(fine, wide, mixed), center.a));
}

// ---------------------------------------------------------------------------
// Retouch spots (develop/retouch.blood). Spot_Gpu is 128 bytes, read from the
// spot buffer as bytes (setBuffer(0) u0 for the fit, setBuffer(2) t2 for retouch).
// Same layout as the Metal struct (fit[3] = fit0..fit2). Stroke points (float2,
// normalized) are read from t2 (fit) or t3 (retouch). Remove patches (float4
// texels) are read from t4 (retouch).

struct Spot_Gpu {
	float4 geom;
	float4 src;
	float4 fit0;
	float4 fit1;
	float4 fit2;
	float4 red;
	float4 box;
	float4 path;
};

struct Retouch_Uniforms {
	float2 src_size;
	uint   count;
	float  lod;   // the canvas mip (Resample_Uniforms.lod): the heal fit samples at it
};

cbuffer Retouch_CB : register(b1) { Retouch_Uniforms rtu; };
Texture2D<float4> rt_base : register(t32);
Texture2D<float4> rt_src : register(t33);
RWTexture2D<float4> rt_dst : register(u34);
ByteAddressBuffer rt_spots : register(t2);
ByteAddressBuffer rt_pts : register(t3);
ByteAddressBuffer rt_patch : register(t4);
ByteAddressBuffer rt_ring : register(t5);
RWByteAddressBuffer rt_fit : register(u0);
Texture2D<float4> fit_src : register(t32);

Spot_Gpu load_spot(ByteAddressBuffer b, uint i) {
	uint o = i * 128;
	Spot_Gpu s;
	s.geom = asfloat(b.Load4(o));
	s.src = asfloat(b.Load4(o + 16));
	s.fit0 = asfloat(b.Load4(o + 32));
	s.fit1 = asfloat(b.Load4(o + 48));
	s.fit2 = asfloat(b.Load4(o + 64));
	s.red = asfloat(b.Load4(o + 80));
	s.box = asfloat(b.Load4(o + 96));
	s.path = asfloat(b.Load4(o + 112));
	return s;
}

Spot_Gpu load_spot(RWByteAddressBuffer b, uint i) {
	uint o = i * 128;
	Spot_Gpu s;
	s.geom = asfloat(b.Load4(o));
	s.src = asfloat(b.Load4(o + 16));
	s.fit0 = asfloat(b.Load4(o + 32));
	s.fit1 = asfloat(b.Load4(o + 48));
	s.fit2 = asfloat(b.Load4(o + 64));
	s.red = asfloat(b.Load4(o + 80));
	s.box = asfloat(b.Load4(o + 96));
	s.path = asfloat(b.Load4(o + 112));
	return s;
}

// Stroke point i of a points buffer (float2, normalized).
float2 load_point(ByteAddressBuffer b, uint i) {
	return asfloat(b.Load2(i * 8));
}

// Heal: the ring samples of each spot. Per sample: the position (texels, the circle
// edge or the stroke band) and the difference of the source at the sample and at
// the sample moved by the shift (src(q) - src(q + shift)). The apply interpolates
// these differences inside the spot (heal_correction), taken from 8 times coarser
// mips so that only the color and brightness offset is carried. Slot i of the ring buffer
// (u3) holds RETOUCH_BAND samples, two float4 each. fit0.w is the sample count.
// One thread per spot.
#define RETOUCH_RING 64
#define RETOUCH_BAND 128
#define RETOUCH_RING_LOD 3.0 // the ring differences are read 3 mips up: the color offset, not the texture

ByteAddressBuffer rt_fit_pts : register(t2);
RWByteAddressBuffer rt_ring_w : register(u3);

[numthreads(64, 1, 1)]
void retouch_fit(uint3 id : SV_DispatchThreadID) {
	uint i = id.x;
	if (i >= rtu.count) return;
	Spot_Gpu s = load_spot(rt_fit, i);
	if (s.src.w != 0.0) return;
	float long_edge = max(rtu.src_size.x, rtu.src_size.y);
	float2 center = s.geom.xy * rtu.src_size;
	float R = s.geom.z * long_edge;
	float2 shift = s.src.xy * rtu.src_size;
	// Sample positions (texels): the circle edge, or per stroke point the band
	// sides at 1.15 and 1.45 radii along the path normal.
	float2 q_list[RETOUCH_BAND];
	int nq = 0;
	int np = (int)s.path.x;
	if (np < 2) {
		for (int k = 0; k < RETOUCH_RING; k++) {
			float a = 6.2831853 * float(k) / float(RETOUCH_RING);
			q_list[nq++] = center + R * float2(cos(a), sin(a));
		}
	} else {
		uint first = (uint)s.path.y;
		for (int j = 0; j < np; j++) {
			float2 pj = load_point(rt_fit_pts, first + j) * rtu.src_size;
			float2 t = load_point(rt_fit_pts, first + min(j + 1, np - 1)) * rtu.src_size - load_point(rt_fit_pts, first + max(j - 1, 0)) * rtu.src_size;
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
	uint o = i * 128;
	rt_fit.Store4(o + 32, asuint(float4(0.0, 0.0, 0.0, float(nq))));
	uint ring_base = i * RETOUCH_BAND * 2;
	for (int k = 0; k < nq; k++) {
		float2 q = q_list[k];
		float3 d = bilinear_lod(fit_src, q / rtu.src_size, rtu.lod + RETOUCH_RING_LOD) - bilinear_lod(fit_src, (q + shift) / rtu.src_size, rtu.lod + RETOUCH_RING_LOD);
		rt_ring_w.Store4((ring_base + 2 * k) * 16, asuint(float4(q, 0.0, 0.0)));
		rt_ring_w.Store4((ring_base + 2 * k + 1) * 16, asuint(float4(d, 0.0)));
	}
}

// Source color at canvas px c moved by shift (texels), with the footprint taps.
float3 retouch_fetch(float2 c, float2 shift) {
	float2 p0 = resample_warp(c, float3(0.0, 0.0, 0.0), 0.0);
	float2 inv = 1.0 / ru.src_size;
	float2 uv = (p0 + shift) * inv;
	if (ru.footprint <= 1.001) return bilinear_lod(rt_src, uv, ru.lod);
	float2 ax = (resample_warp(c + float2(1, 0), float3(0.0, 0.0, 0.0), 0.0) - p0) * inv * 0.25;
	float2 ay = (resample_warp(c + float2(0, 1), float3(0.0, 0.0, 0.0), 0.0) - p0) * inv * 0.25;
	return (bilinear_lod(rt_src, uv - ax - ay, ru.lod) +
	        bilinear_lod(rt_src, uv + ax - ay, ru.lod) +
	        bilinear_lod(rt_src, uv - ax + ay, ru.lod) +
	        bilinear_lod(rt_src, uv + ax + ay, ru.lod)) * 0.25;
}

// Remove: the patch at source texel p, bilinear over the patch texels. The box
// (texels) maps onto the patch's w x h texels.
float3 remove_fetch(float2 p, float4 box, float4 fit0) {
	float2 wh = fit0.yz;
	float2 t = (p - box.xy) / max(box.zw - box.xy, float2(1e-3, 1e-3)) * wh - 0.5;
	float2 fl = floor(t);
	float2 f = t - fl;
	float2 hi = wh - 1.0;
	int2 i0 = (int2)clamp(fl, float2(0.0, 0.0), hi);
	int2 i1 = (int2)clamp(fl + 1.0, float2(0.0, 0.0), hi);
	uint w = (uint)wh.x;
	uint base = (uint)fit0.x;
	float3 a = asfloat(rt_patch.Load4((base + i0.y * w + i0.x) * 16)).rgb;
	float3 b = asfloat(rt_patch.Load4((base + i0.y * w + i1.x) * 16)).rgb;
	float3 c = asfloat(rt_patch.Load4((base + i1.y * w + i0.x) * 16)).rgb;
	float3 d = asfloat(rt_patch.Load4((base + i1.y * w + i1.x) * 16)).rgb;
	return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

// Heal correction at source texel p: the Gaussian mean of the ring differences
// (sigma = R / 2, normalized, the nearest sample as the reference so no weight
// underflows). On the ring it is the ring difference, so the heal joins the photo
// with no seam, and inside it is smooth: no plane, no gray disc.
float3 heal_correction(uint base, int n, float2 p, float R) {
	float dmin2 = 3.4e38;
	for (int k = 0; k < n; k++) {
		float2 e = p - asfloat(rt_ring.Load4((base + 2 * k) * 16)).xy;
		dmin2 = min(dmin2, dot(e, e));
	}
	float ks = 2.0 / max(R * R, 1.0);
	float ws = 0.0;
	float3 acc = 0.0;
	for (int k = 0; k < n; k++) {
		float2 e = p - asfloat(rt_ring.Load4((base + 2 * k) * 16)).xy;
		float w = exp(-(dot(e, e) - dmin2) * ks);
		ws += w;
		acc += w * asfloat(rt_ring.Load4((base + 2 * k + 1) * 16)).rgb;
	}
	return ws > 0.0 ? acc / ws : float3(0.0, 0.0, 0.0);
}

// Retouch: rt_base -> rt_dst. Spots apply in order (see retouch in develop.metal).
[numthreads(16, 16, 1)]
void retouch(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	GUARD(gid);
	if (any(gid >= ru.dst_size)) return;
	float4 b = rt_base[gid];
	float2 c = float2(gid) + float2(ru.anchor) + 0.5;
	float2 p = resample_warp(c, float3(0.0, 0.0, 0.0), 0.0);
	float long_edge = max(rtu.src_size.x, rtu.src_size.y);
	float3 col = b.rgb;
	for (uint i = 0; i < rtu.count; i++) {
		Spot_Gpu s = load_spot(rt_spots, i);
		bool red = s.src.w == 2.0;
		bool remove = s.src.w == 3.0;
		float R = s.geom.z * long_edge * (red ? s.red.x : 1.0);
		float2 center = s.geom.xy * rtu.src_size;
		float dist;
		int np = (int)s.path.x;
		// Pixels outside the box skip the spot.
		if (p.x < s.box.x || p.y < s.box.y || p.x > s.box.z || p.y > s.box.w) continue;
		if (np >= 2) {
			// Stroke: distance to the capsule chain.
			uint first = (uint)s.path.y;
			float d2 = 1e30;
			for (int j = 0; j < np - 1; j++) {
				float2 a = load_point(rt_pts, first + j) * rtu.src_size;
				float2 ab = load_point(rt_pts, first + j + 1) * rtu.src_size - a;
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
			col = lerp(col, float3(Y, Y, Y) * (1.0 - s.red.y), w * a);
		} else {
			float3 v = remove ? remove_fetch(p, s.box, s.fit0) : retouch_fetch(c, s.src.xy * rtu.src_size);
			if (s.src.w == 0.0) v += heal_correction((uint)i * RETOUCH_BAND * 2, (int)s.fit0.w, p, R);
			col = lerp(col, v, a);
		}
	}
	rt_dst[gid] = rh(float4(col, b.a));
}

// Proxy readback for the heal source search (develop/heal_search.blood): the
// ingested source at a smaller size, linear Rec.2020, one float4 per texel.
struct Proxy_Uniforms {
	uint2 size;
	float lod;
	uint  _pad;
};

Texture2D<float4> px_src : register(t32);
RWByteAddressBuffer px_out : register(u0);
cbuffer Proxy_CB : register(b1) { Proxy_Uniforms pu; };

[numthreads(16, 16, 1)]
void proxy_read(uint3 id : SV_DispatchThreadID) {
	if (any(id.xy >= pu.size)) return;
	float2 uv = (float2(id.xy) + 0.5) / float2(pu.size);
	float3 c = bilinear_lod(px_src, uv, pu.lod);
	px_out.Store4((id.y * pu.size.x + id.x) * 16, asuint(float4(c, 1.0)));
}

// Region readback for generative remove (develop/remove.blood): texels origin ..
// origin + size of the ingested source at mip 0, linear Rec.2020, one float4 per texel.
struct Region_Uniforms {
	uint2 origin;
	uint2 size;
	float2 src_size;
	float2 _pad;
};

Texture2D<float4> rg_src : register(t32);
RWByteAddressBuffer rg_out : register(u0);
cbuffer Region_CB : register(b1) { Region_Uniforms rgu; };

[numthreads(16, 16, 1)]
void region_read(uint3 id : SV_DispatchThreadID) {
	if (any(id.xy >= rgu.size)) return;
	float2 uv = (float2(id.xy + rgu.origin) + 0.5) / rgu.src_size;
	float3 c = bilinear_lod(rg_src, uv, 0.0);
	rg_out.Store4((id.y * rgu.size.x + id.x) * 16, asuint(float4(c, 1.0)));
}

// ---------------------------------------------------------------------------
// Guided filter building blocks. Guide textures hold (I, I*I, p, I*p) with
// I = log2 luminance. Self-guided filters use p = I.

Texture2D<float4> g_src : register(t32);
RWTexture2D<float4> g_dst : register(u33);

// Self-guided input (I, I*I) at half resolution: 2x2 box of the source.
[numthreads(16, 16, 1)]
void guide_pack(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	GUARD(gid);
	if (any(gid >= rw_dim(g_dst))) return;
	uint2 m = tex_dim(g_src) - 1;
	uint2 p = gid * 2;
	float4 acc = 0.0;
	for (uint j = 0; j < 2; j++) {
		for (uint i = 0; i < 2; i++) {
			float I = log_lum(g_src[min(p + uint2(i, j), m)].rgb);
			acc += float4(I, I * I, 0.0, 0.0);
		}
	}
	g_dst[gid] = acc * 0.25;
}

ByteAddressBuffer dp_air : register(t0);

// Proxy guide with the dark channel (min over a 7x7 patch of rgb / airlight) as p.
[numthreads(16, 16, 1)]
void dark_pack(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	GUARD(gid);
	int2 size = int2(tex_dim(g_src));
	if (any(int2(gid) >= size)) return;
	float3 inv_a = 1.0 / max(asfloat(dp_air.Load4(0)).rgb, float3(0.02, 0.02, 0.02));
	float d = 1e9;
	for (int dy = -3; dy <= 3; dy++) {
		for (int dx = -3; dx <= 3; dx++) {
			int2 q = clamp(int2(gid) + int2(dx, dy), int2(0, 0), size - 1);
			d = min(d, min3(g_src[uint2(q)].rgb * inv_a));
		}
	}
	d = saturate(d);
	float I = log_lum(g_src[gid].rgb);
	g_dst[gid] = float4(I, I * I, d, I * d);
}

[numthreads(16, 16, 1)]
void downsample(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	GUARD(gid);
	if (any(gid >= rw_dim(g_dst))) return;
	uint2 m = tex_dim(g_src) - 1;
	uint2 p = gid * 2;
	float4 a = g_src[min(p, m)] + g_src[min(p + uint2(1, 0), m)] +
	           g_src[min(p + uint2(0, 1), m)] + g_src[min(p + uint2(1, 1), m)];
	g_dst[gid] = a * 0.25;
}

struct Blur_Uniforms {
	int2  dir;
	int   radius;
	float inv_two_sigma2;
};
cbuffer Blur_CB : register(b0) { Blur_Uniforms bu; };

[numthreads(16, 16, 1)]
void blur(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	GUARD(gid);
	int2 size = int2(tex_dim(g_src));
	if (any(int2(gid) >= size)) return;
	float4 acc = 0.0;
	float wsum = 0.0;
	for (int i = -bu.radius; i <= bu.radius; i++) {
		int2 q = clamp(int2(gid) + bu.dir * i, int2(0, 0), size - 1);
		float w = exp(-float(i * i) * bu.inv_two_sigma2);
		acc += g_src[uint2(q)] * w;
		wsum += w;
	}
	g_dst[gid] = acc / wsum;
}

struct GF_Uniforms {
	float eps;
	uint  self_guided;
};
cbuffer GF_CB : register(b0) { GF_Uniforms gfu; };

[numthreads(16, 16, 1)]
void gf_coeffs(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	GUARD(gid);
	if (any(gid >= rw_dim(g_dst))) return;
	float4 v = g_src[gid];
	float mi = v.x, mii = v.y;
	float mp = gfu.self_guided ? v.x : v.z;
	float mip = gfu.self_guided ? v.y : v.w;
	float var = max(mii - mi * mi, 0.0);
	float a = (mip - mi * mp) / (var + gfu.eps);
	float b = mp - a * mi;
	g_dst[gid] = float4(a, b, 0.0, 0.0);
}

// Airlight estimate: color of the brightest dark channel pixel of a small mip.
RWByteAddressBuffer al_out : register(u0);
cbuffer Airlight_CB : register(b1) { uint al_lod; };
groupshared float al_best_d[256];
groupshared float4 al_best_c[256];

[numthreads(256, 1, 1)]
void airlight(uint lid : SV_GroupIndex) {
	uint w, h, levels;
	g_src.GetDimensions(al_lod, w, h, levels);
	float bd = -1.0;
	float4 bc = float4(1.0, 1.0, 1.0, 1.0);
	for (uint i = lid; i < w * h; i += 256) {
		float3 c = g_src.Load(int3(i % w, i / w, al_lod)).rgb;
		float d = min3(c);
		if (d > bd) {
			bd = d;
			bc = float4(c, 1.0);
		}
	}
	al_best_d[lid] = bd;
	al_best_c[lid] = bc;
	GroupMemoryBarrierWithGroupSync();
	for (uint s = 128; s > 0; s >>= 1) {
		if (lid < s && al_best_d[lid + s] > al_best_d[lid]) {
			al_best_d[lid] = al_best_d[lid + s];
			al_best_c[lid] = al_best_c[lid + s];
		}
		GroupMemoryBarrierWithGroupSync();
	}
	if (lid == 0) {
		float3 a = al_best_c[0].rgb;
		// Keep the airlight bright and not too saturated.
		float m = max(max3(a), 0.25);
		a = lerp(float3(m, m, m), max(a, 0.0), 0.6);
		al_out.Store4(0, asuint(float4(a, 1.0)));
	}
}

// ---------------------------------------------------------------------------
// Detail: noise reduction and sharpening on the canvas (linear light).

cbuffer Box_CB : register(b0) { uint box_factor; };

// Box downsample by an integer factor (color noise reduction input).
[numthreads(16, 16, 1)]
void box_down(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	GUARD(gid);
	if (any(gid >= rw_dim(g_dst))) return;
	uint2 m = tex_dim(g_src) - 1;
	float3 acc = 0.0;
	for (uint j = 0; j < box_factor; j++) {
		for (uint i = 0; i < box_factor; i++) {
			acc += max(g_src[min(gid * box_factor + uint2(i, j), m)].rgb, 0.0);
		}
	}
	g_dst[gid] = float4(acc / float(box_factor * box_factor), 1.0);
}

// Low resolution chroma, luminance weighted: rgb sum / Y sum over a 5x5 patch.
[numthreads(16, 16, 1)]
void chroma_low(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	GUARD(gid);
	if (any(gid >= rw_dim(g_dst))) return;
	int2 size = int2(tex_dim(g_src));
	float3 center = g_src[gid].rgb;
	float ic = log_lum(center);
	float3 acc = 0.0;
	float ysum = 0.0;
	for (int dy = -2; dy <= 2; dy++) {
		for (int dx = -2; dx <= 2; dx++) {
			int2 q = clamp(int2(gid) + int2(dx, dy), int2(0, 0), size - 1);
			float3 c = max(g_src[uint2(q)].rgb, 0.0);
			float y = dot(c, LUMA_2020);
			float di = log2(y + LOG_EPS) - ic;
			float w = exp(-float(dx * dx + dy * dy) / 4.5 - di * di * 2.0);
			acc += c * w;
			ysum += y * w;
		}
	}
	float3 chroma = ysum > 1e-7 ? acc / ysum : float3(1.0, 1.0, 1.0);
	g_dst[gid] = float4(chroma, ic);
}

struct Detail_Uniforms {
	float lum_amount;  // 0..1, 0 = off
	float lum_sigma;   // range sigma in stops
	float color_amount;
	uint  flags;       // 1 = luminance NR, 2 = color NR
	float2 lo_scale;   // canvas px -> chroma_lo px
	float2 _pad;
};
cbuffer Detail_CB : register(b0) { Detail_Uniforms dtu; };
Texture2D<float4> dt_chroma : register(t33);
RWTexture2D<float4> dt_dst : register(u34);

[numthreads(16, 16, 1)]
void detail(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	GUARD(gid);
	int2 size = int2(tex_dim(g_src));
	if (any(int2(gid) >= size)) return;
	float4 s = g_src[gid];
	float3 rgb = max(s.rgb, 0.0);
	float y = dot(rgb, LUMA_2020);
	float I = log2(y + LOG_EPS);

	if (dtu.flags & 1) {
		// Edge-aware 5x5 bilateral on log luminance.
		float inv_r = 1.0 / (2.0 * dtu.lum_sigma * dtu.lum_sigma);
		float acc = 0.0, wsum = 0.0;
		for (int dy = -2; dy <= 2; dy++) {
			for (int dx = -2; dx <= 2; dx++) {
				int2 q = clamp(int2(gid) + int2(dx, dy), int2(0, 0), size - 1);
				float iq = log_lum(g_src[uint2(q)].rgb);
				float d = iq - I;
				float w = exp(-float(dx * dx + dy * dy) / 4.5 - d * d * inv_r);
				acc += iq * w;
				wsum += w;
			}
		}
		float In = lerp(I, acc / wsum, dtu.lum_amount);
		float yn = max(exp2(In) - LOG_EPS, 0.0);
		rgb *= y > 1e-7 ? yn / y : 1.0;
		y = yn;
		I = In;
	}

	if (dtu.flags & 2) {
		// Joint bilateral upsampling of the low resolution chroma.
		float2 lp = (float2(gid) + 0.5) * dtu.lo_scale - 0.5;
		int2 l0 = int2(floor(lp));
		float2 f = lp - float2(l0);
		int2 lsize = int2(tex_dim(dt_chroma));
		float3 acc = 0.0;
		float wsum = 0.0;
		for (int j = 0; j <= 1; j++) {
			for (int i = 0; i <= 1; i++) {
				int2 q = clamp(l0 + int2(i, j), int2(0, 0), lsize - 1);
				float4 c = dt_chroma[uint2(q)];
				float wb = (i ? f.x : 1.0 - f.x) * (j ? f.y : 1.0 - f.y);
				float d = c.a - I;
				float w = wb * exp(-d * d * 4.0) + 1e-5;
				acc += c.rgb * w;
				wsum += w;
			}
		}
		float3 denoised = (acc / wsum) * y;
		rgb = lerp(rgb, denoised, dtu.color_amount);
	}
	dt_dst[gid] = float4(rgb, s.a);
}

// Film base and restore (develop.metal film_base, film_restore).
struct Film_Base_Uniforms {
	float2 lo_scale;
	float2 noise;
};
cbuffer Film_Base_CB : register(b0) { Film_Base_Uniforms fbu; };
Texture2D<float4> fb_src : register(t32);
Texture2D<float4> fb_chroma : register(t33);
RWTexture2D<float4> fb_dst : register(u34);

[numthreads(16, 16, 1)]
void film_base(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	GUARD(gid);
	int2 size = int2(tex_dim(fb_src));
	if (any(int2(gid) >= size)) return;
	float4 s = fb_src[gid];
	float3 rgb = max(s.rgb, 0.0);
	float y = dot(rgb, LUMA_2020);
	float var = fbu.noise.x * y + fbu.noise.y;
	float inv_r = 1.0 / (8.0 * var);
	float acc = 0.0, wsum = 0.0;
	for (int dy = -3; dy <= 3; dy++) {
		for (int dx = -3; dx <= 3; dx++) {
			int2 q = clamp(int2(gid) + int2(dx, dy), int2(0, 0), size - 1);
			float yq = dot(max(fb_src[uint2(q)].rgb, 0.0), LUMA_2020);
			float d = yq - y;
			float w = exp(-float(dx * dx + dy * dy) / 8.0 - d * d * inv_r);
			acc += yq * w;
			wsum += w;
		}
	}
	float yb = acc / wsum;
	float I = log2(yb + LOG_EPS);

	float2 lp = (float2(gid) + 0.5) * fbu.lo_scale - 0.5;
	int2 l0 = int2(floor(lp));
	float2 f = lp - float2(l0);
	int2 lsize = int2(tex_dim(fb_chroma));
	float3 cacc = 0.0;
	float cw = 0.0;
	for (int j = 0; j <= 1; j++) {
		for (int i = 0; i <= 1; i++) {
			int2 q = clamp(l0 + int2(i, j), int2(0, 0), lsize - 1);
			float4 c = fb_chroma[uint2(q)];
			float wb = (i ? f.x : 1.0 - f.x) * (j ? f.y : 1.0 - f.y);
			float d = c.a - I;
			float w = wb * exp(-d * d * 4.0) + 1e-5;
			cacc += c.rgb * w;
			cw += w;
		}
	}
	float3 cs = cacc / cw;
	float3 cf = y > 1e-7 ? rgb / y : cs;
	float rel = sqrt(var) / max(y, sqrt(fbu.noise.y) + 1e-6);
	float3 c = lerp(cf, cs, smoothstep(0.01, 0.04, rel));
	fb_dst[gid] = float4(c * yb, s.a);
}

struct Film_Restore_Uniforms {
	float floor_;
	float off_gain;
	float noise;
	float skin;
	float4 wb[3];
	float4 lms[3];
	float4 rgb[3];
	float4 skin_hue;
};
cbuffer Film_Restore_CB : register(b0) { Film_Restore_Uniforms fru; };
Texture2D<float4> fr_film : register(t32);
Texture2D<float4> fr_full : register(t33);
Texture2D<float4> fr_base : register(t34);
RWTexture2D<float4> fr_dst : register(u35);
Texture2D<float4> fr_person : register(t36);

// develop.metal restore_oklch / restore_skin.
float3 restore_oklch(float3 rgb) {
	float3 lms = max(float3(dot(fru.lms[0].xyz, rgb), dot(fru.lms[1].xyz, rgb), dot(fru.lms[2].xyz, rgb)), 0.0);
	lms = pow(lms, 1.0 / 3.0);
	float L = dot(lms, float3(0.2104542553, 0.7936177850, -0.0040720468));
	float a = dot(lms, float3(1.9779984951, -2.4285922050, 0.4505937099));
	float b = dot(lms, float3(0.0259040371, 0.7827717662, -0.8086757660));
	return float3(L, sqrt(a * a + b * b), atan2(b, a) * 57.29578);
}

float3 restore_skin(float3 o, float3 scene, float person) {
	float3 sc = restore_oklch(scene);
	float3 oc = restore_oklch(o);
	if (sc.x < 1e-3 || oc.x < 1e-3 || oc.y < 1e-4) return o;
	float rs = sc.y / sc.x;
	float w = smoothstep(15.0, 30.0, sc.z) * (1.0 - smoothstep(80.0, 95.0, sc.z));
	w *= fru.skin_hue.z > 0.0 ? 1.0 - smoothstep(0.22, 0.25, rs) :
	     (fru.skin_hue.x > 0.0 ? 1.0 - smoothstep(0.18, 0.25, rs) : 1.0 - smoothstep(0.2, 0.3, rs));
	w *= smoothstep(0.02, 0.05, rs);
	w *= person;
	float cap = rs * fru.skin * oc.x;
	if (fru.skin_hue.x > 0.0) {
		if (w <= 0.0) return o;
		float d = oc.z - sc.z;
		d -= 360.0 * floor((d + 180.0) / 360.0);
		float h = oc.z + w * (fru.skin_hue.x * tanh(d / fru.skin_hue.x) - d);
		float limited = min(oc.y, cap);
		if (fru.skin_hue.z > 0.0) {
			float knee = 0.8 * cap, span = max(cap - knee, 1e-6);
			limited = oc.y <= knee ? oc.y : knee + span * (1.0 - exp(-(oc.y - knee) / span));
		}
		float C = lerp(oc.y, limited, w);
		float a = C * cos(h * 0.017453293), b = C * sin(h * 0.017453293);
		float3 lms = float3(oc.x + 0.3963377774 * a + 0.2158037573 * b,
		                    oc.x - 0.1055613458 * a - 0.0638541728 * b,
		                    oc.x - 0.0894841775 * a - 1.2914855480 * b);
		lms = lms * lms * lms;
		return max(float3(dot(fru.rgb[0].xyz, lms), dot(fru.rgb[1].xyz, lms), dot(fru.rgb[2].xyz, lms)), 0.0);
	}
	if (w <= 0.0 || oc.y <= cap) return o;
	float k = lerp(1.0, cap / oc.y, w);
	float y = dot(o, float3(0.2627, 0.6780, 0.0593));
	return max(y + (o - y) * k, 0.0);
}

[numthreads(16, 16, 1)]
void film_restore(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	GUARD(gid);
	if (any(gid >= rw_dim(fr_dst))) return;
	float4 o = fr_film[gid];
	float3 f = max(fr_full[gid].rgb, 0.0);
	float3 b = max(fr_base[gid].rgb, 0.0);
	float3 r = o.rgb;
	if (fru.noise > 0.0) {
		float yo = dot(max(o.rgb, 0.0), LUMA_2020);
		float g = min(1.0, dot(b, LUMA_2020) * fru.off_gain / max(yo, 1e-6));
		r = o.rgb * (1.0 + g * ((f + fru.floor_) / (b + fru.floor_) - 1.0));
	}
	if (fru.skin > 0.0) {
		float3 sc = float3(dot(fru.wb[0].xyz, b), dot(fru.wb[1].xyz, b), dot(fru.wb[2].xyz, b));
		r = restore_skin(r, sc, fru.skin_hue.y > 0.0 ? fr_person[gid].r : 1.0);
	}
	fr_dst[gid] = float4(r, o.a);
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
cbuffer Sharpen_CB : register(b0) { Sharpen_Uniforms shu; };

#define SHARPEN_TG 16
#define SHARPEN_MAX_RADIUS 8
#define SHARPEN_TILE (SHARPEN_TG + 2 * SHARPEN_MAX_RADIUS)

groupshared float sh_tile[SHARPEN_TILE * SHARPEN_TILE];
groupshared float sh_hblur[SHARPEN_TILE * SHARPEN_TG];

// Unsharp mask on log luminance in one pass: the tile of log luminance and the
// horizontal blur live in threadgroup memory. Dispatch with 16x16 threadgroups.
[numthreads(16, 16, 1)]
void sharpen(uint3 gid3 : SV_DispatchThreadID, uint3 tid3 : SV_GroupThreadID, uint3 tg3 : SV_GroupID) {
	uint2 gid = gid3.xy, tid = tid3.xy, tg = tg3.xy;
	int2 size = int2(tex_dim(g_src));
	int r = shu.radius;
	int span = SHARPEN_TG + 2 * r;
	int2 base = int2(tg) * SHARPEN_TG - r;
	uint lid = tid.y * SHARPEN_TG + tid.x;
	for (int i = int(lid); i < span * span; i += SHARPEN_TG * SHARPEN_TG) {
		int2 q = clamp(base + int2(i % span, i / span), int2(0, 0), size - 1);
		sh_tile[i] = log_lum(g_src[uint2(q)].rgb);
	}
	GroupMemoryBarrierWithGroupSync();
	for (int row = int(tid.y); row < span; row += SHARPEN_TG) {
		float acc = 0.0, wsum = 0.0;
		for (int i = -r; i <= r; i++) {
			float w = exp(-float(i * i) * shu.inv_two_sigma2);
			acc += sh_tile[row * span + int(tid.x) + r + i] * w;
			wsum += w;
		}
		sh_hblur[row * SHARPEN_TG + tid.x] = acc / wsum;
	}
	GroupMemoryBarrierWithGroupSync();
	if (any(int2(gid) >= size)) return;
	float acc = 0.0, wsum = 0.0;
	for (int k = -r; k <= r; k++) {
		float w = exp(-float(k * k) * shu.inv_two_sigma2);
		acc += sh_hblur[(int(tid.y) + r + k) * SHARPEN_TG + tid.x] * w;
		wsum += w;
	}
	int c = (int(tid.y) + r) * span + int(tid.x) + r;
	float I = sh_tile[c];
	float d = I - acc / wsum;
	d = shu.limit * tanh(d / shu.limit);
	float mask = 1.0;
	if (shu.mask_hi > 0.0) {
		float gx = sh_tile[c + 1] - sh_tile[c - 1];
		float gy = sh_tile[c + span] - sh_tile[c - span];
		mask = smoothstep(shu.mask_lo, shu.mask_hi, 0.5 * length(float2(gx, gy)));
	}
	float4 s = g_src[gid];
	g_dst[gid] = float4(s.rgb * exp2(shu.amount * d * mask), s.a);
}

// ---------------------------------------------------------------------------
// Develop: all per-pixel adjustments, writes linear output (Display P3 for view).

#define F_DEHAZE   (1u << 0)
#define F_TEXTURE  (1u << 1)
#define F_CLARITY  (1u << 2)
#define F_TONE_LOC (1u << 3)
#define F_CURVES   (1u << 4)
#define F_COLOR    (1u << 5)
#define F_GRADE    (1u << 6)
#define F_VIGNETTE (1u << 7)
#define F_GRAIN    (1u << 8)
#define F_EXPORT   (1u << 9)
#define F_FILM     (1u << 10) // read the film result instead of scene edits + tone
#define F_EXPAND   (1u << 11) // film scene pass: display-referred source, reopen its compressed highlights
#define F_ANCHORED (1u << 12) // zoomed view: c2p, c2o, c2v map frame px; canvas px + anchor = frame px
#define F_CLIP     (1u << 13) // Windows: clipping overlay in the develop pass (no typed UAV loads for the histogram)
#define F_LENS_DISTORT  (1u << 14) // lens_c: radial distortion of the source
#define F_LENS_VIGNETTE (1u << 15) // lens_opt: optical vignette, before tone
#define F_DEFRINGE      (1u << 16) // def_p, def_g: purple and green chroma reduction
#define F_MASKS         (1u << 17) // mask_head, mask_adj, mask_ext: local adjustments (develop/mask.blood)
#define F_LOCAL_SHARP   (1u << 18) // local_sharp: local sharpness (develop/passes.blood encode_local)
#define F_LOCAL_NOISE   (1u << 19) // nr_full: local luminance noise reduction
#define F_SHADOW_TINT   (1u << 20) // calibration shadows tint (look_misc.x)
#define F_POINT         (1u << 21) // point color samples (point, point_info)
#define F_PROOF         (1u << 22) // soft proof table (proof.blood), before the output
#define F_CAMERA        (1u << 23) // camera profile tables (dcp_hsm, dcp_lt, dcp_info, t5)
#define F_SPOT_VIEW     (1u << 24) // retouch spots view: high-pass edges of the canvas (develop_t)
#define F_CUBE          (1u << 25) // creative LUT after the local colors (cube_*, t6)
#define F_CUBE_SCENE    (1u << 26) // camera LUT in the place of the base tone (cube_*, t6)
#define F_CUBE_ORDER    (1u << 27) // a creative LUT is set (any Amount): camera profile first
#define F_NODE          (1u << 28) // node pass of the graph: input texture (slot 6), key and mix in the kernel
#define F_GRADE_TOOLS   (1u << 29) // density, roll-off and color curves
#define F_FALSE_COLOR   (1u << 30) // Windows: false color in the develop pass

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
	float  texture_amount;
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
	uint4  node_key_mask[3]; // node pass: group bit mask of each key chain entry, outer to inner (an array of uint has 16 bytes per entry in a cbuffer)
	uint4  node_key_inv[3];  // node pass: invert flag of each key chain entry
	uint   node_keys;       // node pass: key chain entries (0 = key 1)
	float  node_amount;     // node pass: grade amount 0..100
	uint   node_mode;       // 0 off, 1 mix with input image, 2 graded color + key in alpha
	uint   node_src;        // 0 color from canvas, 1 color from input texture (slot 6)
	uint   node_last;       // 1 last pass (output transform and tail), 0 intermediate image
	uint   _node_pad0, _node_pad1, _node_pad2;
	float  pivot_stops;     // user contrast pivot, stops around middle gray
	float  density;         // Density slider / 100
	float  rolloff_hi;      // highlight roll-off, 0..1
	float  rolloff_lo;      // shadow roll-off, 0..1
	float4 srgb_from_rgb[3]; // Rec.2020 -> linear sRGB
	float4 rgb_from_srgb[3]; // linear sRGB -> Rec.2020
};

cbuffer Develop_CB : register(b0) { Develop_Uniforms u; };

Texture2D<float4> d_src : register(t32);
Texture2D<float4> ab_local : register(t33);
Texture2D<float4> ab_clarity : register(t34);
Texture2D<float4> ab_dehaze : register(t35);
Texture2D<float4> ab_texture : register(t36);
RWTexture2D<float4> d_dst : register(u37);
Texture2D<float4> local_mean : register(t38); // develop_scene
Texture2D<float4> film_in : register(t38);    // develop
Texture2D<float4> brush_tex : register(t39);  // brush atlas, R8 (develop/brush.blood)
Texture2D<float4> ls_tex : register(t40);     // local sharpness: detail sharpened at amount 1
Texture2D<float4> nrf_tex : register(t41);    // local noise: luminance noise reduction, full strength
Texture2D<float4> lens_depth : register(t42);  // lens blur depth map, R8 (develop/depth.blood)
Texture2D<float4> node_film_in : register(t43); // node pass: film result while slot 6 holds the node input image
ByteAddressBuffer air : register(t1);
ByteAddressBuffer lut : register(t2);
ByteAddressBuffer proof_lut : register(t4); // soft proof table (develop/proof.blood), 33^3 float4
ByteAddressBuffer dcp_tab : register(t5); // camera profile tables (develop/camera.blood)
ByteAddressBuffer cube_tab : register(t6); // creative LUT (develop/cube.blood), packed RGB f32
ByteAddressBuffer mask_ext : register(t3); // component records, 11 float4 each (develop/mask.blood)

float3 air_rgb() { return asfloat(air.Load4(0)).rgb; }

float shoulder(float x) {
	if (u.tone_mode == 0 || x <= u.tone_k) return x;
	float u01 = (x - u.tone_k) / (u.tone_w - u.tone_k);
	if (u01 >= 1.0) return u.tone_t;
	float h = u.tone_mode == 1 ? 1.0 - pow(abs(1.0 - u01), u.tone_p)
	                           : u01 * u.tone_p + (1.0 - u.tone_p) * u01 * u01;
	return u.tone_k + (u.tone_t - u.tone_k) * h;
}

// Scalar display tone function on linear values: shoulder, blacks, contrast.
float tone(float x) {
	x = shoulder(max(x, 0.0));
	if (u.blacks == 0.0 && u.contrast_gamma == 1.0) return x;
	float t = u.tone_t;
	float v = pow(abs(x / t), 1.0 / 2.2);
	if (u.blacks != 0.0) {
		// Endpoint move of the darkest tones in perceptual space.
		float w = saturate(1.0 - v / 0.45);
		v = max(v + u.blacks * w * w, 0.0);
	}
	if (u.contrast_gamma != 1.0 && v < 1.0) {
		float p = u.contrast_pivot;
		v = v < p ? p * pow(abs(v / p), u.contrast_gamma)
		          : 1.0 - (1.0 - p) * pow(abs((1.0 - v) / (1.0 - p)), u.contrast_gamma);
	}
	return pow(abs(v), 2.2) * t;
}

// Display tone position (0..1 perceptual) of a scene luminance, for tonal weights.
float tone_position(float y) {
	return pow(saturate(shoulder(y) / u.tone_t), 1.0 / 2.2);
}

float4 sample_bspline(Texture2D<float4> t, float2 uv) {
	float2 size = float2(tex_dim(t));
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
	return g0.y * (g0.x * t.SampleLevel(smp, h0, 0) + g1.x * t.SampleLevel(smp, float2(h1.x, h0.y), 0)) +
	       g1.y * (g0.x * t.SampleLevel(smp, float2(h0.x, h1.y), 0) + g1.x * t.SampleLevel(smp, h1, 0));
}

// sample_bspline with q in texel units (texel k covers [k, k + 1)) and exact
// float weights from texel reads: unlike the sampler, the result does not
// depend on the texture size, so regions of any size agree (F_ANCHORED).
float4 sample_bspline_px(Texture2D<float4> t, float2 q) {
	float2 p = q - 0.5;
	float2 i = floor(p);
	float2 f = p - i;
	float2 f2 = f * f, f3 = f2 * f;
	float wx[4] = {(1.0 - 3.0 * f.x + 3.0 * f2.x - f3.x) / 6.0, (4.0 - 6.0 * f2.x + 3.0 * f3.x) / 6.0,
	               (1.0 + 3.0 * f.x + 3.0 * f2.x - 3.0 * f3.x) / 6.0, f3.x / 6.0};
	float wy[4] = {(1.0 - 3.0 * f.y + 3.0 * f2.y - f3.y) / 6.0, (4.0 - 6.0 * f2.y + 3.0 * f3.y) / 6.0,
	               (1.0 + 3.0 * f.y + 3.0 * f2.y - 3.0 * f3.y) / 6.0, f3.y / 6.0};
	int2 m = int2(tex_dim(t)) - 1;
	int2 b = int2(i) - 1;
	float4 acc = 0.0;
	[unroll] for (int y = 0; y < 4; y++) {
		float4 row = 0.0;
		int yy = clamp(b.y + y, 0, m.y);
		[unroll] for (int x = 0; x < 4; x++) row += t[uint2(clamp(b.x + x, 0, m.x), yy)] * wx[x];
		acc += row * wy[y];
	}
	return acc;
}

float cbrt_s(float x) { return sign(x) * pow(abs(x), 1.0 / 3.0); }

float3 to_oklab(float3 rgb) {
	float3 lms = mul3(u.lms_from_rgb[0], u.lms_from_rgb[1], u.lms_from_rgb[2], rgb);
	lms = float3(cbrt_s(lms.x), cbrt_s(lms.y), cbrt_s(lms.z));
	return float3(0.2104542553 * lms.x + 0.7936177850 * lms.y - 0.0040720468 * lms.z,
	              1.9779984951 * lms.x - 2.4285922050 * lms.y + 0.4505937099 * lms.z,
	              0.0259040371 * lms.x + 0.7827717662 * lms.y - 0.8086757660 * lms.z);
}

// Density: subtractive saturation on the sRGB encoded display color, see develop.metal.
float3 grade_density(float3 rgb) {
	if (u.density == 0.0) return rgb;
	float t = max(u.tone_t, 1e-6);
	float3 v = srgb_encode3(max(mul3(u.srgb_from_rgb[0], u.srgb_from_rgb[1], u.srgb_from_rgb[2], rgb / t), 0.0));
	float V = max3(v), m = min3(v);
	if (V <= 1.0e-6 || V <= m) return rgb;
	float S = (V - m) / V;
	float k = exp2(u.density * 1.5);
	float S1 = S * k;
	if (k > 1.0) S1 = S1 / (1.0 + (k - 1.0) * S);
	float3 dir = (v - m) / (V - m);
	float3 d = V * (1.0 - S1 * (1.0 - dir));
	float fade = smoothstep(0.0, 0.05, to_oklab(rgb).x);
	return fade > 0.0 ? lerp(rgb, mul3(u.rgb_from_srgb[0], u.rgb_from_srgb[1], u.rgb_from_srgb[2], srgb_decode3(d)) * t, fade) : rgb;
}

float3 from_oklab(float3 lab) {
	float3 lms = float3(lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z,
	                    lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z,
	                    lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z);
	return mul3(u.rgb_from_lms[0], u.rgb_from_lms[1], u.rgb_from_lms[2], lms * lms * lms);
}

float lut_at(uint i, uint ch) { return asfloat(lut.Load(i * 16 + ch * 4)); }

// Camera profile tables (camera.blood). HSV of a color and back, linear light.
float3 rgb_to_hsv(float3 c) {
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

float3 hsv_to_rgb(float3 c) {
	float3 p = abs(frac(float3(c.x, c.x, c.x) + float3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0;
	return c.z * lerp(float3(1.0, 1.0, 1.0), saturate(p), c.y);
}

float dcp_at(uint i) { return asfloat(dcp_tab.Load(i * 4)); }

// Entry of a table at float offset off: hue shift (degrees), saturation scale,
// value scale, interpolated trilinearly at hsv (hue wraps; dims: hue, sat, value).
float3 camera_entry(uint off, float3 dims, float3 hsv) {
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
		acc += float3(dcp_at(e), dcp_at(e + 1), dcp_at(e + 2)) * w;
	}
	return acc;
}

// Camera profile: the HueSatMap, then the LookTable, at the HSV of the pixel;
// mixed with the input by the profile amount.
float3 camera_tables(float3 rgb) {
	float3 hsv = rgb_to_hsv(max(rgb, 0.0));
	if (hsv.z <= 1e-6) return rgb;
	float3 o = hsv;
	float a = u.dcp_info.x; // amount scales each entry: hue shift times a, scales to the power a
	if (u.dcp_hsm.x > 0.0) {
		float3 e = camera_entry(uint(u.dcp_info.y), u.dcp_hsm.xyz, o);
		o = float3(frac(o.x + a * e.x / 360.0), saturate(o.y * pow(max(e.y, 0.0), a)), o.z * pow(max(e.z, 0.0), a));
	}
	if (u.dcp_lt.x > 0.0) {
		float3 e = camera_entry(uint(u.dcp_info.z), u.dcp_lt.xyz, o);
		o = float3(frac(o.x + a * e.x / 360.0), saturate(o.y * pow(max(e.y, 0.0), a)), o.z * pow(max(e.z, 0.0), a));
	}
	return max(hsv_to_rgb(o), 0.0);
}

// Point Color weight of sample i at the OkLab color lab of the pixel's source
// color: hue, chroma and lightness windows (widths from the range sliders) with
// soft edges of variance.
float point_weight(float3 lab, uint i) {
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
	wh = lerp(1.0, wh, smoothstep(0.0, 0.03, dc)); // grey samples have no hue window
	float wc = 1.0 - smoothstep(wc_w * (1.0 - e), wc_w * (1.0 + e), abs(length(lab.yz) - dc));
	float wl = 1.0 - smoothstep(wl_w * (1.0 - e), wl_w * (1.0 + e), abs(lab.x - c.x));
	return wh * wc * wl;
}

// Point Color: the shifts of every sample in OkLab, weighted by its range. With
// a visualized sample, the pixels outside its range turn grey.
float3 point_colors(float3 rgb, float3 src) {
	float3 lab_src = to_oklab(src);
	uint n = uint(u.point_info.x + 0.5);
	uint vis = uint(u.point_info.y + 0.5);
	if (vis > 0u && vis <= n) {
		float w = point_weight(lab_src, vis - 1u);
		float g = dot(rgb, LUMA_2020);
		return lerp(float3(g, g, g), rgb, w);
	}
	float3 lab = to_oklab(rgb);
	for (uint i = 0; i < n; i++) {
		float w = point_weight(lab_src, i);
		if (w <= 0.0) continue;
		float4 sh = u.pc_rec[3 * i + 1];
		float h = atan2(lab.z, lab.y) + w * sh.x * 0.5235988; // +-30 degrees at +-100
		float C = length(lab.yz) * max(1.0 + w * sh.y, 0.0);
		lab.x += w * sh.z * 0.2;
		lab.yz = C * float2(cos(h), sin(h));
	}
	return max(from_oklab(lab), 0.0);
}

// Vignette radius of a crop-space point: roundness below 0 squares the shape
// (superellipse, exponent 2 .. 6), above 0 blends toward a circle in image px.
float vig_radius(float2 q) {
	float r = u.look_misc.y;
	if (r > 0.0) return lerp(length(q), length(q * u.vig_aspect.xy), r);
	if (r < 0.0) {
		float n = 2.0 - 4.0 * r;
		return pow(pow(abs(q.x), n) + pow(abs(q.y), n), 1.0 / n);
	}
	return length(q);
}

// Local curve of mask group g (develop/mask.blood MASK_CURVE_BASE): 256 samples, 4 per float4.
static const uint MASK_CURVE_BASE = 16u * 6u * 11u;
float mask_curve_at(uint g, uint i) {
	return asfloat(mask_ext.Load((MASK_CURVE_BASE + g * 64u) * 16u + i * 4u));
}
float mask_curve(uint g, float v) {
	float x = saturate(v) * 255.0;
	uint i = min(uint(x), 254u);
	return lerp(mask_curve_at(g, i), mask_curve_at(g, i + 1u), x - float(i)) + max(v - 1.0, 0.0);
}

float curve_lookup(float v, uint ch) {
	float x = saturate(v) * 4095.0;
	uint i = min(uint(x), 4094u);
	float f = x - float(i);
	float r = lerp(lut_at(i, ch), lut_at(i + 1, ch), f);
	return r + max(v - 1.0, 0.0);
}

// Color curve k (HueHue, HueSat, HueLum, LumSat, SatSat), 256 entries after the tone tables.
float color_curve(uint k, float v) {
	float x = saturate(v) * 255.0;
	uint i = min(uint(x), 254u);
	uint b = 4096u + k * 64u;
	float a = lut_at(b + (i >> 2), i & 3u);
	float c = lut_at(b + ((i + 1u) >> 2), (i + 1u) & 3u);
	return lerp(a, c, x - float(i));
}

// Creative LUT (develop/cube.blood): packed RGB f32, the 1D table first, then the 3D table.
float3 cube_at(uint i) { return asfloat(cube_tab.Load3(i * 12)); }

// Linear to code value. Display curves continue oddly below 0 (the part
// outside the domain goes to the residual in cube_apply).
float cube_oetf(float x, uint c) {
	float a = abs(x);
	if (c == 0u) {
		float y = a <= 0.0031308 ? a * 12.92 : 1.055 * pow(a, 1.0 / 2.4) - 0.055;
		return x < 0.0 ? -y : y;
	}
	if (c == 1u) {
		float y = pow(a, 1.0 / 2.4);
		return x < 0.0 ? -y : y;
	}
	if (c == 2u) {
		if (x > 0.010591) return 0.247190 * log10(5.555556 * x + 0.052272) + 0.385537;
		return 5.367655 * x + 0.092809;
	}
	if (c == 3u) {
		if (x >= 0.01125) return (420.0 + log10((x + 0.01) / 0.19) * 261.5) / 1023.0;
		return (x * (171.2102946929 - 95.0) / 0.01125 + 95.0) / 1023.0;
	}
	if (c == 4u) {
		if (x >= 0.01) return 0.241514 * log10(x + 0.00873) + 0.598206;
		return 5.6 * x + 0.125;
	}
	if (c == 5u) {
		float k = x / 0.9; // Canon Log 3 takes reflectance / 0.9
		if (k < -0.014) return -0.36726845 * log10(1.0 - k * 14.98325) + 0.12783901;
		if (k <= 0.014) return 1.9754798 * k + 0.12512219;
		return 0.36726845 * log10(k * 14.98325 + 1.0) + 0.12240537;
	}
	if (c == 6u) {
		if (x >= 0.00089) return 0.344676 * log10(0.555556 * x + 0.009468) + 0.790453;
		return 8.735631 * x + 0.092864;
	}
	if (x < 0.018) return 4.5 * x;
	return 1.099 * pow(abs(x), 0.45) - 0.099;
}

// Code value to linear, display curves only (0 sRGB, 1 gamma 2.4).
float cube_eotf(float x, uint c) {
	float a = abs(x);
	float y = c == 0u ? (a <= 0.04045 ? a / 12.92 : pow((a + 0.055) / 1.055, 2.4)) : pow(a, 2.4);
	return x < 0.0 ? -y : y;
}

// The tables at code value x (clamped to the first domain): linear 1D, tetrahedral 3D.
float3 cube_table(float3 x) {
	uint n1 = uint(u.cube_d1.w), n3 = uint(u.cube_d3.w);
	float3 v = x;
	if (n1 > 0u) {
		float3 p1 = clamp((v - u.cube_d1.xyz) * u.cube_k1.xyz, 0.0, float(n1 - 1u));
		uint3 i1 = min(uint3(p1), uint3(n1 - 2u, n1 - 2u, n1 - 2u));
		float3 f1 = p1 - float3(i1);
		v = float3(lerp(cube_at(i1.x).x, cube_at(i1.x + 1u).x, f1.x), lerp(cube_at(i1.y).y, cube_at(i1.y + 1u).y, f1.y), lerp(cube_at(i1.z).z, cube_at(i1.z + 1u).z, f1.z));
	}
	if (n3 == 0u) return v;
	float3 p = clamp((v - u.cube_d3.xyz) * u.cube_k3.xyz, 0.0, float(n3 - 1u));
	uint3 i = min(uint3(p), uint3(n3 - 2u, n3 - 2u, n3 - 2u));
	float3 f = p - float3(i);
	uint dy = n3, dz = n3 * n3;
	uint b = n1 + i.z * dz + i.y * dy + i.x;
	float3 c000 = cube_at(b), c111 = cube_at(b + 1u + dy + dz);
	// One tetrahedron of the six around the main diagonal: 4 reads, exact float weights,
	// the same math in every region (F_ANCHORED) and on both systems.
	if (f.x >= f.y) {
		if (f.y >= f.z) return (1.0 - f.x) * c000 + (f.x - f.y) * cube_at(b + 1u) + (f.y - f.z) * cube_at(b + 1u + dy) + f.z * c111;
		if (f.x >= f.z) return (1.0 - f.x) * c000 + (f.x - f.z) * cube_at(b + 1u) + (f.z - f.y) * cube_at(b + 1u + dz) + f.y * c111;
		return (1.0 - f.z) * c000 + (f.z - f.x) * cube_at(b + dz) + (f.x - f.y) * cube_at(b + 1u + dz) + f.y * c111;
	}
	if (f.x >= f.z) return (1.0 - f.y) * c000 + (f.y - f.x) * cube_at(b + dy) + (f.x - f.z) * cube_at(b + 1u + dy) + f.z * c111;
	if (f.y >= f.z) return (1.0 - f.y) * c000 + (f.y - f.z) * cube_at(b + dy) + (f.z - f.x) * cube_at(b + dy + dz) + f.x * c111;
	return (1.0 - f.z) * c000 + (f.z - f.y) * cube_at(b + dz) + (f.y - f.x) * cube_at(b + dy + dz) + f.x * c111;
}

// Linear Rec.2020 through the LUT. 1.0 = SDR white, as for the tone curves (no tone_t).
// Amount mixes in code values: half the amount is half the look, no gray fade.
float3 cube_apply(float3 rgb) {
	uint cc = uint(u.cube_hi.w), ci = cc & 15u, co = cc >> 4u;
	float a = u.cube_lo.w;
	float3 l = mul3(u.cube_in[0], u.cube_in[1], u.cube_in[2], rgb);
	float3 e = float3(cube_oetf(l.x, ci), cube_oetf(l.y, ci), cube_oetf(l.z, ci));
	float3 x = clamp(e, u.cube_lo.xyz, u.cube_hi.xyz);
	float3 o = cube_table(x);
	if (a < 1.0) o = lerp(x, o, a);
	// Display input: a table that moves this color by under 1/10 of a 16 bit code leaves it
	// bit for bit, so float rounding cannot carry it over a half float step of the canvas.
	// Outside the domain this needs a residual of I (cube_res[0].w).
	if (ci <= 1u && all(abs(o - x) < 1.5e-6) && (all(x == e) || u.cube_res[0].w > 0.5)) return rgb;
	float3 q = float3(cube_eotf(o.x, co), cube_eotf(o.y, co), cube_eotf(o.z, co));
	if (ci <= 1u && any(x != e)) {
		// The part outside the domain, in linear light. An identity LUT adds it back whole.
		float3 r = l - float3(cube_eotf(x.x, ci), cube_eotf(x.y, ci), cube_eotf(x.z, ci));
		q += lerp(r, mul3(u.cube_res[0], u.cube_res[1], u.cube_res[2], r), a);
	}
	return max(mul3(u.cube_out[0], u.cube_out[1], u.cube_out[2], q), 0.0);
}

// Scene stage: Basic tone sliders as scene gains, the math of develop_scene.
float3 cube_scene_gains(float3 rgb) {
	float y = dot(rgb, LUMA_2020);
	float gamma = u.cube_scene.x, blacks = u.cube_scene.y, whites = u.cube_scene.z;
	if (y <= 1e-9 || (gamma == 1.0 && blacks == 0.0 && whites == 0.0)) return rgb;
	float ly = log2(y / 0.18);
	float g = (gamma - 1.0) * (ly - u.pivot_stops) + whites * smoothstep(0.5, 2.5, ly) + blacks * (1.0 - smoothstep(-6.0, -2.0, ly));
	return rgb * exp2(g);
}

float band_value(float4 arr[2], uint i) { return arr[i >> 2][i & 3]; }

uint hash_u(uint x) {
	x ^= x >> 16; x *= 0x7feb352du;
	x ^= x >> 15; x *= 0x846ca68bu;
	x ^= x >> 16;
	return x;
}

float2 grad2(int2 p) {
	uint h = hash_u(uint(p.x) * 1597334677u ^ hash_u(uint(p.y) * 3812015801u));
	float a = float(h) * (6.2831853 / 4294967296.0);
	return float2(cos(a), sin(a));
}

float gradient_noise(float2 x) {
	float2 i = floor(x);
	float2 f = x - i;
	float2 w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
	int2 ii = int2(i);
	float a = dot(grad2(ii), f);
	float b = dot(grad2(ii + int2(1, 0)), f - float2(1, 0));
	float c = dot(grad2(ii + int2(0, 1)), f - float2(0, 1));
	float d = dot(grad2(ii + int2(1, 1)), f - float2(1, 1));
	return lerp(lerp(a, b, w.x), lerp(c, d, w.x), w.y);
}

// Local adjustments (develop/mask.blood): the 18 values of the mask groups at
// content px q, each group weighted by its mask. Value i is v[i / 4][i % 4]
// (LOCAL_* order: 0 temperature, 1 tint, 2 exposure, 3 contrast, 4 highlights,
// 5 shadows, 6 whites, 7 blacks, 8 texture, 9 clarity, 10 dehaze, 11 hue,
// 12 saturation, 13 sharpness, 14 noise, 15 color hue, 16 color amount, 17 grain).
struct Local_Vals {
	float4 v[5];
};

float lv(Local_Vals l, uint i) { return l.v[i >> 2][i & 3]; }

// Mask record i (float4 units, develop/mask.blood MASK_SLOT).
float4 mask_rec(uint i) { return asfloat(mask_ext.Load4(i * 16)); }

// Weight of the components of group g at content px q (combined by op).
// sc: scene colour of the pixel (linear Rec.2020, before the edits) for the range kinds.
float mask_group_weight(float2 q, float3 sc, uint g, uint only) {
	uint n = uint(u.mask_head[g].x);
	float m = 0.0;
	bool first = true; // the first component seen starts m (with only, that is not k == 0)
	for (uint k = 0; k < n; k++) {
		if (only != 0u && k + 1u != only) continue; // masking tool: one component (overlay)
		uint i = (g * 6 + k) * 11;
		float4 geom = mask_rec(i), shape = mask_rec(i + 1);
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
			float4 r = mask_rec(i + 2);
			float v = srgb_encode(saturate(dot(sc, LUMA_2020)));
			float w = max(r.z * 0.5, 1e-3);
			c = smoothstep(r.x - w, r.x + w, v) * (1.0 - smoothstep(r.y - w, r.y + w, v));
		} else if (kind == 3u) {
			// Closest color sample in Oklab; the tolerance is the distance of zero weight.
			float4 r = mask_rec(i + 2);
			float3 lab = to_oklab(sc);
			float dmin = 1e3;
			for (uint j = 0; j < uint(r.y + 0.5); j++) dmin = min(dmin, length(lab - mask_rec(i + 6 + j).xyz));
			c = 1.0 - smoothstep(0.0, max(r.x * 0.3, 1e-3), dmin);
		} else {
			// Brush: the atlas value at the uv of this content px (develop/brush.blood).
			float4 r0 = mask_rec(i + 3), r1 = mask_rec(i + 4), rect = mask_rec(i + 5);
			float2 uv = float2(dot(r0.xy, q) + r0.z, dot(r1.xy, q) + r1.z);
			float2 n = (uv - rect.xy) / rect.zw;
			c = 0.0;
			if (all(n >= 0.0) && all(n <= 1.0)) {
				float2 texel = float2(r0.w, r1.w);
				c = brush_tex.SampleLevel(smp, clamp(uv, rect.xy + 0.5 * texel, rect.xy + rect.zw - 0.5 * texel), 0).r;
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
float node_key(float2 qo, float3 sc) {
	uint n = min(u.node_keys, 12u);
	if (n == 0u) return 1.0;
	float own[12];
	for (uint e = 0; e < n; e++) {
		uint bits = u.node_key_mask[e >> 2][e & 3];
		float prod = 1.0;
		bool any = false;
		for (uint g = 0; g < 16; g++) {
			if (((bits >> g) & 1u) == 0u || u.mask_head[g].x < 0.5) continue;
			float w = mask_group_weight(qo, sc, g, 0u) * u.mask_head[g].y;
			prod *= 1.0 - w;
			any = true;
		}
		own[e] = any ? 1.0 - prod : 1.0;
	}
	float k = own[n - 1u];
	for (int e = int(n) - 2; e >= 0; e--) {
		float c = u.node_key_inv[e >> 2][e & 3] != 0u ? 1.0 - k : k;
		k = own[e] * c;
	}
	return k;
}

// Local sharpness and noise at canvas px cp, on the scene colour sc (the detail
// output). Noise mixes toward the full-strength reduction; sharpness raises the
// ratio of ls_tex to the detail output to the local amount (sharpen is a
// multiplier exp2(d) per pixel, so the ratio is exp2(d) and the power scales d).
float3 local_detail(float3 sc, int2 cp, Local_Vals L) {
	float es = (u.flags & F_LOCAL_SHARP) ? clamp(lv(L, 13), -100.0, 100.0) * 0.01 : 0.0;
	float en = (u.flags & F_LOCAL_NOISE) ? saturate(lv(L, 14) * 0.01) : 0.0;
	if (es == 0.0 && en == 0.0) return sc;
	float3 o = sc;
	if (en > 0.0) o = lerp(sc, max(nrf_tex.Load(int3(cp, 0)).rgb, 0.0), en);
	if (es != 0.0) {
		float k = (ls_tex.Load(int3(cp, 0)).g + 1e-6) / (sc.g + 1e-6);
		o *= pow(max(k, 1e-4), es);
	}
	return o;
}

Local_Vals local_values(float2 q, float3 sc) {
	Local_Vals res;
	for (uint j = 0; j < 5; j++) res.v[j] = 0.0;
	if (!(u.flags & F_MASKS)) return res;
	for (uint g = 0; g < 16; g++) {
		if (u.mask_head[g].x < 0.5) continue;
		float m = mask_group_weight(q, sc, g, 0u) * u.mask_head[g].y; // y: group amount 0..1
		for (uint j = 0; j < 5; j++) res.v[j] += m * u.mask_adj[g * 5 + j];
	}
	return res;
}

// Local hue, saturation and color tint in OkLab, after the tone map.
float3 local_color(float3 rgb, Local_Vals L) {
	float hl = lv(L, 11), sl = lv(L, 12), ca = lv(L, 16);
	if (hl == 0.0 && sl == 0.0 && ca == 0.0) return rgb;
	float3 lab = to_oklab(rgb);
	float C = length(lab.yz);
	float h = atan2(lab.z, lab.y) + hl * 0.01 * 0.5235988; // +-30 degrees at +-100
	C *= max(1.0 + sl * 0.01, 0.0);
	lab.yz = C * float2(cos(h), sin(h));
	if (ca > 0.0) {
		float target = lv(L, 15) * 0.0174533;
		float2 dir = max(C, 0.06) * float2(cos(target), sin(target));
		lab.yz = lerp(lab.yz, dir, ca * 0.005);
	}
	return max(from_oklab(lab), 0.0);
}

// Scene-referred edits: white balance, exposure, dehaze and local tone.
// c: canvas px (texture base); qo: content px (masks); A: anchored region, texture in texel units.
float3 scene_edits(bool A, float3 rgb0, float2 c, float2 qo, float2 puv, float i0, Local_Vals L) {
	float3 rgb = mul3(u.wb[0], u.wb[1], u.wb[2], rgb0);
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
		float2 ab = sample_bspline(ab_dehaze, puv).xy;
		float dark = saturate(ab.x * i0 + ab.y);
		float3 a = mul3(u.wb[0], u.wb[1], u.wb[2], air_rgb());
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
			rgb = lerp(rgb, a, k);
		}
	}

	// Local tone in log2 luminance.
	if (u.flags & (F_TEXTURE | F_CLARITY | F_TONE_LOC)) {
		float y = dot(rgb, LUMA_2020);
		float di = 0.0;
		if (u.flags & F_TEXTURE) {
			float2 ab = A ? sample_bspline_px(ab_texture, c * u.tex_uv.xy).xy : sample_bspline(ab_texture, c * u.tex_uv.xy).xy;
			float band = i0 - (ab.x * i0 + ab.y);
			float w = smoothstep(-11.0, -7.0, i0); // spare the noise floor
			di += (u.texture_amount + lv(L, 8) * 0.009) * band * w;
		}
		if (u.flags & F_CLARITY) {
			float2 ab = sample_bspline(ab_clarity, puv).xy;
			float base = ab.x * i0 + ab.y;
			// Node pass: the photo's local base scaled to the node input (y_in / canvas luminance),
			// which is base + log_gain for a Source pass and the display input scale for a JPEG.
			float pos = node_pass ? base + log2(y_in + LOG_EPS) - i0 : base + u.log_gain;
			float v = tone_position(exp2(pos));
			float w = smoothstep(0.0, 0.3, v) * (1.0 - smoothstep(0.7, 1.0, v));
			di += (u.clarity + lv(L, 9) * 0.0065) * (i0 - base) * w;
		}
		if (u.flags & F_TONE_LOC) {
			float2 ab = sample_bspline(ab_local, puv).xy;
			float base = ab.x * i0 + ab.y;
			// Node pass: tone position from the node input luminance, not base + log_gain of the scene.
			float pos = node_pass ? base + log2(y_in + LOG_EPS) - i0 : base + u.log_gain;
			float b = lerp(pos, log2(y + LOG_EPS), 0.3);
			float v = tone_position(exp2(b));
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
float mask_part(float t, float strength, float mx) {
	float r = t <= 0.0 ? 0.0 : (t < 0.5 ? t * t : t - 0.25);
	float v = strength * r / mx;
	return mx * v / sqrt(sqrt(1.0 + v * v * v * v));
}

// Windows: fxc tanh is (e^x - e^-x) / (e^x + e^-x), NaN for large |x|
// (Metal precise::tanh is not).
float tanh_s(float x) {
	float e = exp(-2.0 * abs(x));
	return sign(x) * (1.0 - e) / (1.0 + e);
}

// Film mode: the scene part of the pipeline for every canvas pixel, with the
// basic tone sliders as scene-referred luminance gains (the film is the tone map).
// Oriented px of a canvas px (frame px when anchored): projective map, then the lens model.
float2 lens_src(float2 cf) {
	float3 h = float3(cf, 1.0);
	float2 q = float2(dot(u.c2o[0].xyz, h), dot(u.c2o[1].xyz, h)) / dot(u.c2o[2].xyz, h);
	if (u.flags & F_LENS_DISTORT) {
		float2 d = q - u.lens_c.xy;
		float s = length(d) * u.lens_opt.z;
		float s2 = s * s;
		q = u.lens_c.xy + d * ((1.0 + s2 * (u.lens_c.z + s2 * u.lens_c.w)) * lens_profile(s, u.lens_pd));
	}
	return q;
}

// Fringe weight of an OkLab hue (radians) in a window with a soft edge of 0.25 rad.
float fringe_weight(float h, float4 w) {
	return w.z * smoothstep(w.x - 0.25, w.x, h) * (1.0 - smoothstep(w.y, w.y + 0.25, h));
}

// Optical vignette and defringe on scene light (linear Rec.2020), before tone.
float3 lens_color(float3 rgb, float2 qo) {
	if (u.flags & F_LENS_VIGNETTE) {
		// Radius on the source (oriented px); the falloff starts at midpoint 0.2 .. 1.0 of the half diagonal.
		float r = length(qo - u.lens_c.xy) * u.lens_opt.z;
		float m0 = 0.2 + 0.8 * u.lens_opt.y;
		rgb *= exp2(u.lens_opt.x * smoothstep(m0, m0 + 0.4, r));
		// Lens profile gain (lens/model.blood): the pixel is divided by it, blended by the amount.
		float s2 = r * r;
		float gain = max(1.0 + s2 * (u.lens_vig.x + s2 * (u.lens_vig.y + s2 * u.lens_vig.z)), 0.1);
		rgb *= lerp(1.0, 1.0 / gain, u.lens_vig.w);
	}
	if (u.flags & F_DEFRINGE) {
		float3 lab = to_oklab(rgb);
		float h = atan2(lab.z, lab.y);
		if (h < 0.0) h += 6.2831853;
		float k = saturate(max(fringe_weight(h, u.def_p), fringe_weight(h, u.def_g)));
		lab.yz *= 1.0 - k;
		rgb = max(from_oklab(lab), 0.0);
	}
	return rgb;
}

void develop_scene_t(bool A, uint2 gid) {
	GUARD(gid);
	if (any(gid >= rw_dim(d_dst))) return;
	float4 s = d_src[gid];
	float3 rgb0 = max(s.rgb, 0.0);
	float2 c = float2(gid) + 0.5;
	// Anchored: frame px (the maps are in frame px).
	float2 qo = lens_src(A ? float2(int2(gid) + u.anchor) + 0.5 : c);
	float2 puv = affine2(u.c2p[0], u.c2p[1], qo);
	rgb0 = lens_color(rgb0, qo);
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
			rgb0 = max(lerp((float3)y0, rgb0, u.expand.z), 0.0) * g;
		}
	}
	float3 rgb = max(scene_edits(A, rgb0, c, qo, puv, i0, local_values(qo, max(s.rgb, 0.0))), 0.0);
	if (u.dodge.x > 0.0 || u.burn.x > 0.0) {
		// Printer's dodge and burn (develop/film.blood film_dodge), see develop.metal.
		float2 ab = sample_bspline(ab_local, puv).xy;
		float im = local_mean.SampleLevel(smp, puv, 0).x;
		float own = ab.x * i0;
		float b0 = clamp(ab.x * im, own - u.dodge.w, own + u.burn.w) + ab.y - log2(0.18);
		if ((u.flags & F_EXPAND) && b0 < 0.0) b0 *= 1.0 - u.expand.y; // the toe reopened above, as the scene points
		float x = b0 + u.log_gain - u.scene_pts.y;
		float m = 0.0;
		if (u.dodge.x > 0.0) {
			float t = -u.dodge.y - x;
			float md = mask_part(t, u.dodge.x, u.dodge.z);
			if (u.print_mask.x > 0.0) {
				// Dodged area keeps its own contrast near the scene's, see develop.metal.
				float xp = i0 - log2(0.18);
				if ((u.flags & F_EXPAND) && xp < 0.0) xp *= 1.0 - u.expand.y;
				xp += u.log_gain - u.scene_pts.y;
				float sl = (mask_part(t + 0.05, u.dodge.x, u.dodge.z) - mask_part(t - 0.05, u.dodge.x, u.dodge.z)) * 10.0;
				float lim = u.print_mask.y;
				float dev = lim * tanh_s((xp - x) / lim);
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
			g += u.scene_whites * smoothstep(lerp(md, hi, 0.4), hi, ly);
			g += u.blacks * (1.0 - smoothstep(lo, lerp(lo, md, 0.6), ly));
		} else {
			g += u.scene_whites * smoothstep(0.5, 2.5, ly);
			g += u.blacks * (1.0 - smoothstep(-6.0, -2.0, ly));
		}
		rgb *= exp2(g);
	}
	d_dst[gid] = float4(rgb, s.a);
}

[numthreads(16, 16, 1)]
void develop_scene(uint3 id : SV_DispatchThreadID) { develop_scene_t(false, id.xy); }

// Anchored region (zoomed view): see canvas_affine.
[numthreads(16, 16, 1)]
void develop_scene_anchored(uint3 id : SV_DispatchThreadID) { develop_scene_t(true, id.xy); }

// Soft proof (proof.blood): trilinear lookup of the output table at the
// sqrt-encoded display value. w = 1 marks the gamut warning (flat magenta).
float3 proof_colors(float3 o) {
	const int N = 33;
	float3 x = sqrt(saturate(o)) * float(N - 1);
	int3 i0 = min(int3(floor(x)), int3(N - 2, N - 2, N - 2));
	float3 f = x - float3(i0);
	float4 acc = 0.0;
	for (int k = 0; k < 8; k++) {
		int3 d = int3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
		float3 wt = lerp(1.0 - f, f, float3(d));
		int3 q = i0 + d;
		uint idx = uint((q.z * N + q.y) * N + q.x);
		acc += asfloat(proof_lut.Load4(idx * 16)) * (wt.x * wt.y * wt.z);
	}
	if (acc.w > 0.5) return float3(1.0, 0.0, 1.0);
	return max(acc.rgb, 0.0);
}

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

void develop_t(bool A, uint2 tid) {
	GUARD(tid);
	// Anchored: a window of dst (the zoomed view's cache).
	uint2 gid = A ? tid + uint2(u.dst_offset) : tid;
	bool node_mid = (u.flags & F_NODE) != 0u && u.node_last == 0u;
	int2 cp;
	if (node_mid) {
		// Intermediate image between nodes: one texel per canvas px (no output window).
		if (tid.x >= rw_dim(d_dst).x || tid.y >= rw_dim(d_dst).y) return;
		cp = int2(tid);
	} else {
		if (any(gid >= rw_dim(d_dst))) return;
		int2 f = int2(gid) - u.image_origin;
		if (any(f < 0) || any(f >= u.image_size)) {
			d_dst[gid] = float4(0.0, 0.0, 0.0, 0.0);
			return;
		}
		cp = f - u.canvas_origin;
	}
	float4 s = d_src[uint2(cp)];
	float2 c = float2(cp) + 0.5;
	if (u.flags & F_SPOT_VIEW) {
		// High-pass of the canvas (luma): flat areas mid grey, dust and edges dark or light.
		int2 hi = int2(tex_dim(d_src)) - 1;
		float yn = dot(d_src[uint2(clamp(cp + int2(1, 0), int2(0, 0), hi))].rgb, LUMA_2020)
		         + dot(d_src[uint2(clamp(cp + int2(-1, 0), int2(0, 0), hi))].rgb, LUMA_2020)
		         + dot(d_src[uint2(clamp(cp + int2(0, 1), int2(0, 0), hi))].rgb, LUMA_2020)
		         + dot(d_src[uint2(clamp(cp + int2(0, -1), int2(0, 0), hi))].rgb, LUMA_2020);
		float hp = 4.0 * dot(s.rgb, LUMA_2020) - yn;
		d_dst[gid] = float4(saturate(0.5 + hp * 8.0).xxx, 1.0);
		return;
	}
	// Anchored: frame px for the maps, canvas px for the texture base.
	float2 cf = A ? float2(cp + u.anchor) + 0.5 : c;
	float2 qo = lens_src(cf);
	if (u.lens_blur.w >= 4.0) {
		// Visualize: the depth map (lens_blur.w >= 4).
		float d = lens_depth.SampleLevel(smp, affine2(u.lens_depth_q[0], u.lens_depth_q[1], qo), 0).r;
		d_dst[gid] = float4(d, d, d, 1.0);
		return;
	}
	Local_Vals L = local_values(qo, max(s.rgb, 0.0));
	const bool node_pass = (u.flags & F_NODE) != 0u;
	float3 node_in = node_pass && u.node_src != 0u ? max(film_in[uint2(cp)].rgb, 0.0) : float3(0.0, 0.0, 0.0);
	float3 rgb;

	if (u.flags & F_FILM) {
		// Display-referred film result, 1 = paper white.
		rgb = node_pass ? node_film_in[uint2(cp)].rgb : film_in[uint2(cp)].rgb;
	} else {
		float3 rgb0;
		float i0;
		float2 puv = affine2(u.c2p[0], u.c2p[1], qo);
		if (node_pass && u.node_src != 0u) {
			// Node reading a node: the input image is the source, the analysis tables stay the photo's.
			rgb0 = lens_color(local_detail(node_in, cp, L), qo);
			i0 = log2(dot(max(s.rgb, 0.0), LUMA_2020) + LOG_EPS);
		} else {
			rgb0 = lens_color(local_detail(max(s.rgb, 0.0), cp, L), qo);
			i0 = node_pass ? log2(dot(max(s.rgb, 0.0), LUMA_2020) + LOG_EPS) : log2(dot(rgb0, LUMA_2020) + LOG_EPS);
		}
		rgb = scene_edits(A, rgb0, c, qo, puv, i0, L);

		// A camera LUT reads the scene and is the tone map, as a film stock is.
		float3 cam = float3(0.0, 0.0, 0.0);
		if (u.flags & F_CUBE_SCENE) {
			rgb = cube_scene_gains(rgb);
			cam = cube_apply(rgb);
		}

		// Base tone, applied hue-preserving to max and min channels (Adobe style).
		float mx = max3(rgb), mn = max(min3(rgb), 0.0);
		float fmx = tone(mx), fmn = tone(mn);
		rgb = mx > mn ? fmn + (max(rgb, 0.0) - mn) * ((fmx - fmn) / (mx - mn)) : float3(fmx, fmx, fmx);

		if (u.flags & F_CUBE_SCENE) {
			float a = u.cube_scene.w;
			rgb = a >= 1.0 ? cam : srgb_decode3(lerp(srgb_encode3(max(rgb, 0.0)), srgb_encode3(cam), a));
		}
	}

	if (u.flags & F_MASKS) rgb = local_color(rgb, L);

	// A camera profile (DCP) belongs under the look: with a LUT its tables run before it.
	// Amount 0 keeps the order, so the Amount slider has no jump.
	bool cam_first = (u.flags & F_CAMERA) && (u.flags & (F_CUBE | F_CUBE_ORDER));
	if (cam_first) rgb = camera_tables(rgb);
	if (u.flags & F_CUBE) rgb = cube_apply(rgb);

	if (u.flags & F_CURVES) {
		float3 v = srgb_encode3(max(rgb, 0.0));
		v = float3(curve_lookup(v.r, 3), curve_lookup(v.g, 3), curve_lookup(v.b, 3));
		v = float3(curve_lookup(v.r, 0), curve_lookup(v.g, 1), curve_lookup(v.b, 2));
		rgb = srgb_decode3(v);
	}
	if (u.flags & F_MASKS) {
		// Local curves, after the global curves, each mixed in by the weight of its mask.
		for (uint g = 0; g < 16; g++) {
			if (u.mask_head[g].z < 0.5) continue;
			float m = mask_group_weight(qo, max(s.rgb, 0.0), g, 0u) * u.mask_head[g].y;
			if (m <= 0.0) continue;
			float3 v = srgb_encode3(max(rgb, 0.0));
			float3 w = float3(mask_curve(g, v.r), mask_curve(g, v.g), mask_curve(g, v.b));
			rgb = srgb_decode3(lerp(v, w, m));
		}
	}

	if (u.flags & F_SHADOW_TINT) {
		// Green (-) to magenta (+) in the darks, fading out by mid gray.
		float3 lab = to_oklab(rgb);
		lab.y += u.look_misc.x * (1.0 - smoothstep(0.1, 0.6, lab.x)) * 0.06;
		rgb = max(from_oklab(lab), 0.0);
	}
	if (u.flags & F_POINT) rgb = point_colors(rgb, max(float3(s.rgb), 0.0));
	if ((u.flags & F_CAMERA) && !cam_first) rgb = camera_tables(rgb);

	if (u.flags & (F_COLOR | F_GRADE | F_GRADE_TOOLS)) {
		if (u.flags & F_GRADE_TOOLS) rgb = grade_density(rgb);
		float3 lab = to_oklab(rgb);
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
				float sk = (h - 0.95) / 0.35;
				float skin = exp(-sk * sk);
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
			ht += color_curve(0u, uh) * 0.0174532925199433 * cw;
			Ct *= max(1.0 + color_curve(1u, uh) * cw, 0.0);
			lab.x *= exp2(color_curve(2u, uh) * cw / 3.0);
			Ct *= max(1.0 + color_curve(3u, saturate(sL)), 0.0);
			Ct *= max(1.0 + color_curve(4u, saturate(sC / 0.32)), 0.0);
			float Lt = lab.x;
			Ct *= (1.0 - u.rolloff_hi * smoothstep(0.72, 1.0, Lt)) * (1.0 - u.rolloff_lo * (1.0 - smoothstep(0.0, 0.25, Lt)));
			lab.yz = Ct * float2(cos(ht), sin(ht));
		}
		rgb = from_oklab(lab);
	}

	if (u.flags & F_VIGNETTE) {
		float2 q = affine2(u.c2v[0], u.c2v[1], cf);
		float m = smoothstep(u.vig_start, u.vig_start + u.vig_width, vig_radius(q));
		if (u.vig_amount < 0.0) {
			float y = dot(max(rgb, 0.0), LUMA_2020) / u.tone_t;
			float protect = smoothstep(0.5, 1.0, y) * saturate(u.look_misc.z * 1.5);
			rgb *= exp2(u.vig_amount * 3.0 * m * (1.0 - protect));
		} else {
			rgb = lerp(rgb, float3(u.tone_t, u.tone_t, u.tone_t), u.vig_amount * 0.85 * m);
		}
	}

	if (u.flags & F_GRAIN) {
		float2 o = qo / u.grain_cell;
		float r = u.look_misc.w;
		float n = gradient_noise(o) * 0.75 * (1.5 - r) + gradient_noise(o * 2.17 + 13.7) * 0.4 * (0.5 + r) +
		          gradient_noise(o * 0.47 + 71.3) * 0.25;
		float3 v = srgb_encode3(max(rgb / u.tone_t, 0.0));
		float y = dot(v, LUMA_2020);
		float yy = 2.0 * y - 1.0;
		float w = 1.0 - 0.7 * yy * yy;
		float ga = max(u.grain_amount + lv(L, 17) * 0.0014, 0.0); // local grain: +-100 = +-the full global range
		v += n * ga * u.grain_gain * w;
		rgb = srgb_decode3(max(v, 0.0)) * u.tone_t;
	}

	if (u.flags & F_NODE) {
		float nk = node_key(qo, max(s.rgb, 0.0)) * clamp(u.node_amount * 0.01, 0.0, 1.0);
		if (u.node_mode == 2u) {
			// Layer input: the graded image without its key; the key times amount goes in alpha.
			if (node_mid) {
				d_dst[gid] = rh(float4(max(rgb, 0.0), nk));
				return;
			}
		} else if (u.node_mode == 1u) {
			if (u.node_src != 0u) {
				if (nk < 1.0) rgb = decode_s3(lerp(encode_s3(node_in), encode_s3(rgb), nk));
			} else if (nk < 1.0) {
				float3 inp = max(film_in[uint2(cp)].rgb, 0.0);
				rgb = decode_s3(lerp(encode_s3(inp), encode_s3(rgb), nk));
			}
		}
		if (node_mid) {
			d_dst[gid] = rh(float4(max(rgb, 0.0), s.a));
			return;
		}
	}

	// Output space and gamut: hue-preserving desaturation for out-of-range values.
	float3 o = mul3(u.out_m[0], u.out_m[1], u.out_m[2], rgb);
	float y = dot(o, u.out_luma.xyz);
	float mn = min3(o);
	if (mn < 0.0) {
		o = y > 0.0 ? y + (o - y) * (y / (y - mn)) : float3(0.0, 0.0, 0.0);
		y = max(y, 0.0);
	}
	float mx = max3(o);
	if (mx > u.tone_t) {
		o = y < u.tone_t ? y + (o - y) * ((u.tone_t - y) / (mx - y)) : float3(u.tone_t, u.tone_t, u.tone_t);
	}
	float4 outv = float4(max(o, 0.0), s.a);
	if (u.flags & F_PROOF) outv.rgb = proof_colors(max(o, 0.0));
	if (u.overlay.w > 0.5) {
		// Masking tool overlay: the selected group (or one component) tinted over the photo.
		uint ov = uint(u.overlay.w - 0.5);
		float m = mask_group_weight(qo, max(s.rgb, 0.0), ov % 16u, ov / 16u);
		outv.rgb = lerp(outv.rgb, u.overlay.rgb, 0.5 * m);
	}
	if ((u.flags & F_CLIP) && s.a > 0.0) {
		// The histogram's clipping overlay (develop.metal histogram), here
		// because cs_5_0 cannot read the RGBA16Float output as a UAV. Same
		// test on the half-rounded value the histogram would read.
		float3 cc = f16tof32(f32tof16(outv.rgb)) / u.tone_t;
		if (max3(cc) >= 0.999) outv = float4(1.0, 0.0, 0.0, s.a);
		else if (max3(cc) <= 1.0 / 2048.0) outv = float4(0.0, 0.25, 1.0, s.a);
	}
	if ((u.flags & F_FALSE_COLOR) && s.a > 0.0) outv.rgb = false_color(f16tof32(f32tof16(outv.rgb)) / u.tone_t);
	d_dst[gid] = rh(outv);
}

[numthreads(16, 16, 1)]
void develop(uint3 id : SV_DispatchThreadID) { develop_t(false, id.xy); }

// Anchored region (zoomed view): see canvas_affine.
[numthreads(16, 16, 1)]
void develop_anchored(uint3 id : SV_DispatchThreadID) { develop_t(true, id.xy); }

// ---------------------------------------------------------------------------
// Histogram of the display output (sRGB-encoded linear P3). The clipping
// overlay is in the develop pass (F_CLIP).

struct Hist_Uniforms {
	uint2 origin;
	uint2 size;
	float white;
	uint  tint;
	uint2 _pad;
};

RWByteAddressBuffer hist : register(u0);
cbuffer Hist_CB : register(b1) { Hist_Uniforms hu; };
Texture2D<float4> h_img : register(t32);

[numthreads(256, 1, 1)]
void hist_clear(uint3 id : SV_DispatchThreadID) {
	if (id.x < 1024) hist.Store(id.x * 4, 0);
}

groupshared uint h_local[1024];

[numthreads(16, 16, 1)]
void histogram(uint3 tg3 : SV_GroupID, uint3 tid3 : SV_GroupThreadID, uint lid : SV_GroupIndex) {
	uint2 tg = tg3.xy, tid = tid3.xy;
	for (uint i = lid; i < 1024; i += 256) h_local[i] = 0;
	GroupMemoryBarrierWithGroupSync();
	const float3 luma_p3 = float3(0.2290, 0.6917, 0.0793);
	for (uint dy = 0; dy < 4; dy++) {
		for (uint dx = 0; dx < 4; dx++) {
			uint2 p = tg * 64 + tid + uint2(dx, dy) * 16;
			if (p.x >= hu.size.x || p.y >= hu.size.y) continue;
			uint2 q = p + hu.origin;
			float4 v = h_img[q];
			if (v.a <= 0.0) continue;
			float3 c = v.rgb / hu.white;
			float3 e = srgb_encode3(saturate(c));
			uint3 b = uint3(e * 255.0 + 0.5);
			uint l = uint(srgb_encode(saturate(dot(c, luma_p3))) * 255.0 + 0.5);
			InterlockedAdd(h_local[b.r], 1);
			InterlockedAdd(h_local[256 + b.g], 1);
			InterlockedAdd(h_local[512 + b.b], 1);
			InterlockedAdd(h_local[768 + l], 1);
		}
	}
	GroupMemoryBarrierWithGroupSync();
	for (uint k = lid; k < 1024; k += 256) {
		uint n = h_local[k];
		if (n) hist.InterlockedAdd(k * 4, n);
	}
}

// ---------------------------------------------------------------------------
// Export: linear tile -> 16-bit sRGB-encoded pixels in a shared buffer.

struct Encode_Uniforms {
	uint2 tile_origin; // in the output image
	uint2 tile_size;
	uint  out_width;
	uint  transfer; // 0 sRGB curve, 1 Adobe RGB (gamma 563/256), 2 ProPhoto (gamma 1.8, linear toe)
	uint2 _pad;
};

RWByteAddressBuffer enc_out : register(u0);
cbuffer Encode_CB : register(b1) { Encode_Uniforms eu; };

// Export transfer curve: linear 0..1 to code value 0..1. Matches export_encode in develop.metal.
float3 export_encode(float3 c, uint transfer) {
	if (transfer == 1) return pow(c, float3(256.0 / 563.0, 256.0 / 563.0, 256.0 / 563.0));
	if (transfer == 2) {
		float3 hi = pow(c, float3(1.0 / 1.8, 1.0 / 1.8, 1.0 / 1.8));
		return float3(c.x < 1.0 / 512.0 ? c.x * 16.0 : hi.x, c.y < 1.0 / 512.0 ? c.y * 16.0 : hi.y, c.z < 1.0 / 512.0 ? c.z * 16.0 : hi.z);
	}
	return srgb_encode3(c);
}

[numthreads(16, 16, 1)]
void encode_u16(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	GUARD(gid);
	if (any(gid >= eu.tile_size)) return;
	float3 c = saturate(g_src[gid].rgb);
	uint3 e = uint3(export_encode(c, eu.transfer) * 65535.0 + 0.5);
	uint2 p = gid + eu.tile_origin;
	enc_out.Store2((p.y * eu.out_width + p.x) * 8, uint2(e.r | (e.g << 16), e.b | (65535u << 16)));
}

// ---------------------------------------------------------------------------
// Film Amount: mix of the film-off render and the film render in OKLab.
// Windows: the film render is t34 (a scratch texture, not dst: cs_5_0 cannot
// read the RGBA16F UAV that film_mix writes).

struct Film_Mix_Uniforms {
	float4 lms_from_out[3]; // output space -> OKLab LMS
	float4 out_from_lms[3];
	int2   offset;          // dst texel of thread (0, 0)
	float  amount;
	float  _pad;
};

cbuffer Film_Mix_CB : register(b0) { Film_Mix_Uniforms fm; };

Texture2D<float4> fm_off : register(t32);  // film-off render
Texture2D<float4> fm_film : register(t34); // film render
RWTexture2D<float4> fm_dst : register(u33);

float3 fm_to_oklab(float3 c) {
	float3 lms = mul3(fm.lms_from_out[0], fm.lms_from_out[1], fm.lms_from_out[2], c);
	return sign(lms) * pow(abs(lms), 1.0 / 3.0);
}

float3 fm_from_oklab(float3 l) {
	float3 lms = l * l * l;
	return mul3(fm.out_from_lms[0], fm.out_from_lms[1], fm.out_from_lms[2], lms);
}

[numthreads(16, 16, 1)]
void film_mix(uint3 id : SV_DispatchThreadID) {
	uint2 tid = id.xy;
	GUARD(tid);
	uint2 gid = tid + uint2(fm.offset);
	if (any(gid >= rw_dim(fm_dst))) return;
	float4 f = fm_film[gid];
	float3 a = fm_to_oklab(fm_off[gid].rgb);
	float3 b = fm_to_oklab(f.rgb);
	fm_dst[gid] = rh(float4(max(fm_from_oklab(lerp(a, b, fm.amount)), 0.0), f.a));
}

// Mixers of the node graph (graph_render.blood): one call per input, ping-pong between
// two textures. All mixes, sums and blends are on signed sRGB-encoded Rec.2020 values.
struct Node_Mix_Uniforms {
	uint   op;       // 0 parallel: a + b - base; 1 layer: mix(a, blend(a, b), k); 2 copy b
	uint   blend;    // core.Blend index
	uint   use_alpha; // layer: k is b.a (grade node layer, key * amount)
	float  weight;   // layer: k when use_alpha is 0
	float4 lms_from_rgb[3];
	float4 rgb_from_lms[3];
};

cbuffer Node_Mix_CB : register(b0) { Node_Mix_Uniforms nm; };
Texture2D<float4> nm_a : register(t32);
Texture2D<float4> nm_b : register(t33);
Texture2D<float4> nm_base : register(t34);
RWTexture2D<float4> nm_dst : register(u35);

float nm_blend_channel(float cb, float cs, uint mode) {
	switch (mode) {
	case 1u: return cb + cs; // Add, not clamped
	case 2u: return max(cb - cs, 0.0); // Subtract
	case 3u: return cb * cs; // Multiply
	case 4u: return cb + cs - cb * cs; // Screen
	case 5u: return cb <= 0.5 ? 2.0 * cb * cs : 1.0 - 2.0 * (1.0 - cb) * (1.0 - cs); // Overlay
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

float3 nm_to_lab(float3 lin) {
	float3 lms = mul3(nm.lms_from_rgb[0], nm.lms_from_rgb[1], nm.lms_from_rgb[2], lin);
	lms = float3(cbrt_s(lms.x), cbrt_s(lms.y), cbrt_s(lms.z));
	return float3(0.2104542553 * lms.x + 0.7936177850 * lms.y - 0.0040720468 * lms.z,
	              1.9779984951 * lms.x - 2.4285922050 * lms.y + 0.4505937099 * lms.z,
	              0.0259040371 * lms.x + 0.7827717662 * lms.y - 0.8086757660 * lms.z);
}

float3 nm_from_lab(float3 lab) {
	float3 lms = float3(lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z,
	                    lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z,
	                    lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z);
	return mul3(nm.rgb_from_lms[0], nm.rgb_from_lms[1], nm.rgb_from_lms[2], lms * lms * lms);
}

float3 nm_blend(float3 cb_s, float3 cs_s, uint mode) {
	if (mode == 10u || mode == 11u) {
		// Color and Luminosity in OkLab: L, a, b of linear Rec.2020.
		float3 bl = nm_to_lab(decode_s3(cb_s));
		float3 sl = nm_to_lab(decode_s3(cs_s));
		float3 o = mode == 10u ? float3(bl.x, sl.y, sl.z) : float3(sl.x, bl.y, bl.z);
		return encode_s3(nm_from_lab(o));
	}
	return float3(nm_blend_channel(cb_s.r, cs_s.r, mode), nm_blend_channel(cb_s.g, cs_s.g, mode), nm_blend_channel(cb_s.b, cs_s.b, mode));
}

[numthreads(16, 16, 1)]
void node_mix(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	GUARD(gid);
	if (any(gid >= rw_dim(nm_dst))) return;
	float4 ca = nm_a[gid];
	float4 cb = nm_b[gid];
	if (nm.op == 2u) {
		nm_dst[gid] = rh(cb);
		return;
	}
	float3 xa = encode_s3(ca.rgb);
	float3 xb = encode_s3(cb.rgb);
	float3 outv;
	if (nm.op == 0u) {
		float3 xbase = encode_s3(nm_base[gid].rgb);
		outv = decode_s3(xa + xb - xbase);
	} else {
		float k = nm.use_alpha != 0u ? cb.a : nm.weight;
		float3 bl = nm_blend(xa, xb, nm.blend);
		outv = decode_s3(lerp(xa, bl, k));
	}
	nm_dst[gid] = rh(float4(outv, ca.a));
}

// ---------------------------------------------------------------------------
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

cbuffer Pixel_Snap_CB : register(b0) { Pixel_Snap_Uniforms psu; };
Texture2D<float4> ps_src : register(t32);
RWTexture2D<float4> ps_dst : register(u33);

// Projective map (proj_rows layout): divide by the w row.
float2 ps_proj(float4 m[3], float2 p) {
	float3 h = float3(p, 1.0);
	return float2(dot(m[0].xyz, h), dot(m[1].xyz, h)) / dot(m[2].xyz, h);
}

[numthreads(16, 16, 1)]
void pixel_snap(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	GUARD(gid);
	if (any(gid >= rw_dim(ps_dst))) return;
	int2 q = int2(gid) + psu.layout_from_view;
	int2 k = q + psu.tex_from_layout;
	if (any(k < 0) || any(k >= int2(tex_dim(ps_src)))) {
		ps_dst[gid] = float4(0.0, 0.0, 0.0, 0.0);
		return;
	}
	float4 c = ps_src.Load(int3(k, 0));
	float2 t = ps_proj(psu.src_from_layout, float2(q) + 0.5);
	if (all(t >= 0.0) && all(t < psu.src_size)) {
		float2 l = ps_proj(psu.layout_from_src, floor(t) + 0.5);
		int2 kc = clamp(int2(floor(l)) + psu.tex_from_layout, psu.lo, psu.hi - 1);
		float4 s = ps_src.Load(int3(kc, 0));
		c = psu.amount >= 1.0 ? s : lerp(c, s, psu.amount);
	}
	ps_dst[gid] = rh(c);
}
