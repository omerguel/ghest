// The quads painter (quads.blood): one instanced quad per flattened command, the
// same coverage math as painter.metal, blended back to front (premultiplied over).
// The same shaders as quads.metal. Registers: src/mtl/HLSL.md.

static const uint KIND_RECT     = 0;
static const uint KIND_CIRCLE   = 1;
static const uint KIND_LINE     = 2;
static const uint KIND_TRIANGLE = 3;
static const uint KIND_AREA     = 4;
static const uint KIND_IMAGE    = 5;
static const uint KIND_GLYPH    = 6;
static const uint KIND_CLEAR    = 9;  // color, no blending
static const uint KIND_LAYER    = 10; // layer texture * param

static const uint MODE_SRGB_HW      = 0;
static const uint MODE_SRGB_ENCODED = 1;
static const uint MODE_GRAY         = 3;
static const uint MODE_PREMUL_P3    = 4;

ByteAddressBuffer cmds   : register(t1);
ByteAddressBuffer bounds : register(t2); // ushort4 per command
ByteAddressBuffer list   : register(t3); // command index per instance
Texture2D<float4> tex    : register(t32);
Texture2D<float4> layer  : register(t33);
SamplerState smp_lin : register(s8);
SamplerState smp_mip : register(s10);

cbuffer Target : register(b0) {
	float2 target_size;
	float2 target_pad;
};

// Must match CMD_WORDS in flatten.blood (64 bytes).
struct Cmd {
	float4 a;
	float4 b;
	uint2  color;  // half4
	uint2  color2; // half4
	uint2  clip;   // ushort4, quarter pixels
	uint   info;
	float  param;
};

Cmd load_cmd(uint i) {
	uint4 colors = cmds.Load4(i * 64 + 32);
	uint4 rest = cmds.Load4(i * 64 + 48);
	Cmd c;
	c.a = asfloat(cmds.Load4(i * 64));
	c.b = asfloat(cmds.Load4(i * 64 + 16));
	c.color = colors.xy;
	c.color2 = colors.zw;
	c.clip = rest.xy;
	c.info = rest.z;
	c.param = asfloat(rest.w);
	return c;
}

struct VOut {
	float4 pos : SV_Position;
	nointerpolation uint idx : CMD;
};

VOut quad_vertex(uint vid : SV_VertexID, uint idx : IDX) {
	uint i = list.Load(idx * 4);
	uint2 b = bounds.Load2(i * 8);
	float x0 = float(b.x & 0xffffu), y0 = float(b.x >> 16);
	float x1 = float(b.y & 0xffffu), y1 = float(b.y >> 16);
	float x = (vid & 1u) != 0 ? x1 : x0;
	float y = (vid & 2u) != 0 ? y1 : y0;
	VOut o;
	o.pos = float4(x / target_size.x * 2.0 - 1.0, 1.0 - y / target_size.y * 2.0, 0.0, 1.0);
	o.idx = i;
	return o;
}

float4 unpack_half4(uint2 v) {
	return float4(f16tof32(v.x & 0xffffu), f16tof32(v.x >> 16), f16tof32(v.y & 0xffffu), f16tof32(v.y >> 16));
}

float4 unpack_clip(uint2 v) {
	return float4(float(v.x & 0xffffu), float(v.x >> 16), float(v.y & 0xffffu), float(v.y >> 16)) * 0.25;
}

float3 srgb_to_linear(float3 c) {
	float3 a = abs(c);
	float3 lo = a / 12.92;
	float3 hi = pow((a + 0.055) / 1.055, 2.4);
	return sign(c) * (a <= 0.04045 ? lo : hi);
}

float3 rec709_to_p3(float3 c) {
	return float3(
		dot(float3(0.8224621, 0.1775380, 0.0000000), c),
		dot(float3(0.0331941, 0.9668058, 0.0000000), c),
		dot(float3(0.0170827, 0.0723974, 0.9105199), c));
}

float box_coverage(float2 p, float4 r) {
	float2 lo = max(p - 0.5, r.xy);
	float2 hi = min(p + 0.5, r.zw);
	float2 d = clamp(hi - lo, 0.0, 1.0);
	return d.x * d.y;
}

float sd_round_rect(float2 p, float4 r, float radius) {
	float2 c = (r.xy + r.zw) * 0.5;
	float2 h = (r.zw - r.xy) * 0.5;
	radius = min(radius, min(h.x, h.y));
	float2 q = abs(p - c) - h + radius;
	return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;
}

float shape_coverage(float2 p, float4 r, float radius) {
	if (r.z <= r.x || r.w <= r.y) return 0.0;
	if (radius < 0.5) return box_coverage(p, r);
	return saturate(0.5 - sd_round_rect(p, r, radius));
}

float sd_segment(float2 p, float2 a, float2 b) {
	float2 pa = p - a;
	float2 ba = b - a;
	float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
	return length(pa - ba * h);
}

float sd_triangle(float2 p, float2 p0, float2 p1, float2 p2) {
	float2 e0 = p1 - p0, e1 = p2 - p1, e2 = p0 - p2;
	float2 v0 = p - p0, v1 = p - p1, v2 = p - p2;
	float2 q0 = v0 - e0 * saturate(dot(v0, e0) / max(dot(e0, e0), 1e-12));
	float2 q1 = v1 - e1 * saturate(dot(v1, e1) / max(dot(e1, e1), 1e-12));
	float2 q2 = v2 - e2 * saturate(dot(v2, e2) / max(dot(e2, e2), 1e-12));
	float s = sign(e0.x * e2.y - e0.y * e2.x);
	float2 d = min(min(float2(dot(q0, q0), s * (v0.x * e0.y - v0.y * e0.x)),
	                   float2(dot(q1, q1), s * (v1.x * e1.y - v1.y * e1.x))),
	                   float2(dot(q2, q2), s * (v2.x * e2.y - v2.y * e2.x)));
	return -sqrt(d.x) * sign(d.y);
}

float4 sample_image(float2 uv, float lod, uint mode) {
	float4 c = tex.SampleLevel(smp_mip, uv, lod);
	if (mode == MODE_PREMUL_P3) return c;
	if (mode == MODE_SRGB_HW) {
		c.rgb = rec709_to_p3(c.rgb);
	} else if (mode == MODE_SRGB_ENCODED) {
		c.rgb = rec709_to_p3(srgb_to_linear(c.rgb));
	} else if (mode == MODE_GRAY) {
		c = float4(srgb_to_linear(c.rrr), 1.0);
	}
	return float4(c.rgb * c.a, c.a);
}

// Premultiplied color of one command at pixel center p.
float4 quad_fragment(VOut i) : SV_Target {
	Cmd c = load_cmd(i.idx);
	float2 p = i.pos.xy;
	uint kind = c.info & 0xffu;
	float4 col = unpack_half4(c.color);
	if (kind == KIND_CLEAR) return col;
	if (kind == KIND_LAYER) return layer.Load(int3(int2(p), 0)) * c.param;
	float clip_cov = box_coverage(p, unpack_clip(c.clip));
	if (clip_cov <= 0.0) return float4(0.0, 0.0, 0.0, 0.0);

	switch (kind) {
	case KIND_RECT: {
		float co = shape_coverage(p, c.a, c.b.x);
		float bw = c.b.y;
		if (bw <= 0.0) return col * (co * clip_cov);
		float4 inner = c.a + float4(bw, bw, -bw, -bw);
		float ci = min(shape_coverage(p, inner, max(c.b.x - bw, 0.0)), co);
		return (col * ci + unpack_half4(c.color2) * (co - ci)) * clip_cov;
	}
	case KIND_CIRCLE: {
		float d = length(p - c.a.xy);
		float co = saturate(0.5 - (d - c.a.z));
		float bw = c.a.w;
		if (bw <= 0.0) return col * (co * clip_cov);
		float ci = min(saturate(0.5 - (d - max(c.a.z - bw, 0.0))), co);
		return (col * ci + unpack_half4(c.color2) * (co - ci)) * clip_cov;
	}
	case KIND_LINE: {
		float d = sd_segment(p, c.a.xy, c.a.zw) - c.b.x;
		return col * (saturate(0.5 - d) * c.b.y * clip_cov);
	}
	case KIND_TRIANGLE: {
		float d = sd_triangle(p, c.a.xy, c.a.zw, c.b.xy);
		return col * (saturate(0.5 - d) * clip_cov);
	}
	case KIND_AREA: {
		float x0 = c.a.x;
		float x1 = c.a.z;
		if (p.x < x0 || p.x >= x1) return float4(0.0, 0.0, 0.0, 0.0);
		float slope = (c.a.w - c.a.y) / max(x1 - x0, 1e-4);
		float y_line = c.a.y + (p.x - x0) * slope;
		float base = c.b.x;
		float s = base >= y_line ? 1.0 : -1.0;
		float cos_t = rsqrt(1.0 + slope * slope);
		float top_cov = saturate(0.5 + (p.y - y_line) * s * cos_t);
		float base_cov = saturate(0.5 + (base - p.y) * s);
		return col * (top_cov * base_cov * clip_cov);
	}
	case KIND_IMAGE:
	case KIND_GLYPH: {
		float2 size = max(c.a.zw - c.a.xy, float2(1e-4, 1e-4));
		float2 uv = lerp(c.b.xy, c.b.zw, (p - c.a.xy) / size);
		if (kind == KIND_GLYPH) {
			float cov = saturate(tex.SampleLevel(smp_lin, uv, 0.0).r);
			float a = lerp(1.0 - pow(1.0 - cov, 1.8), pow(cov, 1.25), c.param);
			return col * (a * box_coverage(p, c.a) * clip_cov);
		}
		uint tw, th, levels;
		tex.GetDimensions(0, tw, th, levels);
		float2 texels = abs(c.b.zw - c.b.xy) * float2(tw, th) / size;
		float lod = max(log2(max(texels.x, texels.y)), 0.0);
		float4 s = sample_image(uv, lod, (c.info >> 8) & 0xffu);
		return s * col * (shape_coverage(p, c.a, c.param) * clip_cov);
	}
	}
	return float4(0.0, 0.0, 0.0, 0.0);
}

// ---------------------------------------------------------------------------
// Composite: the persistent UI texture (premultiplied linear Display P3) to a
// drawable, as it is or with sRGB primaries.

Texture2D<float4> ui         : register(t32);
ByteAddressBuffer tile_frame : register(t4);

cbuffer Composite : register(b0) {
	uint frame;
	uint show_dirty;
	uint tile_size;
	uint tiles_x;
	uint srgb;
	uint3 composite_pad;
};

float4 composite_vertex(uint vid : SV_VertexID) : SV_Position {
	float2 uv = float2(float((vid << 1) & 2u), float(vid & 2u));
	return float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}

float4 composite_fragment(float4 pos : SV_Position) : SV_Target {
	uint2 pix = uint2(pos.xy);
	float4 c = ui.Load(int3(pix, 0));
	if (show_dirty != 0) {
		uint2 tile = pix / tile_size;
		uint age = frame - tile_frame.Load((tile.y * tiles_x + tile.x) * 4);
		if (age < 30) {
			float k = 0.45 * (1.0 - float(age) / 30.0);
			c.rgb = lerp(c.rgb, float3(1.0, 0.1, 0.6) * c.a, k);
			bool edge = (pix.x % tile_size) == 0 || (pix.y % tile_size) == 0;
			if (edge) c = lerp(c, float4(1.0, 0.2, 0.7, 1.0), k);
		}
	}
	if (srgb == 0) return c;
	float3 rgb = float3(
		1.2249401 * c.r - 0.2249404 * c.g,
		-0.0420569 * c.r + 1.0420571 * c.g,
		-0.0196376 * c.r - 0.0786361 * c.g + 1.0982735 * c.b);
	return float4(saturate(rgb), 1.0);
}
