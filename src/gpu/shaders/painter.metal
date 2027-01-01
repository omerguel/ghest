#include <metal_stdlib>
using namespace metal;

// Tile painter, after blickeditor.com/blog/caching-an-immediate-mode-ui.
// Passes: bin_coarse -> bin_fine -> tile_hash -> paint (indirect, dirty tiles only).
// Composite copies the persistent UI texture to the drawable. In tiles where the
// underlay (Draw_Image.under, the photo) is the top command, the composite paints its
// pixels instead, with the same steps as paint: a pan then repaints no such tile.

constant uint TILE = 16;
constant uint REGION = 128;
constant uint TILES_PER_REGION = REGION / TILE;
constant uint TILE_CAP = 128;
constant uint CHUNK_WORDS = 64; // bitset words per bin_fine step, one per thread
constant float OPAQUE = 0.9998;

constant uint KIND_RECT     = 0;
constant uint KIND_CIRCLE   = 1;
constant uint KIND_LINE     = 2;
constant uint KIND_TRIANGLE = 3;
constant uint KIND_AREA     = 4;
constant uint KIND_IMAGE    = 5;
constant uint KIND_GLYPH    = 6;
constant uint KIND_BEGIN    = 7;
constant uint KIND_END      = 8;

constant uint MODE_SRGB_HW      = 0; // sampler decodes sRGB, Rec.709 primaries
constant uint MODE_SRGB_ENCODED = 1; // values are sRGB encoded, Rec.709 primaries
constant uint MODE_LINEAR_P3    = 2; // linear Display P3, straight alpha
constant uint MODE_GRAY         = 3; // single channel, sRGB encoded
constant uint MODE_PREMUL_P3    = 4; // linear Display P3, premultiplied

// Must match gpu.Gpu_Cmd. Positions in device pixels, colors premultiplied linear Display P3.
struct Cmd {
	float4  a;      // RECT/IMAGE/GLYPH: x0 y0 x1 y1. CIRCLE: cx cy r border. LINE: a.xy b.xy.
	                // TRIANGLE: p0 p1. AREA: x0 y_at_x0 x1 y_at_x1
	float4  b;      // RECT: radius, border. LINE: half width, alpha scale. TRIANGLE: p2.
	                // AREA: base y. IMAGE/GLYPH: uv0 uv1
	half4   color;  // fill, tint, glyph color
	half4   color2; // border
	ushort4 clip;   // x0 y0 x1 y1 in quarter pixels
	uint    info;   // kind | image mode << 8 | texture slot << 16
	float   param;  // IMAGE: radius. GLYPH: coverage remap blend. BEGIN: opacity
};
static_assert(sizeof(Cmd) == 64, "Cmd is 64 bytes");

// Must match gpu.Uniforms.
struct Uniforms {
	uint2  size;    // target pixels
	uint2  tiles;
	uint2  regions;
	uint   cmd_count;
	uint   words;   // bitset words per region
	float4 clear;   // premultiplied linear Display P3
	uint2  seed;    // mixed into every tile hash
	uint   force;   // paint every tile
	uint   frame;
	uint   show_dirty;
	uint   under;   // command index of the underlay, NO_UNDER if none
	uint   pad[2];
};

constant uint NO_UNDER = 0xffffffffu;

// Must match gpu.Counters. args is the indirect dispatch for paint.
struct Counters {
	atomic_uint args[3];
	atomic_uint dirty;
	atomic_uint overflow;
	uint        pad[3];
};

// tile_under of a tile: the underlay is its top command; the command at index
// "first" of its list is an opaque fill, so the ones before it do not show.
constant uint UNDER_TOP = 1;
constant uint UNDER_FILL = 2;
constant uint UNDER_FIRST = 2; // shift

struct Tex_Entry {
	texture2d<float> tex;
};

// Buffer indices, shared by all kernels.
#define B_UNIFORMS    0
#define B_CMDS        1
#define B_BOUNDS      2
#define B_REVS        3
#define B_REGION_BITS 4
#define B_TILE_LISTS  5
#define B_TILE_COUNTS 6
#define B_TILE_HASHES 7
#define B_TILE_FRAME  8
#define B_DIRTY       9
#define B_COUNTERS    10
#define B_TEXTURES    11
#define B_TILE_UNDER  12

static bool overlaps(ushort4 b, uint4 r) {
	return b.x < r.z && b.z > r.x && b.y < r.w && b.w > r.y;
}

static uint4 tile_rect(uint2 tile) {
	return uint4(tile * TILE, tile * TILE + TILE);
}

// ---------------------------------------------------------------------------
// Binning

// One thread per command. A SIMD group holds 32 consecutive commands, which is one
// bitset word, so each region word is an OR over the group: no atomics, and every
// word is written each frame (no separate clear).
kernel void bin_coarse(constant Uniforms& u           [[buffer(B_UNIFORMS)]],
                       const device ushort4* bounds   [[buffer(B_BOUNDS)]],
                       device uint* region_bits       [[buffer(B_REGION_BITS)]],
                       device Counters* counters      [[buffer(B_COUNTERS)]],
                       uint gid                       [[thread_position_in_grid]],
                       uint lane                      [[thread_index_in_simdgroup]]) {
	if (gid == 0) {
		atomic_store_explicit(&counters->args[0], 0u, memory_order_relaxed);
		atomic_store_explicit(&counters->args[1], 1u, memory_order_relaxed);
		atomic_store_explicit(&counters->args[2], 1u, memory_order_relaxed);
		atomic_store_explicit(&counters->dirty, 0u, memory_order_relaxed);
		atomic_store_explicit(&counters->overflow, 0u, memory_order_relaxed);
	}
	uint word = gid / 32;
	if (word >= u.words) return; // uniform per SIMD group

	bool live = gid < u.cmd_count;
	ushort4 b = live ? bounds[gid] : ushort4(0);
	live = live && b.z > b.x && b.w > b.y;
	uint2 r0 = uint2(b.xy) / REGION;
	uint2 r1 = (uint2(b.zw) + REGION - 1) / REGION; // exclusive
	uint bit = 1u << lane;
	for (uint ry = 0; ry < u.regions.y; ry++) {
		bool row = live && ry >= r0.y && ry < r1.y;
		for (uint rx = 0; rx < u.regions.x; rx++) {
			bool hit = row && rx >= r0.x && rx < r1.x;
			uint bits = simd_or(hit ? bit : 0u);
			if (lane == 0) region_bits[(ry * u.regions.x + rx) * u.words + word] = bits;
		}
	}
}

// One threadgroup per coarse region, one thread per fine tile (8x8). Each step the
// group compacts 64 bitset words (2048 commands) into threadgroup memory in draw
// order, then every tile appends the ones that touch it.
kernel void bin_fine(constant Uniforms& u           [[buffer(B_UNIFORMS)]],
                     const device ushort4* bounds   [[buffer(B_BOUNDS)]],
                     const device uint* region_bits [[buffer(B_REGION_BITS)]],
                     device uint* tile_lists        [[buffer(B_TILE_LISTS)]],
                     device uint* tile_counts       [[buffer(B_TILE_COUNTS)]],
                     device Counters* counters      [[buffer(B_COUNTERS)]],
                     uint2 region                   [[threadgroup_position_in_grid]],
                     uint2 local                    [[thread_position_in_threadgroup]],
                     uint tid                       [[thread_index_in_threadgroup]],
                     uint lane                      [[thread_index_in_simdgroup]],
                     uint sg                        [[simdgroup_index_in_threadgroup]]) {
	threadgroup uint    idx[CHUNK_WORDS * 32];
	threadgroup ushort4 bnd[CHUNK_WORDS * 32];
	threadgroup uint    sg_sums[2];

	uint2 tile = region * TILES_PER_REGION + local;
	bool on_screen = all(tile < u.tiles);
	uint4 tr = tile_rect(tile);
	uint t = tile.y * u.tiles.x + tile.x;
	const device uint* bits = region_bits + (region.y * u.regions.x + region.x) * u.words;
	uint count = 0;

	for (uint base = 0; base < u.words; base += CHUNK_WORDS) {
		uint w = base + tid < u.words ? bits[base + tid] : 0u;
		uint n = popcount(w);
		uint offset = simd_prefix_exclusive_sum(n);
		uint sum = simd_sum(n);
		if (lane == 0) sg_sums[sg] = sum;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		offset += sg == 1 ? sg_sums[0] : 0u;
		uint total = sg_sums[0] + sg_sums[1];
		while (w != 0) {
			uint ci = (base + tid) * 32 + ctz(w);
			w &= w - 1;
			idx[offset] = ci;
			bnd[offset] = bounds[ci];
			offset++;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (on_screen) {
			for (uint i = 0; i < total; i++) {
				if (overlaps(bnd[i], tr)) {
					if (count < TILE_CAP) tile_lists[t * TILE_CAP + count] = idx[i];
					count++;
				}
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	if (on_screen) {
		tile_counts[t] = count;
		if (count > TILE_CAP) atomic_fetch_add_explicit(&counters->overflow, 1u, memory_order_relaxed);
	}
}

// ---------------------------------------------------------------------------
// Tile hash

struct Hasher {
	uint a, b;
};

static void hmix(thread Hasher& h, uint w) {
	uint k = w * 0xcc9e2d51u;
	k = rotate(k, 15u) * 0x1b873593u;
	h.a = rotate(h.a ^ k, 13u) * 5u + 0xe6546b64u;
	uint j = (w ^ 0x9e3779b9u) * 0x85ebca6bu;
	h.b = rotate(h.b + (j ^ (j >> 16)), 17u) * 0xc2b2ae35u;
}

static uint fmix(uint h) {
	h ^= h >> 16;
	h *= 0x85ebca6bu;
	h ^= h >> 13;
	h *= 0xc2b2ae35u;
	h ^= h >> 16;
	return h;
}

// The clip has no edge in the tile.
static bool clip_covers(uint2 clip, uint4 tr) {
	uint4 c = uint4(clip.x & 0xffffu, clip.x >> 16, clip.y & 0xffffu, clip.y >> 16); // quarter pixels
	return all(c.xy <= tr.xy * 4) && all(c.zw >= tr.zw * 4);
}

// The command is a rect that fills every pixel of the tile with exactly its color:
// its edges, border and corners are at least a pixel away. c is the Cmd as words.
static bool fills_tile(uint4 a, uint4 b, uint4 d, uint4 tr) {
	if ((d.z & 0xffu) != KIND_RECT || !clip_covers(d.xy, tr)) return false;
	float4 r = as_type<float4>(a);
	float2 rb = as_type<float2>(b.xy);
	float m = max(rb.x, 0.0) + max(rb.y, 0.0) + 1.0;
	float4 t = float4(tr);
	return all(r.xy + m <= t.xy) && all(r.zw - m >= t.zw);
}

// Hashes what the command shows in the tile: edges outside it do not count, so a
// panel that changes its size repaints only the tiles at its edges.
static void hash_cmd(thread Hasher& h, const device uint4* cmds, const device uint2* revs, uint ci, uint4 tr) {
	const device uint4* c = cmds + ci * 4;
	uint4 a = c[0], b = c[1], col = c[2], d = c[3];
	if (fills_tile(a, b, d, tr)) {
		hmix(h, 0x66696c6cu);
		hmix(h, col.x); hmix(h, col.y);
		return;
	}
	if (clip_covers(d.xy, tr)) d.xy = uint2(0xffffffffu); // no real clip
	hmix(h, a.x); hmix(h, a.y); hmix(h, a.z); hmix(h, a.w);
	hmix(h, b.x); hmix(h, b.y); hmix(h, b.z); hmix(h, b.w);
	hmix(h, col.x); hmix(h, col.y); hmix(h, col.z); hmix(h, col.w);
	hmix(h, d.x); hmix(h, d.y); hmix(h, d.z); hmix(h, d.w);
	uint info = d.z;
	uint kind = info & 0xffu;
	if (kind == KIND_IMAGE || kind == KIND_GLYPH) {
		uint2 r = revs[info >> 16];
		hmix(h, r.x); hmix(h, r.y);
	}
}

// One thread per tile. Hashes the tile's ordered command contents (plus texture
// revisions), compares with last frame and appends changed tiles to the dirty list.
kernel void tile_hash(constant Uniforms& u           [[buffer(B_UNIFORMS)]],
                      const device uint4* cmds       [[buffer(B_CMDS)]],
                      const device ushort4* bounds   [[buffer(B_BOUNDS)]],
                      const device uint2* revs       [[buffer(B_REVS)]],
                      const device uint* region_bits [[buffer(B_REGION_BITS)]],
                      const device uint* tile_lists  [[buffer(B_TILE_LISTS)]],
                      const device uint* tile_counts [[buffer(B_TILE_COUNTS)]],
                      device uint2* tile_hashes      [[buffer(B_TILE_HASHES)]],
                      device uint* tile_frame        [[buffer(B_TILE_FRAME)]],
                      device uint* tile_under        [[buffer(B_TILE_UNDER)]],
                      device uint* dirty_list        [[buffer(B_DIRTY)]],
                      device Counters* counters      [[buffer(B_COUNTERS)]],
                      uint gid                       [[thread_position_in_grid]],
                      uint lane                      [[thread_index_in_simdgroup]]) {
	uint total = u.tiles.x * u.tiles.y;
	bool live = gid < total;
	bool changed = false;
	bool paint = false;
	if (live) {
		uint2 tile = uint2(gid % u.tiles.x, gid / u.tiles.x);
		Hasher h = {u.seed.x ^ (tile.x * 0x9e3779b1u), u.seed.y ^ (tile.y * 0x7feb352du)};
		uint count = tile_counts[gid];
		// The underlay is the top command: the composite paints its pixels, so the
		// tile hash leaves it out (a new uv or revision repaints no tile).
		bool under = u.under != NO_UNDER && count > 0 && count <= TILE_CAP &&
		             tile_lists[gid * TILE_CAP + count - 1] == u.under;
		uint4 tr = tile_rect(tile);
		if (count <= TILE_CAP) {
			uint n = under ? count - 1 : count;
			// Nothing shows below the last opaque fill (outside a fading group, whose
			// opacity applies to it): the hash and the paint start there.
			uint first = 0, fill = 0;
			bool group = false;
			for (uint i = 0; i < n; i++) {
				const device uint4* c = cmds + tile_lists[gid * TILE_CAP + i] * 4;
				uint4 d = c[3];
				uint kind = d.z & 0xffu;
				if (kind == KIND_BEGIN) group = true;
				else if (kind == KIND_END) group = false;
				else if (kind == KIND_RECT && !group && as_type<half2>(c[2].y).y >= half(OPAQUE) && fills_tile(c[0], c[1], d, tr)) {
					first = i;
					fill = 1;
				}
			}
			for (uint i = first; i < n; i++) hash_cmd(h, cmds, revs, tile_lists[gid * TILE_CAP + i], tr);
			if (under) hmix(h, 0x756e6472u);
			hmix(h, n - first);
			tile_under[gid] = (under ? UNDER_TOP : 0u) | (fill ? UNDER_FILL : 0u) | first << UNDER_FIRST;
		} else {
			// Overflow: walk the coarse region list, same order as the full tile list.
			tile_under[gid] = 0;
			uint2 region = tile / TILES_PER_REGION;
			const device uint* bits = region_bits + (region.y * u.regions.x + region.x) * u.words;
			for (uint wi = 0; wi < u.words; wi++) {
				for (uint w = bits[wi]; w != 0; w &= w - 1) {
					uint ci = wi * 32 + ctz(w);
					if (overlaps(bounds[ci], tr)) hash_cmd(h, cmds, revs, ci, tr);
				}
			}
			hmix(h, count);
		}
		uint2 hv = uint2(fmix(h.a), fmix(h.b));
		uint2 prev = tile_hashes[gid];
		changed = any(prev != hv);
		paint = changed || u.force != 0;
		if (changed) tile_hashes[gid] = hv;
		if (paint) tile_frame[gid] = u.frame;
	}

	uint n = simd_sum(paint ? 1u : 0u);
	uint at = simd_prefix_exclusive_sum(paint ? 1u : 0u);
	uint base = 0;
	if (lane == 0 && n > 0) base = atomic_fetch_add_explicit(&counters->args[0], n, memory_order_relaxed);
	base = simd_broadcast(base, 0);
	if (paint) dirty_list[base + at] = gid;
	uint nc = simd_sum(changed ? 1u : 0u);
	if (lane == 0 && nc > 0) atomic_fetch_add_explicit(&counters->dirty, nc, memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Paint

static float3 srgb_to_linear(float3 c) {
	float3 a = abs(c);
	float3 lo = a / 12.92;
	float3 hi = pow((a + 0.055) / 1.055, 2.4);
	return sign(c) * select(hi, lo, a <= 0.04045);
}

static float3 rec709_to_p3(float3 c) {
	return float3(
		dot(float3(0.8224621, 0.1775380, 0.0000000), c),
		dot(float3(0.0331941, 0.9668058, 0.0000000), c),
		dot(float3(0.0170827, 0.0723974, 0.9105199), c));
}

// Exact area of a 1x1 pixel box centered at p inside rect r (x0, y0, x1, y1).
static float box_coverage(float2 p, float4 r) {
	float2 lo = max(p - 0.5, r.xy);
	float2 hi = min(p + 0.5, r.zw);
	float2 d = clamp(hi - lo, 0.0, 1.0);
	return d.x * d.y;
}

static float sd_round_rect(float2 p, float4 r, float radius) {
	float2 c = (r.xy + r.zw) * 0.5;
	float2 h = (r.zw - r.xy) * 0.5;
	radius = min(radius, min(h.x, h.y));
	float2 q = abs(p - c) - h + radius;
	return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;
}

// Square corners use exact box coverage (correct for thin and subpixel rects);
// rounded corners use the SDF with a one pixel ramp.
static float shape_coverage(float2 p, float4 r, float radius) {
	if (r.z <= r.x || r.w <= r.y) return 0.0;
	if (radius < 0.5) return box_coverage(p, r);
	return saturate(0.5 - sd_round_rect(p, r, radius));
}

static float sd_segment(float2 p, float2 a, float2 b) {
	float2 pa = p - a;
	float2 ba = b - a;
	float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
	return length(pa - ba * h);
}

static float sd_triangle(float2 p, float2 p0, float2 p1, float2 p2) {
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

static float4 sample_image(texture2d<float> t, float2 uv, float lod, uint mode) {
	constexpr sampler smp(filter::linear, mip_filter::linear, address::clamp_to_edge);
	float4 c = t.sample(smp, uv, level(lod));
	switch (mode) {
	case MODE_SRGB_HW:
		c.rgb = rec709_to_p3(c.rgb);
		break;
	case MODE_SRGB_ENCODED:
		c.rgb = rec709_to_p3(srgb_to_linear(c.rgb));
		break;
	case MODE_GRAY:
		c = float4(srgb_to_linear(float3(c.r)), 1.0);
		break;
	case MODE_PREMUL_P3:
		return c;
	case MODE_LINEAR_P3:
	default:
		break;
	}
	return float4(c.rgb * c.a, c.a);
}

// Premultiplied color of one command at pixel center p.
static float4 eval_cmd(Cmd c, float2 p, const device Tex_Entry* textures) {
	float clip_cov = box_coverage(p, float4(c.clip) * 0.25);
	if (clip_cov <= 0.0) return float4(0.0);
	float4 col = float4(c.color);
	uint kind = c.info & 0xffu;

	switch (kind) {
	case KIND_RECT: {
		float co = shape_coverage(p, c.a, c.b.x);
		float bw = c.b.y;
		if (bw <= 0.0) return col * (co * clip_cov);
		float4 inner = c.a + float4(bw, bw, -bw, -bw);
		float ci = min(shape_coverage(p, inner, max(c.b.x - bw, 0.0)), co);
		return (col * ci + float4(c.color2) * (co - ci)) * clip_cov;
	}
	case KIND_CIRCLE: {
		float d = length(p - c.a.xy);
		float co = saturate(0.5 - (d - c.a.z));
		float bw = c.a.w;
		if (bw <= 0.0) return col * (co * clip_cov);
		float ci = min(saturate(0.5 - (d - max(c.a.z - bw, 0.0))), co);
		return (col * ci + float4(c.color2) * (co - ci)) * clip_cov;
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
		// Half-open pixel-center test so adjacent segments partition pixels with no seams.
		if (p.x < x0 || p.x >= x1) return float4(0.0);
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
		float2 size = max(c.a.zw - c.a.xy, float2(1e-4));
		float2 uv = mix(c.b.xy, c.b.zw, (p - c.a.xy) / size);
		texture2d<float> tex = textures[c.info >> 16].tex;
		if (kind == KIND_GLYPH) {
			constexpr sampler smp(filter::linear, address::clamp_to_edge);
			float cov = saturate(tex.sample(smp, uv, level(0.0)).r);
			// Linear-space blending makes dark text on light backgrounds look thin.
			// Push coverage toward what sRGB-space blending gives, more for dark text.
			float a = mix(1.0 - pow(1.0 - cov, 1.8), pow(cov, 1.25), c.param);
			return col * (a * box_coverage(p, c.a) * clip_cov);
		}
		// Compute kernels have no derivatives: the lod comes from the texel/pixel ratio.
		float2 texels = abs(c.b.zw - c.b.xy) * float2(tex.get_width(), tex.get_height()) / size;
		float lod = max(log2(max(texels.x, texels.y)), 0.0);
		float4 s = sample_image(tex, uv, lod, (c.info >> 8) & 0xffu);
		return s * col * (shape_coverage(p, c.a, c.param) * clip_cov);
	}
	}
	return float4(0.0);
}

// Front-to-back state of one pixel. Commands come in reverse draw order, so an
// alpha barrier is entered at its END and closed at its BEGIN, where the group
// result is composited with the group opacity.
struct Pixel {
	float4 acc;
	float4 group;
	bool   in_group;
	bool   group_full;
};

// Returns false when the pixel is opaque and nothing below can show.
static bool pixel_step(thread Pixel& px, Cmd c, float2 p, const device Tex_Entry* textures) {
	uint kind = c.info & 0xffu;
	if (kind == KIND_END) {
		px.in_group = true;
		px.group_full = false;
		px.group = float4(0.0);
		return true;
	}
	if (kind == KIND_BEGIN) {
		if (!px.in_group) return true;
		px.in_group = false;
		px.acc += (1.0 - px.acc.a) * px.group * c.param;
		return px.acc.a < OPAQUE;
	}
	if (px.in_group) {
		if (px.group_full) return true;
		float4 s = eval_cmd(c, p, textures);
		px.group += (1.0 - px.group.a) * s;
		px.group_full = px.group.a >= OPAQUE;
		return true;
	}
	float4 s = eval_cmd(c, p, textures);
	px.acc += (1.0 - px.acc.a) * s;
	return px.acc.a < OPAQUE;
}

static bool pixel_in(ushort4 b, uint2 pix) {
	return pix.x >= b.x && pix.x < b.z && pix.y >= b.y && pix.y < b.w;
}

// One threadgroup per dirty tile, one thread per pixel.
kernel void paint(constant Uniforms& u                [[buffer(B_UNIFORMS)]],
                  const device Cmd* cmds              [[buffer(B_CMDS)]],
                  const device ushort4* bounds        [[buffer(B_BOUNDS)]],
                  const device uint* region_bits      [[buffer(B_REGION_BITS)]],
                  const device uint* tile_lists       [[buffer(B_TILE_LISTS)]],
                  const device uint* tile_counts      [[buffer(B_TILE_COUNTS)]],
                  const device uint* tile_under       [[buffer(B_TILE_UNDER)]],
                  const device uint* dirty_list       [[buffer(B_DIRTY)]],
                  const device Tex_Entry* textures    [[buffer(B_TEXTURES)]],
                  texture2d<half, access::write> out  [[texture(0)]],
                  uint2 group2                        [[threadgroup_position_in_grid]],
                  uint2 local                         [[thread_position_in_threadgroup]],
                  uint tid                            [[thread_index_in_threadgroup]]) {
	threadgroup Cmd     tcmd[TILE_CAP];
	threadgroup ushort4 tbnd[TILE_CAP];

	uint t = dirty_list[group2.x];
	uint2 tile = uint2(t % u.tiles.x, t / u.tiles.x);
	uint2 pix = tile * TILE + local;
	float2 p = float2(pix) + 0.5;
	// Without the underlay on top: the composite paints its pixels (composite_fs).
	uint top = tile_under[t];
	uint count = tile_counts[t] - (top & UNDER_TOP);
	Pixel px = {float4(0.0), float4(0.0), false, false};

	if (count <= TILE_CAP) {
		uint first = top >> UNDER_FIRST;
		bool fill = (top & UNDER_FILL) != 0;
		count -= first;
		if (tid < count) {
			uint ci = tile_lists[t * TILE_CAP + first + tid];
			tcmd[tid] = cmds[ci];
			tbnd[tid] = bounds[ci];
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		for (int i = int(count) - 1; i >= 0; i--) {
			if (i == 0 && fill) { // as eval_cmd with full coverage
				px.acc += (1.0 - px.acc.a) * float4(tcmd[0].color);
				break;
			}
			uint kind = tcmd[i].info & 0xffu;
			if (kind < KIND_BEGIN && !pixel_in(tbnd[i], pix)) continue;
			if (!pixel_step(px, tcmd[i], p, textures)) break;
		}
	} else {
		uint4 tr = tile_rect(tile);
		uint2 region = tile / TILES_PER_REGION;
		const device uint* bits = region_bits + (region.y * u.regions.x + region.x) * u.words;
		bool done = false;
		for (int wi = int(u.words) - 1; wi >= 0 && !done; wi--) {
			for (uint w = bits[wi]; w != 0 && !done;) {
				uint bit = 31 - clz(w);
				w &= ~(1u << bit);
				uint ci = uint(wi) * 32 + bit;
				ushort4 b = bounds[ci];
				if (!overlaps(b, tr)) continue;
				uint kind = cmds[ci].info & 0xffu;
				if (kind < KIND_BEGIN && !pixel_in(b, pix)) continue;
				done = !pixel_step(px, cmds[ci], p, textures);
			}
		}
	}

	px.acc += (1.0 - px.acc.a) * u.clear;
	if (all(pix < u.size)) out.write(half4(px.acc), pix);
}

// ---------------------------------------------------------------------------
// Composite

struct VOut {
	float4 pos [[position]];
};

vertex VOut composite_vs(uint vid [[vertex_id]]) {
	float2 uv = float2(float((vid << 1) & 2u), float(vid & 2u));
	VOut o;
	o.pos = float4(uv * 2.0 - 1.0, 0.0, 1.0);
	return o;
}

// Copies the persistent UI texture. In the underlay's pixels of a tile where it is the
// top command, paints the pixel as paint would: the underlay, then the commands under
// it in the tile list, then the clear color. With show_dirty, recently painted tiles
// get a fading tint.
fragment half4 composite_fs(VOut in                          [[stage_in]],
                            texture2d<half> ui               [[texture(0)]],
                            constant Uniforms& u             [[buffer(B_UNIFORMS)]],
                            const device Cmd* cmds           [[buffer(B_CMDS)]],
                            const device ushort4* bounds     [[buffer(B_BOUNDS)]],
                            const device uint* tile_lists    [[buffer(B_TILE_LISTS)]],
                            const device uint* tile_counts   [[buffer(B_TILE_COUNTS)]],
                            const device uint* tile_frame    [[buffer(B_TILE_FRAME)]],
                            const device uint* tile_under    [[buffer(B_TILE_UNDER)]],
                            const device Tex_Entry* textures [[buffer(B_TEXTURES)]]) {
	uint2 pix = uint2(in.pos.xy);
	uint2 tile = pix / TILE;
	uint t = tile.y * u.tiles.x + tile.x;
	half4 c;
	if (u.under != NO_UNDER && (tile_under[t] & UNDER_TOP) != 0u && pixel_in(bounds[u.under], pix)) {
		float2 p = float2(pix) + 0.5;
		Pixel px = {float4(0.0), float4(0.0), false, false};
		if (pixel_step(px, cmds[u.under], p, textures)) {
			for (int i = int(tile_counts[t]) - 2; i >= 0; i--) {
				uint ci = tile_lists[t * TILE_CAP + uint(i)];
				uint kind = cmds[ci].info & 0xffu;
				if (kind < KIND_BEGIN && !pixel_in(bounds[ci], pix)) continue;
				if (!pixel_step(px, cmds[ci], p, textures)) break;
			}
		}
		px.acc += (1.0 - px.acc.a) * u.clear;
		c = half4(px.acc);
	} else {
		c = ui.read(pix);
	}
	if (u.show_dirty != 0) {
		uint age = u.frame - tile_frame[tile.y * u.tiles.x + tile.x];
		if (age < 30) {
			half k = half(0.45 * (1.0 - float(age) / 30.0));
			c.rgb = mix(c.rgb, half3(1.0, 0.1, 0.6) * c.a, k);
			bool edge = (pix.x % TILE) == 0 || (pix.y % TILE) == 0;
			if (edge) c = mix(c, half4(1.0, 0.2, 0.7, 1.0), k);
		}
	}
	return c;
}
