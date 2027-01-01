// GPU raw preparation: AHD demosaic, highlight blend and camera -> linear
// Rec.2020 conversion, writing the develop source texture directly.
//
// The AHD demosaic and the highlight blend are ported from LibRaw 0.22.2
// (https://github.com/LibRaw/LibRaw), Copyright 2008-2025 LibRaw LLC, which
// uses code from dcraw.c, Copyright 1997-2018 Dave Coffin. The AHD algorithm
// is from K. Hirakawa, T. W. Parks and P. Lee, "Adaptive Homogeneity-Directed
// Demosaicing Algorithm" (2005).
//
// This file is licensed under the Common Development and Distribution License
// (CDDL) Version 1.0. See LICENSES/CDDL-1.0.txt. The rest of Ghest is MIT.
#include <metal_stdlib>
using namespace metal;

// The frame in tiles. All steps of a tile run in one threadgroup and its memory, so only the
// Bayer values and the result go through the main memory. A tile makes TILE_OUT x TILE_OUT
// pixels: the homogeneity sum needs one more pixel on each side, its Lab differences one more,
// and the interpolation three more Bayer values.
constant int TILE = 32;
constant int TILE_OUT = 28;
constant int TILE_BAYER = 38;

struct Raw_Uniforms {
	int  width, height, out_y0, clip;
	uint filters;
	uint pad[3];
	float4 xyz_cam[3];
	float4 out_cam[3];
	float4 to_2020[3];
};

static inline int raw_fcol(uint filters, int row, int col) {
	return int((filters >> ((((uint(row) << 1) & 14u) | (uint(col) & 1u)) << 1)) & 3u);
}

static inline int raw_clip(int x) {
	return x < 0 ? 0 : (x > 65535 ? 65535 : x);
}

static inline int raw_ulim(int x, int y, int z) {
	if (y < z) return x < y ? y : (x > z ? z : x);
	return x < z ? z : (x > y ? y : x);
}

static inline float raw_cbrt(int i) {
	float r = float(i) / 65535.0f;
	return r > 0.008856f ? pow(r, 1.0f / 3.0f) : 7.787f * r + 16.0f / 116.0f;
}

// Green at a red or blue value, along a row (step 1) or a column (step TILE_BAYER).
static inline int raw_green(threadgroup const ushort* b, int i, int step) {
	int g0 = int(b[i - step]), g1 = int(b[i + step]);
	int val = ((g0 + int(b[i]) + g1) * 2 - int(b[i - 2 * step]) - int(b[i + 2 * step])) >> 2;
	return raw_ulim(val, g0, g1);
}

// All colors of a pixel with the greens of one direction. below: the color of the next row when
// the pixel is green.
static inline int3 raw_interpolate(threadgroup const ushort* b, int i, int step, int color, int below) {
	const int S = TILE_BAYER;
	int3 rgb;
	if (color == 1) {
		int pg = int(b[i]);
		rgb[2 - below] = raw_clip(pg + ((int(b[i - 1]) + int(b[i + 1]) - raw_green(b, i - 1, step) - raw_green(b, i + 1, step)) >> 1));
		rgb[below] = raw_clip(pg + ((int(b[i - S]) + int(b[i + S]) - raw_green(b, i - S, step) - raw_green(b, i + S, step)) >> 1));
		rgb[1] = pg;
	} else {
		int green = raw_green(b, i, step);
		rgb[2 - color] = raw_clip(green + ((int(b[i - S - 1]) + int(b[i - S + 1]) + int(b[i + S - 1]) + int(b[i + S + 1]) -
		                                    raw_green(b, i - S - 1, step) - raw_green(b, i - S + 1, step) -
		                                    raw_green(b, i + S - 1, step) - raw_green(b, i + S + 1, step) + 1) >> 2));
		rgb[1] = green;
		rgb[color] = int(b[i]);
	}
	return rgb;
}

static inline short3 raw_lab(constant Raw_Uniforms& u, int3 rgb) {
	float3 cf = float3(rgb);
	float cb0 = raw_cbrt(raw_clip(int(0.5f + dot(u.xyz_cam[0].xyz, cf))));
	float cb1 = raw_cbrt(raw_clip(int(0.5f + dot(u.xyz_cam[1].xyz, cf))));
	float cb2 = raw_cbrt(raw_clip(int(0.5f + dot(u.xyz_cam[2].xyz, cf))));
	return short3(short(int(64.0f * (116.0f * cb1 - 16.0f))), short(int(64.0f * 500.0f * (cb0 - cb1))), short(int(64.0f * 200.0f * (cb1 - cb2))));
}

// A pixel near the edge of the frame: the average of each color around it.
static int3 raw_edge(device const ushort* bayer, constant Raw_Uniforms& u, int x, int y) {
	int W = u.width, H = u.height;
	int f = raw_fcol(u.filters, y, x);
	int3 sum = 0, cnt = 0;
	for (int dy = -1; dy <= 1; dy++) {
		for (int dx = -1; dx <= 1; dx++) {
			int ny = y + dy, nx = x + dx;
			if (ny < 0 || ny >= H || nx < 0 || nx >= W) continue;
			int fc = raw_fcol(u.filters, ny, nx);
			if (fc > 2) continue;
			sum[fc] += int(bayer[ny * W + nx]);
			cnt[fc] += 1;
		}
	}
	int3 rgb = 0;
	rgb[f] = int(bayer[y * W + x]);
	for (int c = 0; c < 3; c++)
		if (c != f && cnt[c] > 0) rgb[c] = sum[c] / cnt[c];
	return rgb;
}

// Highlight blend and camera matrix: 16-bit linear ProPhoto.
static float3 raw_finish(constant Raw_Uniforms& u, int3 rgb) {
	if (rgb[0] > u.clip || rgb[1] > u.clip || rgb[2] > u.clip) {
		float3 cam0 = float3(float(rgb[0]), float(rgb[1]), float(rgb[2]));
		float3 cam1 = min(cam0, float(u.clip));
		float3 lab0;
		float3 lab1;
		lab0.x = cam0.x + cam0.y + cam0.z;
		lab0.y = 1.7320508f * (cam0.x - cam0.y);
		lab0.z = -cam0.x - cam0.y + 2.0f * cam0.z;
		lab1.x = cam1.x + cam1.y + cam1.z;
		lab1.y = 1.7320508f * (cam1.x - cam1.y);
		lab1.z = -cam1.x - cam1.y + 2.0f * cam1.z;
		float sum0 = lab0.y * lab0.y + lab0.z * lab0.z;
		float sum1 = lab1.y * lab1.y + lab1.z * lab1.z;
		float chratio = sum0 > 0.0f ? sqrt(sum1 / sum0) : 0.0f;
		lab0.y *= chratio;
		lab0.z *= chratio;
		float o0 = lab0.x + 0.8660254f * lab0.y - 0.5f * lab0.z;
		float o1 = lab0.x - 0.8660254f * lab0.y - 0.5f * lab0.z;
		float o2 = lab0.x + lab0.z;
		rgb[0] = int(clamp(o0 / 3.0f, 0.0f, 65535.0f));
		rgb[1] = int(clamp(o1 / 3.0f, 0.0f, 65535.0f));
		rgb[2] = int(clamp(o2 / 3.0f, 0.0f, 65535.0f));
	}

	float3 c16 = float3(float(rgb[0]), float(rgb[1]), float(rgb[2]));
	float3 pp = float3(dot(u.out_cam[0].xyz, c16), dot(u.out_cam[1].xyz, c16), dot(u.out_cam[2].xyz, c16));
	return clamp(trunc(pp), 0.0f, 65535.0f);
}

// The pixel at of this thread. False: it belongs to another tile or is outside of the frame.
static bool raw_tile(device const ushort* bayer, constant Raw_Uniforms& u, threadgroup ushort* b, threadgroup short3* lab, threadgroup ushort* homo,
                     uint2 group, uint2 local, thread int2& at, thread int3& rgb) {
	const int W = u.width, H = u.height;
	const int S = TILE_BAYER, N = TILE * TILE;
	const int2 out0 = int2(int(group.x) * TILE_OUT, u.out_y0 + int(group.y) * TILE_OUT);
	const int2 p = int2(local);
	const int li = p.y * TILE + p.x;
	for (int k = li; k < S * S; k += N) {
		int2 q = out0 - 5 + int2(k % S, k / S);
		b[k] = q.x >= 0 && q.x < W && q.y >= 0 && q.y < H ? bayer[q.y * W + q.x] : ushort(0);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	at = out0 - 2 + p;
	int3 est[2] = {int3(0), int3(0)};
	if (all(at >= 3) && at.x <= W - 4 && at.y <= H - 4) {
		int i = (p.y + 3) * S + p.x + 3;
		int color = raw_fcol(u.filters, at.y, at.x);
		int below = raw_fcol(u.filters, at.y + 1, at.x);
		est[0] = raw_interpolate(b, i, 1, color, below);
		est[1] = raw_interpolate(b, i, S, color, below);
	}
	lab[li] = raw_lab(u, est[0]);
	lab[li + N] = raw_lab(u, est[1]);
	threadgroup_barrier(mem_flags::mem_threadgroup);

	// How many of the four neighbors are alike: one count for each direction, 8 bits each.
	ushort alike = 0;
	if (all(p >= 1) && all(p < TILE - 1) && all(at >= 4) && at.x <= W - 5 && at.y <= H - 5) {
		const int off[4] = {-1, 1, -TILE, TILE};
		int4 dl[2], dab[2];
		for (int dir = 0; dir < 2; dir++) {
			int3 c = int3(lab[li + dir * N]);
			for (int i = 0; i < 4; i++) {
				int3 d = c - int3(lab[li + dir * N + off[i]]);
				dl[dir][i] = abs(d.x);
				dab[dir][i] = d.y * d.y + d.z * d.z;
			}
		}
		int leps = min(max(dl[0][0], dl[0][1]), max(dl[1][2], dl[1][3]));
		int abeps = min(max(dab[0][0], dab[0][1]), max(dab[1][2], dab[1][3]));
		for (int dir = 0; dir < 2; dir++)
			for (int i = 0; i < 4; i++)
				if (dl[dir][i] <= leps && dab[dir][i] <= abeps) alike += dir == 0 ? 1 : 256;
	}
	homo[li] = alike;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (any(p < 2) || any(p >= TILE - 2) || at.x >= W || at.y >= H) return false;
	if (any(at < 5) || at.x >= W - 5 || at.y >= H - 5) {
		rgb = raw_edge(bayer, u, at.x, at.y);
		return true;
	}
	int sum = 0;
	for (int dy = -1; dy <= 1; dy++)
		for (int dx = -1; dx <= 1; dx++) sum += int(homo[li + dy * TILE + dx]);
	int hm0 = sum & 255, hm1 = sum >> 8;
	rgb = hm0 == hm1 ? (est[0] + est[1]) >> 1 : est[hm1 > hm0 ? 1 : 0];
	return true;
}

// Into the source texture of develop: linear Rec.2020.
[[max_total_threads_per_threadgroup(1024)]]
kernel void raw_ahd(device const ushort* bayer [[buffer(0)]],
                    constant Raw_Uniforms& u [[buffer(1)]],
                    texture2d<half, access::write> dst [[texture(0)]],
                    uint2 group [[threadgroup_position_in_grid]],
                    uint2 local [[thread_position_in_threadgroup]]) {
	threadgroup ushort b[TILE_BAYER * TILE_BAYER];
	threadgroup short3 lab[TILE * TILE * 2];
	threadgroup ushort homo[TILE * TILE];
	int2 at;
	int3 rgb;
	if (!raw_tile(bayer, u, b, lab, homo, group, local, at, rgb)) return;
	float3 q = raw_finish(u, rgb) / 65535.0f;
	float3 out = float3(dot(u.to_2020[0].xyz, q), dot(u.to_2020[1].xyz, q), dot(u.to_2020[2].xyz, q));
	dst.write(half4(half3(out), 1.0h), uint2(at));
}

// Into a buffer: RGBA16 linear ProPhoto.
[[max_total_threads_per_threadgroup(1024)]]
kernel void raw_ahd_rgb(device const ushort* bayer [[buffer(0)]],
                        constant Raw_Uniforms& u [[buffer(1)]],
                        device ushort4* dst [[buffer(2)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint2 local [[thread_position_in_threadgroup]]) {
	threadgroup ushort b[TILE_BAYER * TILE_BAYER];
	threadgroup short3 lab[TILE * TILE * 2];
	threadgroup ushort homo[TILE * TILE];
	int2 at;
	int3 rgb;
	if (!raw_tile(bayer, u, b, lab, homo, group, local, at, rgb)) return;
	dst[at.y * u.width + at.x] = ushort4(ushort3(raw_finish(u, rgb)), 65535);
}
