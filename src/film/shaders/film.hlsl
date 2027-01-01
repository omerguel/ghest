// Ghest film engine, colour stages: HLSL (cs_5_0) port of film.metal for
// Windows (winmetal). Keep both files in step; comments on the model are in
// film.metal. Layer order B, G, R in xyz; dye order Y, M, C.
//
// Bindings (src/winmetal/CONTRACT.md): setBytes(i) = cbuffer b<i> (float
// arrays as ByteAddressBuffer t<i>), setBuffer(i) = ByteAddressBuffer t<i> /
// RWByteAddressBuffer u<i>, setTexture(i) = t<32+i> / u<32+i>.
// Differences from Metal:
// - half textures are RGBA16Float, the math is float; threadgroup tiles keep
//   half values (packed with f32tof16) as on Metal.
// - coef_fit: one 32 wide group per texel, groupshared sums (no simd_sum).
// - the prior logits (z0) are half-rounded floats, 4 bytes each.
// - dir_warp stores C(L) in the second half of xs; dir_invert reads it there
//   (no typed loads from the RGBA16F curves it writes).

cbuffer WM_Dispatch : register(b13) {
	uint3 wm_grid;
	uint wm_pad0;
	uint3 wm_groups;
	uint wm_pad1;
};

#define NL 81
#define COEF_N 128
#define CURVE_N 4096
#define LUT_N 65

SamplerState lin_smp : register(s8); // built-in linear clamp

float exp10f(float x) { return exp2(x * 3.3219280949); }
float3 exp10f(float3 x) { return exp2(x * 3.3219280949); }
float log10f(float x) { return log2(x) * 0.30102999566; }
float3 log10f(float3 x) { return log2(x) * 0.30102999566; }

uint2 pack_h4(float4 v) { return uint2(f32tof16(v.x) | (f32tof16(v.y) << 16), f32tof16(v.z) | (f32tof16(v.w) << 16)); }
float4 unpack_h4(uint2 p) { return float4(f16tof32(p.x), f16tof32(p.x >> 16), f16tof32(p.y), f16tof32(p.y >> 16)); }
float3 round_h3(float3 v) { return f16tof32(f32tof16(v)); }

uint2 tdim(Texture2D<float4> t) { uint w, h; t.GetDimensions(w, h); return uint2(w, h); }
uint2 rwdim(RWTexture2D<float4> t) { uint w, h; t.GetDimensions(w, h); return uint2(w, h); }

// Spectra (setBuffer 0, ByteAddressBuffer): float offsets of engine.blood GPU_Spectra.
#define SP_CMF 0
#define SP_D65 243
#define SP_SCENE 324
#define SP_LAMP 405
#define SP_VIEW 486
#define SP_SCANNER 567
#define SP_NEG 810
#define SP_PRT 1377
// Within a stock: sens 0, dye 243, dmin 486.

ByteAddressBuffer spectra : register(t0);
float spf(uint i) { return asfloat(spectra.Load(i * 4)); }
float sp_cmf(uint j, uint k) { return spf(SP_CMF + j * NL + k); }
float sp_scanner(uint j, uint k) { return spf(SP_SCANNER + j * NL + k); }
float st_sens(uint base, uint j, uint k) { return spf(base + j * NL + k); }
float st_dye(uint base, uint j, uint k) { return spf(base + 243 + j * NL + k); }
float st_dmin(uint base, uint k) { return spf(base + 486 + k); }

struct Build_Uniforms {
	float4 rgb_from_xyz[3]; // white-normalized: flat reflectance 1 under D65 -> (1, 1, 1)
	float4 k;               // exposure table scale per layer
	float4 lo;              // 3D LUT domain lower corner
	float4 scale;           // 3D LUT domain: index = (c - lo) * scale
	float4 dir_m[3];        // receiver i: corr_i = dot(dir_m[i].xyz, Q)
	float4 qmax;
	float2 curve_dom;       // lo, step
	uint   which;           // 0 negative / camera stock, 1 print stock
	uint   mono;
	uint   reversal;
	uint3  _pad;
};
cbuffer Build_CB : register(b1) { Build_Uniforms bu; };

float sigmoid(float z) { return 0.5 + 0.5 * z * rsqrt(1.0 + z * z); }

// ---------------------------------------------------------------------------
// Natural reflectance prior (upsample.blood), engine.blood GPU_Prior layout.

#define PRIOR_N 8
#define PRIOR_K 9 // clusters with the skin cluster (slot PRIOR_N)
#define PRIOR_TAU 0.04
#define PRIOR_FLAT 0.02
#define PRIOR_NEUTRAL 0.1

ByteAddressBuffer prior : register(t1);
float4 pr_sel(uint i) { return asfloat(prior.Load4(i * 16)); }
float4 pr_xyz_rgb(uint r) { return asfloat(prior.Load4(128 + r * 16)); }
float4 pr_mrgb(uint k) { return asfloat(prior.Load4(176 + k * 16)); }
float4 pr_minv(uint k, uint r) { return asfloat(prior.Load4(304 + (k * 3 + r) * 16)); }
float pr_mean(uint k, uint i) { return asfloat(prior.Load(688 + (k * NL + i) * 4)); }
float pr_basis(uint k, uint j, uint i) { return asfloat(prior.Load(3280 + ((k * 3 + j) * NL + i) * 4)); }
float pr_dev(uint i) { return asfloat(prior.Load(11056 + i * 4)); }
uint pr_n_sel() { return prior.Load(11380); }
uint pr_n() { return prior.Load(11384); }
float4 pr_skin_mrgb() { return asfloat(prior.Load4(11408)); }
float4 pr_skin_minv(uint r) { return asfloat(prior.Load4(11424 + r * 16)); }
float pr_skin_mean(uint i) { return asfloat(prior.Load(11472 + i * 4)); }
float pr_skin_basis(uint j, uint i) { return asfloat(prior.Load(11796 + (j * NL + i) * 4)); }
float4 pr_skin_mu() { return asfloat(prior.Load4(12768)); }   // xy mean, inner, outer (outer 0: none)
float4 pr_skin_icov() { return asfloat(prior.Load4(12784)); } // a, b, c of the inverse xy covariance
float4 pr_skin_gate() { return asfloat(prior.Load4(12800)); } // distance from white: skin weight 0, full

float fit_brightness(float3 b) {
	float e = saturate((1.0 / 3.0 - min(b.x, min(b.y, b.z))) * 3.0);
	return 0.8 - 0.55 * e;
}

void prior_weights(float3 b, out float w[PRIOR_K], out float3 a[PRIOR_K], out float nf) {
	float t = saturate((length(b - 1.0 / 3.0) - PRIOR_FLAT) / (PRIOR_NEUTRAL - PRIOR_FLAT));
	nf = 1.0 - t * t * (3.0 - 2.0 * t);
	float3 rgb = b * fit_brightness(b);
	float3 xyz = float3(dot(pr_xyz_rgb(0).xyz, rgb), dot(pr_xyz_rgb(1).xyz, rgb), dot(pr_xyz_rgb(2).xyz, rgb));
	float2 xy = xyz.xy / max(xyz.x + xyz.y + xyz.z, 1e-12);
	float node[PRIOR_N];
	[unroll] for (uint k = 0; k < PRIOR_K; k++) {
		if (k < PRIOR_N) node[k] = 0.0;
		w[k] = 0.0;
		a[k] = 0.0;
	}
	node[0] = 1.0;
	uint n_sel = pr_n_sel();
	for (uint i = 0; i < n_sel; i++) {
		if (node[i] == 0.0) continue;
		float4 r = pr_sel(i);
		float s = 1.0 / (1.0 + exp(-(xy[int(r.y)] - r.x) / PRIOR_TAU));
		float q0 = node[i] * (1.0 - s), q1 = node[i] * s;
		if (r.z < 0.0) node[int(-r.z)] += q0; else w[int(r.z)] += q0;
		if (r.w < 0.0) node[int(-r.w)] += q1; else w[int(r.w)] += q1;
	}
	uint n = pr_n();
	for (uint k2 = 0; k2 < n; k2++) {
		if (w[k2] < 1e-6) continue;
		float3 d = rgb - pr_mrgb(k2).xyz;
		a[k2] = float3(dot(pr_minv(k2, 0).xyz, d), dot(pr_minv(k2, 1).xyz, d), dot(pr_minv(k2, 2).xyz, d));
	}
	float4 mu = pr_skin_mu();
	if (mu.w > mu.z) {
		float4 ic = pr_skin_icov();
		float2 e = xy - mu.xy;
		float m = sqrt(max(ic.x * e.x * e.x + 2.0 * ic.y * e.x * e.y + ic.z * e.y * e.y, 0.0));
		float t = saturate((m - mu.z) / (mu.w - mu.z));
		float4 sg = pr_skin_gate();
		float g = saturate((length(b - 1.0 / 3.0) - sg.x) / (sg.y - sg.x));
		float sw = (1.0 - t * t * (3.0 - 2.0 * t)) * g * g * (3.0 - 2.0 * g); // only as saturated as skin
		for (uint k3 = 0; k3 < n; k3++) w[k3] *= 1.0 - sw;
		w[PRIOR_N] = sw;
		float3 d = rgb - pr_skin_mrgb().xyz;
		a[PRIOR_N] = float3(dot(pr_skin_minv(0).xyz, d), dot(pr_skin_minv(1).xyz, d), dot(pr_skin_minv(2).xyz, d));
	}
}

float prior_z(float w[PRIOR_K], float3 a[PRIOR_K], float nf, int i) {
	float r = 0.0;
	uint n = pr_n();
	for (uint k = 0; k < n; k++) {
		if (w[k] < 1e-6) continue;
		r += w[k] * (pr_mean(k, i) + a[k].x * pr_basis(k, 0, i) + a[k].y * pr_basis(k, 1, i) + a[k].z * pr_basis(k, 2, i));
	}
	float3 s = a[PRIOR_N];
	if (w[PRIOR_N] >= 1e-6) r += w[PRIOR_N] * (pr_skin_mean(i) + s.x * pr_skin_basis(0, i) + s.y * pr_skin_basis(1, i) + s.z * pr_skin_basis(2, i));
	r /= 1.0 + nf * pr_dev(i);
	float u = 2.0 * clamp(r, 1e-3, 1.0 - 1e-3) - 1.0;
	return u * rsqrt(1.0 - u * u);
}

// ---------------------------------------------------------------------------
// Coefficient table (film.metal coef_fit). One group of 32 threads per texel;
// lane = thread x. Every lane runs the same fit with the summed values, so
// control flow is uniform in the group.

#define LANE_BANDS 3 // ceil(NL / 32)

cbuffer Coef_W : register(b0) { float4 cw[NL]; };
RWByteAddressBuffer z0_out : register(u2);
cbuffer Coef_Row : register(b3) { uint coef_row0; };
RWTexture2D<float4> coef_out : register(u32);

groupshared float cf_red[12][32];

// Sum of v over the 32 lanes, the same result in every lane.
void lane_sum(uint lane, inout float3 rgb, inout float3 j0, inout float3 j1, inout float3 j2) {
	cf_red[0][lane] = rgb.x; cf_red[1][lane] = rgb.y; cf_red[2][lane] = rgb.z;
	cf_red[3][lane] = j0.x; cf_red[4][lane] = j0.y; cf_red[5][lane] = j0.z;
	cf_red[6][lane] = j1.x; cf_red[7][lane] = j1.y; cf_red[8][lane] = j1.z;
	cf_red[9][lane] = j2.x; cf_red[10][lane] = j2.y; cf_red[11][lane] = j2.z;
	GroupMemoryBarrierWithGroupSync();
	[loop] for (uint s = 16; s > 0; s >>= 1) {
		if (lane < s) {
			[unroll] for (uint v = 0; v < 12; v++) cf_red[v][lane] += cf_red[v][lane + s];
		}
		GroupMemoryBarrierWithGroupSync();
	}
	rgb = float3(cf_red[0][0], cf_red[1][0], cf_red[2][0]);
	j0 = float3(cf_red[3][0], cf_red[4][0], cf_red[5][0]);
	j1 = float3(cf_red[6][0], cf_red[7][0], cf_red[8][0]);
	j2 = float3(cf_red[9][0], cf_red[10][0], cf_red[11][0]);
	GroupMemoryBarrierWithGroupSync();
}

// J rows: J[j][m] = d rgb_j / d c_m (Metal float3x3 columns J[0..2]).
void refl_rgb(float3 c, float z0[LANE_BANDS], uint lane, out float3 rgb, out float3 J0, out float3 J1, out float3 J2) {
	rgb = 0.0;
	J0 = 0.0; J1 = 0.0; J2 = 0.0;
	[unroll] for (int j = 0; j < LANE_BANDS; j++) {
		int i = int(lane) + 32 * j;
		if (i < NL) {
			float x = float(i) * (1.0 / float(NL - 1));
			float z = z0[j] + (c.x * x + c.y) * x + c.z;
			float r = rsqrt(1.0 + z * z);
			float S = 0.5 + 0.5 * z * r;
			float3 g = (0.5 * r * r * r) * float3(x * x, x, 1.0); // d S / d c
			float3 wi = cw[i].xyz;
			rgb += S * wi;
			J0 += g * wi.x;
			J1 += g * wi.y;
			J2 += g * wi.z;
		}
	}
	lane_sum(lane, rgb, J0, J1, J2);
}

// Residual and its Jacobian (rows of Jr: residual components; columns: c_m).
float3 fit_residual(float3 c, float3 target, float st, float z0[LANE_BANDS], uint lane, out float3x3 Jr) {
	float3 rgb, J0, J1, J2;
	refl_rgb(c, z0, lane, rgb, J0, J1, J2);
	float S = max(rgb.x + rgb.y + rgb.z, 1e-6);
	float3 dS = J0 + J1 + J2;
	const float wb = 0.05;
	float3 r = float3(rgb.x / S - target.x, rgb.y / S - target.y, wb * (log(S) - log(st)));
	float3 d0 = (J0 * S - rgb.x * dS) / (S * S);
	float3 d1 = (J1 * S - rgb.y * dS) / (S * S);
	float3 d2 = wb * dS / S;
	// Metal: Jr = float3x3(columns (d0.x, d1.x, d2.x), ...): column m = d r / d c_m,
	// so row k of the matrix is (d_k.x, d_k.y, d_k.z).
	Jr = float3x3(d0, d1, d2);
	return r;
}

float3 texel_chromaticity(uint2 gid) {
	float sr = float(gid.x) / float(COEF_N - 1);
	float tg = float(gid.y) / float(COEF_N - 1);
	return float3(sr * (1.0 - tg), sr * tg, 1.0 - sr);
}

[numthreads(32, 1, 1)]
void coef_fit(uint3 tpos : SV_DispatchThreadID, uint lane : SV_GroupIndex) {
	uint2 gid = uint2(tpos.x / 32, tpos.y + coef_row0);
	// A group is one texel: groups past the table run on a clamped texel and
	// write nothing (no return before the group barriers).
	bool valid = all(gid < uint2(COEF_N, COEF_N)) && tpos.y < wm_grid.y;
	gid = min(gid, uint2(COEF_N - 1, COEF_N - 1));
	float3 b = texel_chromaticity(gid);
	float pw[PRIOR_K];
	float3 pa[PRIOR_K];
	float nf;
	prior_weights(b, pw, pa, nf);
	float z0[LANE_BANDS];
	[unroll] for (int j = 0; j < LANE_BANDS; j++) {
		int i = int(lane) + 32 * j;
		z0[j] = 0.0;
		if (i < NL) {
			z0[j] = f16tof32(f32tof16(prior_z(pw, pa, nf, i))); // half, as on Metal
			if (valid) z0_out.Store(((gid.y * COEF_N + gid.x) * NL + uint(i)) * 4, asuint(z0[j]));
		}
	}
	float3 c = 0.0;
	float st_end = fit_brightness(b);
	float3 rgb0, Ja, Jb, Jc;
	refl_rgb(c, z0, lane, rgb0, Ja, Jb, Jc);
	float S0 = max(rgb0.x + rgb0.y + rgb0.z, 1e-6);
	float3 b0 = rgb0 / S0;
	const int STEPS = 16;
	for (int k = 1; k <= STEPS; k++) {
		float f = float(k) / float(STEPS);
		float3 target = lerp(b0, b, f);
		float st = exp(lerp(log(S0), log(st_end), f));
		float mu = 1e-3;
		float3x3 J; // rows: residual components
		float3 r = fit_residual(c, target, st, z0, lane, J);
		float cost = dot(r, r);
		bool stop = false;
		for (int it = 0; it < 14; it++) {
			// A = J^T J, g = J^T r (J here is the Jacobian, rows = residuals).
			float3x3 A = mul(transpose(J), J);
			float3 g = mul(transpose(J), r);
			float3x3 Ad = A;
			[unroll] for (int m = 0; m < 3; m++) Ad[m][m] += mu * (A[m][m] + 1e-9);
			float det = determinant(Ad);
			if (det == 0.0) stop = true;
			// Ad is symmetric: the adjugate rows are cross products of its rows.
			float3x3 adj = float3x3(cross(Ad[1], Ad[2]), cross(Ad[2], Ad[0]), cross(Ad[0], Ad[1]));
			float3 dc = stop ? float3(0.0, 0.0, 0.0) : -mul(adj, g) / det;
			float3x3 Jn;
			float3 cn = clamp(c + dc, float3(-1e4, -1e4, -1e4), float3(1e4, 1e4, 1e4));
			// The sums run in every lane every iteration (group barriers).
			float3 rn = fit_residual(cn, target, st, z0, lane, Jn);
			float cn2 = dot(rn, rn);
			if (!stop) {
				if (cn2 < cost) {
					c = cn; r = rn; J = Jn; cost = cn2;
					mu = max(mu * 0.3, 1e-7);
				} else {
					mu = min(mu * 4.0, 1e7);
				}
			}
		}
	}
	float3 rgb;
	refl_rgb(c, z0, lane, rgb, Ja, Jb, Jc);
	float S = max(rgb.x + rgb.y + rgb.z, 1e-9);
	if (lane == 0 && valid) coef_out[gid] = float4(c, 1.0 / S);
}

// ---------------------------------------------------------------------------
// Exposure table.

ByteAddressBuffer z0_in : register(t2);
float z0_at(uint idx) { return asfloat(z0_in.Load(idx * 4)); }

Texture2D<float4> et_coef : register(t32);
RWTexture2D<float4> et_out : register(u33);

[numthreads(16, 16, 1)]
void exposure_table(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	if (any(gid >= uint2(COEF_N, COEF_N)) || any(gid >= wm_grid.xy)) return;
	float4 c = et_coef[gid];
	uint zt = (gid.y * COEF_N + gid.x) * NL;
	float3 h = 0.0;
	for (int i = 0; i < NL; i++) {
		float x = float(i) / float(NL - 1);
		float S = sigmoid(z0_at(zt + i) + (c.x * x + c.y) * x + c.z) * spf(SP_SCENE + i);
		h += S * float3(st_sens(SP_NEG, 0, i), st_sens(SP_NEG, 1, i), st_sens(SP_NEG, 2, i));
	}
	et_out[gid] = float4(h * c.w * bu.k.xyz, 1.0);
}

// ---------------------------------------------------------------------------
// Dye curves.

ByteAddressBuffer bc_targets : register(t2);
ByteAddressBuffer bc_shares : register(t3);
RWTexture2D<float4> bc_out : register(u32);

[numthreads(64, 1, 1)]
void build_curves(uint3 id : SV_DispatchThreadID) {
	uint gid = id.x;
	if (any(id.xy >= wm_grid.xy)) return;
	if (gid >= CURVE_N || id.y >= rwdim(bc_out).y) return;
	if (bu.which != 0) {
		bc_out[id.xy] = float4(asfloat(bc_targets.Load4((id.y * CURVE_N + gid) * 16)).xyz, 0.0);
		return;
	}
	float3 c = asfloat(bc_targets.Load4(gid * 16)).xyz;
	bc_out[uint2(gid, 0)] = float4(c, 0.0);
	bc_out[uint2(gid, 1)] = float4(c, 0.0); // C0 = C until the DIR solve runs
	for (uint k = 0; k < 3; k++) bc_out[uint2(gid, 2 + k)] = asfloat(bc_shares.Load4((gid * 3 + k) * 16));
}

Texture2D<float4> dw_curves : register(t32);
RWByteAddressBuffer xs_rw : register(u2);

// DIR: x_i(L) = L - sum_k M_ki q_k(C(L)). Also keeps C(L) in xs[CURVE_N + n].
[numthreads(64, 1, 1)]
void dir_warp(uint3 id : SV_DispatchThreadID) {
	uint gid = id.x;
	if (gid >= CURVE_N || gid >= wm_grid.x) return;
	float L = bu.curve_dom.x + float(gid) * bu.curve_dom.y;
	float3 C = dw_curves[uint2(gid, 0)].xyz;
	float3 q = bu.reversal ? max(bu.qmax.xyz - C, 0.0) : C;
	xs_rw.Store4(gid * 16, asuint(float4(L - dot(bu.dir_m[0].xyz, q), L - dot(bu.dir_m[1].xyz, q), L - dot(bu.dir_m[2].xyz, q), 0.0)));
	xs_rw.Store4((CURVE_N + gid) * 16, asuint(float4(C, 0.0)));
}

[numthreads(64, 1, 1)]
void dir_monotone(uint3 id : SV_DispatchThreadID) {
	uint gid = id.x;
	if (gid >= 3) return;
	float m = -1e30;
	for (uint n = 0; n < CURVE_N; n++) {
		m = max(m, asfloat(xs_rw.Load(n * 16 + gid * 4)));
		xs_rw.Store(n * 16 + gid * 4, asuint(m));
	}
}

ByteAddressBuffer xs_ro : register(t2);
RWTexture2D<float4> di_curves : register(u32);
float xs_at(uint n, uint i) { return asfloat(xs_ro.Load(n * 16 + i * 4)); }

[numthreads(64, 1, 1)]
void dir_invert(uint3 id : SV_DispatchThreadID) {
	uint gid = id.x;
	if (gid >= CURVE_N || gid >= wm_grid.x) return;
	float X = bu.curve_dom.x + float(gid) * bu.curve_dom.y;
	float4 res = 0.0;
	[unroll] for (uint i = 0; i < 3; i++) {
		float pos;
		if (X <= xs_at(0, i)) {
			pos = 0.0;
		} else if (X >= xs_at(CURVE_N - 1, i)) {
			pos = float(CURVE_N - 1);
		} else {
			uint lo = 0, hi = CURVE_N - 1;
			[loop] while (hi - lo > 1) {
				uint m = (lo + hi) / 2;
				if (xs_at(m, i) < X) lo = m; else hi = m;
			}
			float a = xs_at(lo, i), b = xs_at(hi, i);
			pos = float(lo) + (b > a ? (X - a) / (b - a) : 1.0);
		}
		uint k = min(uint(pos), uint(CURVE_N - 2));
		float f = pos - float(k);
		res[i] = lerp(xs_at(CURVE_N + k, i), xs_at(CURVE_N + k + 1, i), f);
	}
	di_curves[uint2(gid, 1)] = res;
}

// ---------------------------------------------------------------------------
// 3D LUTs on dye amounts.

RWTexture3D<float4> lut_out : register(u32);

float3 lut_coord(uint3 gid) {
	return bu.lo.xyz + float3(gid) / bu.scale.xyz;
}

[numthreads(8, 8, 4)]
void print_lut(uint3 gid : SV_DispatchThreadID) {
	if (any(gid >= uint3(LUT_N, LUT_N, LUT_N))) return;
	float3 c = lut_coord(gid);
	float3 num = 0.0, den = 0.0;
	for (int k = 0; k < NL; k++) {
		float t = exp10f(-(c.x * st_dye(SP_NEG, 0, k) + c.y * st_dye(SP_NEG, 1, k) + c.z * st_dye(SP_NEG, 2, k) + st_dmin(SP_NEG, k)));
		float3 w = spf(SP_LAMP + k) * float3(st_sens(SP_PRT, 0, k), st_sens(SP_PRT, 1, k), st_sens(SP_PRT, 2, k));
		num += t * w;
		den += w;
	}
	lut_out[gid] = float4(log10f(max(num / den, float3(1e-30, 1e-30, 1e-30))), 0.0);
}

[numthreads(8, 8, 4)]
void view_lut(uint3 gid : SV_DispatchThreadID) {
	if (any(gid >= uint3(LUT_N, LUT_N, LUT_N))) return;
	float3 c = lut_coord(gid);
	uint st = bu.which == 0 ? SP_NEG : SP_PRT;
	float3 xyz = 0.0;
	for (int k = 0; k < NL; k++) {
		float t = spf(SP_VIEW + k) * exp10f(-(c.x * st_dye(st, 0, k) + c.y * st_dye(st, 1, k) + c.z * st_dye(st, 2, k) + st_dmin(st, k)));
		xyz += t * float3(sp_cmf(0, k), sp_cmf(1, k), sp_cmf(2, k));
	}
	lut_out[gid] = float4(-log10f(max(xyz, float3(1e-12, 1e-12, 1e-12))), 0.0);
}

[numthreads(8, 8, 4)]
void scan_lut(uint3 gid : SV_DispatchThreadID) {
	if (any(gid >= uint3(LUT_N, LUT_N, LUT_N))) return;
	float3 c = lut_coord(gid);
	float3 num = 0.0, den = 0.0;
	for (int k = 0; k < NL; k++) {
		float3 base = exp10f(-st_dmin(SP_NEG, k)) * float3(sp_scanner(0, k), sp_scanner(1, k), sp_scanner(2, k));
		num += base * exp10f(-(c.x * st_dye(SP_NEG, 0, k) + c.y * st_dye(SP_NEG, 1, k) + c.z * st_dye(SP_NEG, 2, k)));
		den += base;
	}
	lut_out[gid] = float4(-log10f(max(num / den, float3(1e-30, 1e-30, 1e-30))), 0.0);
}

// ---------------------------------------------------------------------------
// Per pixel stages.

#define PATH_PRINT 0
#define PATH_SLIDE 1
#define PATH_SCAN  2

#define FF_REVERSAL (1u << 0)
#define FF_SUB      (1u << 1)
#define FF_TAIL     (1u << 2)
#define FF_BORDER   (1u << 3)
#define FF_PREFLASH (1u << 4)
#define FF_DEBUG    (1u << 5)
#define FF_HW       (1u << 6)
#define FF_MG       (1u << 7)
#define FF_GBIAS    (1u << 8)
#define FF_BW_SCAN  (1u << 12)
#define FF_TONE     (1u << 13)
#define FF_ANCHORED (1u << 14)

struct Film_Uniforms {
	float4 recip;
	float4 dir_m[3];
	float4 qmax;
	float4 curve_dom;
	float4 neg_lo;
	float4 neg_scale;
	float4 prt_lo;
	float4 prt_scale;
	float4 print_off;
	float4 preflash;
	float4 white_m[3];
	float4 lift;
	float4 c2p[2];
	float4 scan_dom;
	float4 scan_auto;
	float4 scan_off;
	float4 scan_tone;
	float4 scan_m[3];
	float4 scan_u[3];
	float4 view;
	float4 print_auto;
	float4 gbias;
	float4 tone;
	float4 scan_fix;
	float4 scan_gd;
	float4 scan_rel;
	float4 meter;
	float4 meter_key;
	float  gain;
	float  sigma_px;
	int    radius;
	float  tail_w;
	float  auto_balance;
	float  scan_sat;
	uint   path;
	uint   flags;
	// Pipeline v2 stages (engine.md); all zero = identity. Layout per stage in its file.
	float4 lab[4];          // lab.h
	float4 style[6];        // style.h
	float4 style_curve[4];  // style.h: print exposure remap, 16 knots
	float4 wb[6];           // wb.h
	float4 mode;            // mode.h
	float4 look[4];         // look.h
};
cbuffer Film_CB : register(b0) { Film_Uniforms u; };

#define ANCHORED ((u.flags & FF_ANCHORED) != 0)
#define HW ((u.flags & FF_HW) != 0)

float4 bilinear_px(Texture2D<float4> t, float2 q) {
	float2 p = q - 0.5;
	float2 i = floor(p);
	float2 f = p - i;
	int2 m = int2(tdim(t)) - 1;
	int2 a = clamp(int2(i), int2(0, 0), m), b = clamp(int2(i) + 1, int2(0, 0), m);
	float4 v00 = t[uint2(a.x, a.y)], v10 = t[uint2(b.x, a.y)];
	float4 v01 = t[uint2(a.x, b.y)], v11 = t[uint2(b.x, b.y)];
	return lerp(lerp(v00, v10, f.x), lerp(v01, v11, f.x), f.y);
}

float2 affine2(float4 a0, float4 a1, float2 p) {
	return float2(dot(a0.xy, p) + a0.z, dot(a1.xy, p) + a1.z);
}

float2 canvas_to_coarse(uint2 g) {
	return affine2(u.c2p[0], u.c2p[1], float2(int2(g) + int2(u.c2p[0].w, u.c2p[1].w)) + 0.5);
}

float3 table_lookup(Texture2D<float4> t, float3 b) {
	float s = b.r + b.g;
	float tg = s > 1e-6 ? b.g / s : 0.5;
	float2 p = clamp(float2(s, tg), 0.0, 1.0) * float(COEF_N - 1);
	uint2 i = min(uint2(p), uint2(COEF_N - 2, COEF_N - 2));
	float2 f = p - float2(i);
	float3 a = lerp(t[i].xyz, t[i + uint2(1, 0)].xyz, f.x);
	float3 c = lerp(t[i + uint2(0, 1)].xyz, t[i + uint2(1, 1)].xyz, f.x);
	return lerp(a, c, f.y);
}

float4 coef_lookup(Texture2D<float4> t, float3 b) {
	float s = b.r + b.g;
	float tg = s > 1e-6 ? b.g / s : 0.5;
	float2 p = clamp(float2(s, tg), 0.0, 1.0) * float(COEF_N - 1);
	uint2 i = min(uint2(p), uint2(COEF_N - 2, COEF_N - 2));
	float2 f = p - float2(i);
	return lerp(lerp(t[i], t[i + uint2(1, 0)], f.x), lerp(t[i + uint2(0, 1)], t[i + uint2(1, 1)], f.x), f.y);
}

bool chromaticity(float3 rgb, out float3 b, out float sum) {
	sum = rgb.r + rgb.g + rgb.b;
	b = 0.0;
	if (!(sum > 1e-12)) return false;
	b = rgb / sum;
	float m = min(b.r, min(b.g, b.b));
	float e = (1.0 / 3.0 - m) * 3.0;
	const float knee = 0.85;
	if (e > knee) {
		float en = knee + (1.0 - knee) * tanh((e - knee) / (1.0 - knee));
		b = 1.0 / 3.0 + (b - 1.0 / 3.0) * (en / e);
	}
	return true;
}

static const float3 EDGE_PRINT_H = float3(0.7, 2.0, 4.5);

float3 border_exposure(float3 h, float4 m) {
	return h * m.y + m.z * EDGE_PRINT_H;
}

float3 border_density(float3 c, float4 m) {
	float3 hi = u.neg_lo.xyz + float(LUT_N - 1) / max(u.neg_scale.xyz, 1e-6);
	return lerp(lerp(u.neg_lo.xyz, c, m.x), hi, m.w);
}

// Stage 3.
Texture2D<float4> ex_scene : register(t32);
Texture2D<float4> ex_table : register(t33);
Texture2D<float4> ex_mask : register(t34);
RWTexture2D<float4> ex_H : register(u35);

[numthreads(16, 16, 1)]
void film_expose(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	if (any(gid >= wm_grid.xy) || any(gid >= rwdim(ex_H))) return;
	float4 s = ex_scene[gid];
	float3 b;
	float sum;
	float3 h = 0.0;
	if (chromaticity(s.rgb, b, sum)) h = sum * u.gain * table_lookup(ex_table, b);
	if (u.flags & FF_BORDER) h = border_exposure(h, ex_mask[gid]);
	ex_H[gid] = float4(h, s.a);
}

// Reference tables (engine.blood Ref_Tables), setBuffer, byte offsets.
#define RT_RANGE 0
#define RT_PRINT 64
#define RT_VIEW 2656
#define RT_SCAN 5248
#define RT_EXPO 7840

uint4 rt_range(ByteAddressBuffer rt, uint t) { return rt.Load4(RT_RANGE + t * 16); }

float3 ref_sum(ByteAddressBuffer rt, uint base, uint4 r, float3 c) {
	float3 acc = 0.0;
	for (uint k = r.x; k < r.y; k++) {
		float4 e = asfloat(rt.Load4(base + k * 32));
		float4 w = asfloat(rt.Load4(base + k * 32 + 16));
		acc += exp2(-dot(c, e.xyz)) * w.xyz;
	}
	return acc;
}

ByteAddressBuffer rt_expose : register(t1);

[numthreads(16, 16, 1)]
void film_expose_ref(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	if (any(gid >= wm_grid.xy) || any(gid >= rwdim(ex_H))) return;
	float4 s = ex_scene[gid];
	float3 b;
	float sum;
	float3 h = 0.0;
	if (chromaticity(s.rgb, b, sum)) {
		float4 c = coef_lookup(ex_table, b);
		float s2 = b.r + b.g;
		float tg = s2 > 1e-6 ? b.g / s2 : 0.5;
		float2 p = clamp(float2(s2, tg), 0.0, 1.0) * float(COEF_N - 1);
		uint2 ti = min(uint2(p), uint2(COEF_N - 2, COEF_N - 2));
		float2 f = p - float2(ti);
		uint z00 = (ti.y * COEF_N + ti.x) * NL;
		uint z10 = z00 + NL;
		uint z01 = z00 + COEF_N * NL;
		uint z11 = z01 + NL;
		uint4 r = rt_range(rt_expose, 3);
		for (uint i = r.x; i < r.y; i++) {
			float x = float(i) / float(NL - 1);
			float zp = lerp(lerp(z0_at(z00 + i), z0_at(z10 + i), f.x), lerp(z0_at(z01 + i), z0_at(z11 + i), f.x), f.y);
			h += sigmoid(zp + (c.x * x + c.y) * x + c.z) * asfloat(rt_expose.Load4(RT_EXPO + i * 16)).xyz;
		}
		h *= sum * c.w * u.gain;
	}
	if (u.flags & FF_BORDER) h = border_exposure(h, ex_mask[gid]);
	ex_H[gid] = float4(h, s.a);
}

float curve1(Texture2D<float4> t, uint row, float x, uint ch, bool hw) {
	x = clamp(x, 0.0, float(CURVE_N - 1));
	if (hw) return t.SampleLevel(lin_smp, float2((x + 0.5) / float(CURVE_N), (float(row) + 0.5) / float(tdim(t).y)), 0)[ch];
	uint i = min(uint(x), uint(CURVE_N - 2));
	float f = x - float(i);
	return lerp(t[uint2(i, row)][ch], t[uint2(i + 1, row)][ch], f);
}

float4 curve_row(Texture2D<float4> t, uint row, float x, bool hw) {
	x = clamp(x, 0.0, float(CURVE_N - 1));
	if (hw) return t.SampleLevel(lin_smp, float2((x + 0.5) / float(CURVE_N), (float(row) + 0.5) / float(tdim(t).y)), 0);
	uint i = min(uint(x), uint(CURVE_N - 2));
	return lerp(t[uint2(i, row)], t[uint2(i + 1, row)], x - float(i));
}

float3 curve3(Texture2D<float4> t, uint row, float3 L, float lo, float inv_step, bool hw) {
	float3 x = (L - lo) * inv_step;
	return float3(curve1(t, row, x.x, 0, hw), curve1(t, row, x.y, 1, hw), curve1(t, row, x.z, 2, hw));
}

float3 log_exposure(float3 h) {
	return log10f(max(h, float3(1e-10, 1e-10, 1e-10))) + u.recip.w + u.recip.xyz;
}

float3 inhibitor(float3 C) {
	return (u.flags & FF_REVERSAL) ? max(u.qmax.xyz - C, 0.0) : C;
}

float4 shares_of(Texture2D<float4> curves, float3 L) {
	float3 x = (L - u.curve_dom.x) * u.curve_dom.y;
	return float4(curve_row(curves, 2, x.x, HW).x, curve_row(curves, 3, x.y, HW).x, curve_row(curves, 4, x.z, HW).x, 1.0);
}

float3 develop_pixel(float3 L, float3 Qb, Texture2D<float4> curves) {
	float3 corr = float3(dot(u.dir_m[0].xyz, Qb), dot(u.dir_m[1].xyz, Qb), dot(u.dir_m[2].xyz, Qb));
	return curve3(curves, 1, L - corr, u.curve_dom.x, u.curve_dom.y, HW);
}

// Stages 5-6.
Texture2D<float4> dv_H : register(t32);
Texture2D<float4> dv_curves : register(t33);
Texture2D<float4> dv_tail : register(t34);
RWTexture2D<float4> dv_D : register(u35);
RWTexture2D<float4> dv_sub : register(u36);
Texture2D<float4> dv_Qb : register(t37);
SamplerState smp : register(s0);

[numthreads(16, 16, 1)]
void film_develop(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	if (any(gid >= wm_grid.xy) || any(gid >= rwdim(dv_D))) return;
	float4 h = dv_H[gid];
	float3 L = log_exposure(h.xyz);
	float3 Q = inhibitor(curve3(dv_curves, 0, L, u.curve_dom.x, u.curve_dom.y, HW));
	if (u.flags & FF_TAIL) Q = lerp(Q, dv_tail.SampleLevel(smp, canvas_to_coarse(gid), 0).xyz, u.tail_w);
	dv_D[gid] = float4(develop_pixel(L, Q, dv_curves), h.w);
	if (u.flags & FF_SUB) dv_sub[gid] = shares_of(dv_curves, L);
}

#define TG 16
#define OUT_T TG
#define TILE_R 8
#define SPAN_MAX (OUT_T + 2 * TILE_R)

groupshared uint2 tq[SPAN_MAX * SPAN_MAX];
groupshared uint2 thb[SPAN_MAX * OUT_T];

// setBytes float arrays (wts, taps) as raw bytes.
ByteAddressBuffer dv_wts : register(t1);
float wt(uint k) { return asfloat(dv_wts.Load(k * 4)); }

void develop_tiled(int RT, uint2 tid, uint2 tg) {
	int2 size = int2(tdim(dv_H));
	int r = RT > 0 ? RT : u.radius;
	int span = OUT_T + 2 * r;
	int2 base = int2(tg) * OUT_T - r;
	int lid = int(tid.y * TG + tid.x);
	for (int i = lid; i < span * span; i += TG * TG) {
		int2 p = clamp(base + int2(i % span, i / span), int2(0, 0), size - 1);
		float3 L = log_exposure(dv_H[uint2(p)].xyz);
		tq[i] = pack_h4(float4(inhibitor(curve3(dv_curves, 0, L, u.curve_dom.x, u.curve_dom.y, HW)), 0.0));
	}
	GroupMemoryBarrierWithGroupSync();
	for (int i2 = lid; i2 < span * OUT_T; i2 += TG * TG) {
		int row = i2 / OUT_T, col = i2 % OUT_T;
		float3 acc = 0.0;
		for (int k = 0; k <= 2 * r; k++) acc += unpack_h4(tq[row * span + col + k]).xyz * wt(k);
		thb[i2] = pack_h4(float4(acc, 0.0));
	}
	GroupMemoryBarrierWithGroupSync();
	int2 o = int2(tid);
	int2 gp = int2(tg) * OUT_T + o;
	if (any(gp >= size)) return;
	float3 Q = 0.0;
	for (int k2 = 0; k2 <= 2 * r; k2++) Q += unpack_h4(thb[(o.y + k2) * OUT_T + o.x]).xyz * wt(k2);
	uint2 g = uint2(gp);
	if (u.flags & FF_TAIL) Q = lerp(Q, dv_tail.SampleLevel(smp, canvas_to_coarse(g), 0).xyz, u.tail_w);
	float4 h = dv_H[g];
	float3 L = log_exposure(h.xyz);
	dv_D[g] = float4(develop_pixel(L, Q, dv_curves), h.w);
	if (u.flags & FF_SUB) dv_sub[g] = shares_of(dv_curves, L);
}

[numthreads(16, 16, 1)]
void film_develop_tiled(uint3 tid : SV_GroupThreadID, uint3 tg : SV_GroupID) {
	switch (u.radius) {
	case 2:  develop_tiled(2, tid.xy, tg.xy); break;
	case 3:  develop_tiled(3, tid.xy, tg.xy); break;
	case 4:  develop_tiled(4, tid.xy, tg.xy); break;
	case 5:  develop_tiled(5, tid.xy, tg.xy); break;
	default: develop_tiled(0, tid.xy, tg.xy); break;
	}
}

// Large radii: inhibitor field.
Texture2D<float4> in_H : register(t32);
Texture2D<float4> in_curves : register(t33);
RWTexture2D<float4> in_Q : register(u34);

float3 inhibitor_at(uint2 p, uint f) {
	uint2 size = tdim(in_H);
	if (f == 2 && HW) {
		float4 hs = ANCHORED ? bilinear_px(in_H, float2(p * 2 + 1)) : in_H.SampleLevel(lin_smp, float2(p * 2 + 1) / float2(size), 0);
		float3 L = log_exposure(hs.xyz);
		return inhibitor(curve3(in_curves, 0, L, u.curve_dom.x, u.curve_dom.y, HW));
	}
	float3 acc = 0.0;
	for (uint j = 0; j < f; j++) for (uint i = 0; i < f; i++) {
		float3 L = log_exposure(in_H[min(p * f + uint2(i, j), size - 1)].xyz);
		acc += inhibitor(curve3(in_curves, 0, L, u.curve_dom.x, u.curve_dom.y, HW));
	}
	return acc / float(f * f);
}

[numthreads(16, 16, 1)]
void film_inhibitor(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	if (any(gid >= wm_grid.xy) || any(gid >= rwdim(in_Q))) return;
	uint f = tdim(in_H).x > rwdim(in_Q).x ? 2 : 1;
	in_Q[gid] = float4(inhibitor_at(gid, f), 1.0);
}

// Inhibitor_Taps (setBytes 1): int radius, then 2 * TILE_R + 1 weights.
ByteAddressBuffer it_taps : register(t1);
int taps_radius() { return asint(it_taps.Load(0)); }
float tap_w(uint k) { return asfloat(it_taps.Load(4 + k * 4)); }

void inhibitor_tiled(int RT, uint2 tid, uint2 tg) {
	int2 size = int2(rwdim(in_Q));
	uint f = tdim(in_H).x > uint(size.x) ? 2 : 1;
	int r = RT > 0 ? RT : taps_radius();
	int span = OUT_T + 2 * r;
	int2 base = int2(tg) * OUT_T - r;
	int lid = int(tid.y * TG + tid.x);
	for (int i = lid; i < span * span; i += TG * TG) {
		int2 p = clamp(base + int2(i % span, i / span), int2(0, 0), size - 1);
		tq[i] = pack_h4(float4(inhibitor_at(uint2(p), f), 0.0));
	}
	GroupMemoryBarrierWithGroupSync();
	for (int i2 = lid; i2 < span * OUT_T; i2 += TG * TG) {
		int row = i2 / OUT_T, col = i2 % OUT_T;
		float3 acc = 0.0;
		for (int k = 0; k <= 2 * r; k++) acc += unpack_h4(tq[row * span + col + k]).xyz * tap_w(k);
		thb[i2] = pack_h4(float4(acc, 0.0));
	}
	GroupMemoryBarrierWithGroupSync();
	int2 gp = int2(tg) * OUT_T + int2(tid);
	if (any(gp >= size)) return;
	float3 acc2 = 0.0;
	for (int k2 = 0; k2 <= 2 * r; k2++) acc2 += unpack_h4(thb[(int(tid.y) + k2) * OUT_T + int(tid.x)]).xyz * tap_w(k2);
	in_Q[uint2(gp)] = float4(acc2, 1.0);
}

[numthreads(16, 16, 1)]
void film_inhibitor_tiled(uint3 tid : SV_GroupThreadID, uint3 tg : SV_GroupID) {
	switch (taps_radius()) {
	case 2:  inhibitor_tiled(2, tid.xy, tg.xy); break;
	case 3:  inhibitor_tiled(3, tid.xy, tg.xy); break;
	case 4:  inhibitor_tiled(4, tid.xy, tg.xy); break;
	case 5:  inhibitor_tiled(5, tid.xy, tg.xy); break;
	case 6:  inhibitor_tiled(6, tid.xy, tg.xy); break;
	default: inhibitor_tiled(0, tid.xy, tg.xy); break;
	}
}

struct Blur_Uniforms {
	int2  dir;
	int   radius;
	float inv_two_sigma2;
};
cbuffer Blur_CB : register(b0) { Blur_Uniforms bl; };
Texture2D<float4> bl_src : register(t32);
RWTexture2D<float4> bl_dst : register(u33);

[numthreads(16, 16, 1)]
void film_blur(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	int2 size = int2(tdim(bl_src));
	if (any(gid >= wm_grid.xy) || any(int2(gid) >= size)) return;
	float4 acc = 0.0;
	float ws = 0.0;
	for (int i = -bl.radius; i <= bl.radius; i++) {
		int2 p = clamp(int2(gid) + bl.dir * i, int2(0, 0), size - 1);
		float w = exp(-float(i * i) * bl.inv_two_sigma2);
		acc += bl_src[uint2(p)] * w;
		ws += w;
	}
	bl_dst[gid] = acc / ws;
}

[numthreads(16, 16, 1)]
void film_develop_q(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	uint2 dsz = rwdim(dv_D);
	if (any(gid >= wm_grid.xy) || any(gid >= dsz)) return;
	float4 h = dv_H[gid];
	float3 L = log_exposure(h.xyz);
	float3 Q = ANCHORED ? bilinear_px(dv_Qb, (float2(gid) + 0.5) * (tdim(dv_Qb).x < dsz.x ? 0.5 : 1.0)).xyz
	                    : dv_Qb.SampleLevel(smp, (float2(gid) + 0.5) / float2(dsz), 0).xyz;
	if (u.flags & FF_TAIL) Q = lerp(Q, dv_tail.SampleLevel(smp, canvas_to_coarse(gid), 0).xyz, u.tail_w);
	dv_D[gid] = float4(develop_pixel(L, Q, dv_curves), h.w);
	if (u.flags & FF_SUB) dv_sub[gid] = shares_of(dv_curves, L);
}

[numthreads(16, 16, 1)]
void film_coarse_q(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	if (any(gid >= wm_grid.xy) || any(gid >= rwdim(in_Q))) return;
	float3 L = log_exposure(in_H[gid].xyz);
	in_Q[gid] = float4(inhibitor(curve3(in_curves, 0, L, u.curve_dom.x, u.curve_dom.y, HW)), 1.0);
}

// ---------------------------------------------------------------------------
// Stages 9-11.

float3 lut3(Texture3D<float4> t, float3 p, bool hw) {
	p = clamp(p, 0.0, float(LUT_N - 1));
	if (hw) return t.SampleLevel(lin_smp, (p + 0.5) / float(LUT_N), 0).xyz;
	uint3 i = min(uint3(p), uint3(LUT_N - 2, LUT_N - 2, LUT_N - 2));
	float3 f = p - float3(i);
	float3 c000 = t[i].xyz;
	float3 c111 = t[i + 1].xyz;
	float3 r;
	if (f.x >= f.y) {
		if (f.y >= f.z) {
			r = (1.0 - f.x) * c000 + (f.x - f.y) * t[i + uint3(1, 0, 0)].xyz + (f.y - f.z) * t[i + uint3(1, 1, 0)].xyz + f.z * c111;
		} else if (f.x >= f.z) {
			r = (1.0 - f.x) * c000 + (f.x - f.z) * t[i + uint3(1, 0, 0)].xyz + (f.z - f.y) * t[i + uint3(1, 0, 1)].xyz + f.y * c111;
		} else {
			r = (1.0 - f.z) * c000 + (f.z - f.x) * t[i + uint3(0, 0, 1)].xyz + (f.x - f.y) * t[i + uint3(1, 0, 1)].xyz + f.y * c111;
		}
	} else {
		if (f.x >= f.z) {
			r = (1.0 - f.y) * c000 + (f.y - f.x) * t[i + uint3(0, 1, 0)].xyz + (f.x - f.z) * t[i + uint3(1, 1, 0)].xyz + f.z * c111;
		} else if (f.y >= f.z) {
			r = (1.0 - f.y) * c000 + (f.y - f.z) * t[i + uint3(0, 1, 0)].xyz + (f.z - f.x) * t[i + uint3(0, 1, 1)].xyz + f.x * c111;
		} else {
			r = (1.0 - f.z) * c000 + (f.z - f.y) * t[i + uint3(0, 0, 1)].xyz + (f.y - f.x) * t[i + uint3(0, 1, 1)].xyz + f.x * c111;
		}
	}
	return r;
}

float3 view_adapt(float3 rgb) {
	const float3 luma = float3(0.2627, 0.6780, 0.0593);
	float y = dot(rgb, luma);
	if (!(y > 1e-9)) return rgb;
	float t = saturate((y - u.view.y) / (1.0 - u.view.y));
	float y2 = u.view.w * pow(y, u.view.x) * exp2(u.view.z * t * t);
	return rgb * (y2 / y);
}

float3 to_output(float3 xyz) {
	float3 rgb = float3(dot(u.white_m[0].xyz, xyz), dot(u.white_m[1].xyz, xyz), dot(u.white_m[2].xyz, xyz));
	rgb = rgb * u.lift.y + u.lift.x;
	return u.view.w > 0.0 ? view_adapt(rgb) : rgb;
}

// Frame statistics (film_scan_stats layout): read-only in the output passes.
ByteAddressBuffer stats_ro : register(t1);
float4 stat(uint i) { return asfloat(stats_ro.Load4(i * 16)); }

float meter_offset() {
	if (u.meter.x <= 0.0) return 0.0;
	if (u.path == PATH_SCAN) return lerp(stat(3).w, stat(5).z, u.auto_balance);
	return clamp(u.meter.y - (lerp(stat(1).y, stat(1).z, u.meter_key.x) - u.meter.z + u.auto_balance * stat(3).w), -1.0, 1.0);
}

float3 print_exposure(float3 c, float3 L) {
	L -= u.lift.z * (c.x + c.y + c.z) * (1.0 / 3.0);
	L += u.print_off.xyz;
	L -= u.auto_balance * u.print_auto.xyz * (stat(0).xyz - stat(1).w + stat(5).x);
	L -= u.print_auto.xyz * meter_offset();
	if (u.flags & FF_PREFLASH) L = log10f(exp10f(L) + u.preflash.xyz);
	return L;
}

float3 view_print(float3 cp, float3 xyzd) {
	xyzd += u.lift.w * (cp.x + cp.y + cp.z) * (1.0 / 3.0);
	return to_output(exp10f(-xyzd));
}

float3 scan_logh_own(float3 d, Texture2D<float4> st) {
	float3 c = float3(dot(u.scan_u[0].xyz, d), dot(u.scan_u[1].xyz, d), dot(u.scan_u[2].xyz, d));
	return curve3(st, 0, c, u.scan_dom.x, u.scan_dom.y, HW) - u.meter.w;
}
float3 scan_logh(float3 d, Texture2D<float4> st) {
	if (u.scan_fix.w > 0.0) return (d - u.scan_gd.xyz) * u.scan_fix.xyz;
	return scan_logh_own(d, st);
}

#define SCAN_TOE_HI -0.3
#define SCAN_TOE_W 0.9
float scan_toe_log(float x, float p) {
	if (x >= SCAN_TOE_HI) return p * x;
	float t = min(SCAN_TOE_HI - x, SCAN_TOE_W);
	float l = p * SCAN_TOE_HI - (p * t - (p - 1.0) * t * t / (2.0 * SCAN_TOE_W));
	return l - max(SCAN_TOE_HI - SCAN_TOE_W - x, 0.0);
}
float scan_curve(float v, Texture2D<float4> st) {
	float x = log10f(max(v, 1e-7) * (1.0 / 0.18));
	if (u.scan_fix.w == 0.0) x = curve1(st, 1, (x - u.scan_dom.z) * u.scan_dom.w, 0, HW);
	float e = pow(0.18, u.scan_tone.x) * exp10f(scan_toe_log(x, u.scan_tone.x));
	float y = e / (e + u.scan_tone.y);
	float b = u.scan_tone.z;
	return y * y * (1.0 + b) / (y + b) * u.scan_tone.w;
}

float scan_stretch(float v, float2 k) {
	float x = log10f(max(v, 1e-7) * (1.0 / 0.18));
	return 0.18 * exp10f(x * lerp(k.y, k.x, smoothstep(-0.15, 0.15, x)));
}

// Auto render: log H of the frame median (0 = gray card) below which a frame is a thin negative.
#define RENDER_THIN_MEDIAN -0.3

float3 scan_tone(float3 d, Texture2D<float4> st) {
	float3 m = meter_offset() * (u.scan_fix.w > 0.0 ? u.scan_rel.xyz : float3(1.0, 1.0, 1.0));
	float3 L = (scan_logh(d + u.scan_off.xyz, st) + u.auto_balance * stat(0).xyz + m).zyx;
	if (u.scan_off.w != 0.0) {
		float sh = 1.0 - smoothstep(-1.2, 0.0, dot(L, float3(0.3, 0.5, 0.2)));
		L += u.scan_off.w * sh * float3(-1.0, 0.0, 0.5);
	}
	float3 e = exp10f(float3(dot(u.scan_m[0].xyz, L), dot(u.scan_m[1].xyz, L), dot(u.scan_m[2].xyz, L))) * 0.18;
	float2 k = 1.0 + u.auto_balance * (stat(4).xy - 1.0);
	const float3 luma = float3(0.2627, 0.6780, 0.0593);
	float ye = dot(e, luma);
	if (any(k != 1.0) && ye > 1e-9) e *= scan_stretch(ye, k) / ye;
	float mx = max(e.x, max(e.y, e.z)), mn = min(e.x, min(e.y, e.z));
	float fmx = scan_curve(mx, st), fmn = scan_curve(mn, st);
	float span = mx - mn;
	float3 y = span > 1e-6 * mx + 1e-9 ? clamp(fmn + (e - mn) * ((fmx - fmn) / span), fmn, fmx) : float3(fmx, fmx, fmx);
	// Render mode (engine.md): Dramatic is all per-channel, Clean none; Auto
	// is Clean on a thin negative (frame median well under the gray card).
	float share = u.scan_gd.w;
	if (u.wb[4].w == 1.0) share = 1.0;
	else if (u.wb[4].w == 2.0 || (u.wb[4].w == 3.0 && stat(1).y < RENDER_THIN_MEDIAN)) share = 0.0;
	if (share > 0.0) {
		float3 yc = float3(scan_curve(e.x, st), scan_curve(e.y, st), scan_curve(e.z, st));
		y = lerp(y, yc, share);
	}
	float l = dot(y, luma);
	return max(l + (y - l) * u.scan_sat, 0.0);
}

#define BW_SCAN_WHITE 0.94
float3 bw_scan_white(float3 rgb, Texture2D<float4> st) {
	if (stat(1).w == 0.0 && stat(1).z == 0.0) return rgb;
	float x = stat(1).z + u.auto_balance * stat(0).y;
	float v = scan_curve(exp10f(x) * 0.18, st);
	float g = lerp(1.0, clamp(BW_SCAN_WHITE / max(v, 1e-3), 1.0, 1.5), u.auto_balance);
	float3 y = rgb * g;
	const float k = 0.9;
	float3 soft = k + (1.0 - k) * tanh((y - k) / (1.0 - k));
	return y > k ? soft : y;
}

float3 tone_silver(float s) {
	float d = saturate(s * u.tone.w);
	float am = u.tone.x;
	float a, g;
	if (u.tone.y < 1.5) {
		a = am * smoothstep(0.15, 0.85, d);
		g = 1.0 + 0.12 * am * d;
	} else if (u.tone.y < 2.5) {
		a = am * (1.0 - 0.3 * d);
		g = 1.0 - 0.05 * am;
	} else {
		a = am * (0.6 + 0.4 * (1.0 - d));
		g = 1.0 + 0.03 * am;
	}
	float n = s * (1.0 - a) * g;
	return float3(n, n, s * a * g);
}

// ---------------------------------------------------------------------------
// Pipeline v2 stages (film.metal includes lab.h, wb.h, style.h, mode.h here).
// Uniforms: u.lab, u.wb, u.style, u.style_curve, u.mode. Zero = identity.

// Lab layer (DI zone): creative density moves on the negative dye amounts c
// before the print or scan (docs/film/engine.md). u.lab[3].w = 0 is identity: the stage returns early.
//   lab[0]: xyz gray card dye (B, G, R); w contrast stretch of the highlights
//   lab[1]: x richness, y vibrance, z hi-sat k (hisat - 1), w de-fog floor (dye)
//   lab[2]: x split hue (rad), y highlight push, z shadow push, w pivot (-1..1)
//   lab[3]: x split dead zone (0..1), w 1 = block on

// Zero-mean basis of the dye chroma plane (yellow, magenta, cyan layers).
static const float3 LAB_E1 = float3(0.8164966, -0.4082483, -0.4082483);
static const float3 LAB_E2 = float3(0.0, 0.7071068, -0.7071068);
// Skin: more yellow and magenta dye than cyan (zero-mean, unit).
static const float3 LAB_SKIN = float3(0.5345225, 0.2672612, -0.8017837);

float3 lab_density(float3 c) {
	if (u.lab[3].w == 0.0) return c;

	// De-fog: a floor per layer. Clear film (scene shadows) clamps at zero.
	c = max(c - u.lab[1].w, 0.0);

	// Contrast: stretch the density around the gray card, highlights only.
	// Highlights are the dense end of the negative.
	float3 g = u.lab[0].xyz;
	float gm = (g.x + g.y + g.z) * (1.0 / 3.0);
	float m = (c.x + c.y + c.z) * (1.0 / 3.0);
	float hl = clamp((m - gm) / max(gm, 1e-3), 0.0, 1.0);
	c += u.lab[0].w * hl * (c - g);

	// Richness and vibrance: gain on the chroma (deviation from the mean dye).
	// Chroma 1 = one dye only. Skin hue is protected.
	m = (c.x + c.y + c.z) * (1.0 / 3.0);
	float3 v = c - m;
	float vl = length(v);
	float chroma = min(vl / (max(m, 0.05) * 2.4494897), 1.0);
	float cs = vl > 1e-6 ? dot(v, LAB_SKIN) / vl : 0.0;
	float keep = 1.0 - 0.7 * smoothstep(0.85, 0.97, cs);
	float gain = 1.0 + keep * (u.lab[1].x * (1.0 - chroma) + u.lab[1].y / (1.0 + chroma));
	c = m + v * max(gain, 0.0);

	// Hi-sat: saturated colours get denser and purer. Neutrals are unchanged.
	float mx = max(c.x, max(c.y, c.z));
	float mn = min(c.x, min(c.y, c.z));
	float sat = mx > 1e-6 ? (mx - mn) / mx : 0.0;
	c *= max(1.0 + u.lab[1].z * sat, 0.0);

	// Split tone: highlights go toward hue, shadows toward the opposite hue.
	// The pivot and the dead zone set the tone band that stays neutral.
	m = (c.x + c.y + c.z) * (1.0 / 3.0);
	float t = clamp((m - gm) / max(gm, 1e-3), -1.0, 1.0);
	float x = t - u.lab[2].w;
	float dz = u.lab[3].x;
	float span = max(1.0 - dz, 1e-3);
	float hw = clamp((x - dz) / span, 0.0, 1.0);
	float sw = clamp((-x - dz) / span, 0.0, 1.0);
	float th = u.lab[2].x;
	float3 dir = cos(th) * LAB_E1 + sin(th) * LAB_E2;
	c += dir * (u.lab[2].y * hw - u.lab[2].z * sw);

	return max(c, 0.0);
}

// White balance as density and region colour (docs/film/engine.md).
// Layer order B, G, R; offsets are density in (Y, M, C) per layer.
//   wb[0].xyz: balance offset, w: tone weight (Wb_Weight)
//   wb[1..3].xyz: region shadows, mids, highs; wb[1].w: region range
//   wb[4].xyz: gray reference (scan: scanner density of the gray card; print: print log H aim)
//   wb[5].xyz: scan: density per log H (1 / gamma); wb[5].w: balance bound (film_balance_bound)

// Normalised tone n = 0.5 + WB_TONE_SCALE * (log H from the gray card). An estimate:
// 2 log units span black to white.
#define WB_TONE_SCALE 0.5

// Tonal weight of the balance offset over n (engine.md). Kinds: 0 linear free,
// 1 linear fixed (black and white stay put), 2 mids, 3 highs, 4 shadows.
float wb_weight(float n, float kind) {
	if (kind == 1.0) return smoothstep(0.0, 0.25, n) * smoothstep(0.0, 0.25, 1.0 - n);
	if (kind == 2.0) return exp(-(n - 0.5) * (n - 0.5) / (2.0 * 0.18 * 0.18));
	if (kind == 3.0) return exp(-(n - 0.85) * (n - 0.85) / (2.0 * 0.12 * 0.12));
	if (kind == 4.0) return exp(-(n - 0.15) * (n - 0.15) / (2.0 * 0.12 * 0.12));
	return 1.0;
}

// Gaussian window of a region: centre c, base width w, scaled by the region range.
float wb_window(float n, float c, float w, float range) {
	float s = w * range;
	return exp(-(n - c) * (n - c) / (2.0 * s * s));
}

// Density offset (Y, M, C) at tone n: the balance and the three region colours.
float3 wb_offset(float n) {
	float r = u.wb[1].w;
	float3 o = u.wb[0].xyz * wb_weight(n, u.wb[0].w);
	o += u.wb[1].xyz * wb_window(n, 0.15, 0.12, r);
	o += u.wb[2].xyz * wb_window(n, 0.5, 0.18, r);
	o += u.wb[3].xyz * wb_window(n, 0.85, 0.12, r);
	return o;
}

bool wb_none() {
	return all(u.wb[0].xyz == 0.0) && all(u.wb[1].xyz == 0.0) && all(u.wb[2].xyz == 0.0) && all(u.wb[3].xyz == 0.0);
}

// Scan path: scanner densities sd (layer order B, G, R) before the scan tone.
// Filtration adds density, so the scan's density goes down by the offset.
float3 wb_scan(float3 sd) {
	if (wb_none()) return sd;
	float x = dot((sd - u.wb[4].xyz) * u.wb[5].xyz, float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)); // log H from the gray card
	float n = clamp(0.5 + WB_TONE_SCALE * x, 0.0, 1.0);
	return sd - wb_offset(n);
}

// Print path: print log exposure L per print layer (B, G, R) before the print curve.
// More print exposure is more print density, so the offset adds to L.
float3 wb_print(float3 L) {
	if (wb_none()) return L;
	float x = dot(L - u.wb[4].xyz, float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)); // log H from the neutral aim
	float n = clamp(0.5 - WB_TONE_SCALE * x, 0.0, 1.0); // a bright scene gives less print exposure
	return L + wb_offset(n);
}

// Print style as a lab would print a long-scale scene: each scene exposure is
// moved, in print exposure and before the paper, to where the print shows it
// on a filmic scale (style.blood STYLE_TONE): open shadows, a long highlight
// roll-off. The move is one camera log H shift for all layers (x each layer's
// printing gamma), so the print's own colour at each level stays. style[5].z
// blends from the contact print (0) to the full remap (1).
#define STYLE_KNOT_LO -2.4
#define STYLE_KNOT_STEP 0.32
float style_knot(int i) {
	i = clamp(i, 0, 15);
	return u.style_curve[i >> 2][i & 3];
}
float style_remap(float h) {
	float x = (h - STYLE_KNOT_LO) / STYLE_KNOT_STEP;
	if (x <= 0.0) return style_knot(0) + x * (style_knot(1) - style_knot(0));
	if (x >= 15.0) return style_knot(15) + (x - 15.0) * (style_knot(15) - style_knot(14));
	int i = int(x);
	float t = x - float(i);
	// Catmull-Rom: smooth slope across the knots, no kinks in gradients.
	float p0 = style_knot(i - 1), p1 = style_knot(i), p2 = style_knot(i + 1), p3 = style_knot(i + 2);
	if (i == 0) p0 = 2.0 * p1 - p2;
	if (i >= 14) p3 = 2.0 * p2 - p1;
	return p1 + 0.5 * t * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)));
}
float3 style_exposure(float3 L) {
	if (u.style[4].w == 0.0) return L;
	float3 gm = max(u.print_auto.xyz, 0.05);
	const float3 w = float3(0.2, 0.5, 0.3);
	float h = dot(u.style[4].xyz - L, w) / dot(gm, w);
	float h2 = lerp(h, style_remap(h), u.style[5].z);
	return L - gm * (h2 - h);
}

// Telecine_Curve: a tone curve on the scene exposure, no print colour.
float3 telecine_output(float3 rgb, float3 L) {
	const float3 luma = float3(0.2627, 0.6780, 0.0593);
	// Scene exposure per layer, in stops from the gray card. L falls as the
	// negative gets denser, so (aim - L) / printing gamma is log H.
	float3 gm = max(u.print_auto.xyz, 0.05);
	float3 ev = (u.style[3].xyz - L) / (gm * 0.30103);
	float x = u.style[1].w * exp2(dot(ev, float3(0.2, 0.5, 0.3))); // layer weights as scan_logh_own
	float pe = u.style[1].z;
	float y = x / pow(1.0 + pow(x, pe), 1.0 / pe); // rolls off to 1; pe sets how hard
	float yb = u.style[2].x;
	y = max(yb + (1.0 - yb) * y, 1e-6);
	// Print-like colour: a fraction of the print's own log chroma, zero on grays.
	float3 lr = log(rgb);
	float3 chroma = lr - dot(lr, luma);
	return exp(log(y) + u.style[2].y * chroma);
}

// Display side of the style: chroma scale (luma kept) and black point.
float3 print_style(float3 rgb, float3 c, float3 L) {
	if (u.style[1].y > 0.5) return telecine_output(max(rgb, 1e-6), L);
	float color = u.style[5].x, black = u.style[5].y;
	if (color == 1.0 && black == 1.0) return rgb;
	const float3 luma = float3(0.2627, 0.6780, 0.0593);
	float3 res = rgb;
	if (color != 1.0) {
		float3 lr = log(max(rgb, 1e-6));
		float ll = dot(lr, luma);
		res = exp(ll + (lr - ll) * color);
	}
	// Black point: 1 keeps the paper lift, 0 moves the lift to display zero.
	float d = (1.0 - black) * u.lift.x;
	res = (res - d) / (1.0 - d);
	return max(res, 0.0);
}

// Film modes (docs/film/engine.md). Called only when u.mode.x != 0.
// Negative_Only writes the negative as a Cineon-like log scan:
//   code = 95 + 500 D per channel, value = code / 1023,
// D = scanner density above the film base. The scan LUT and the reference
// scan band are zero at zero dye by construction (engine.blood, scan_lut).

// Encode scanner densities D above base (layer order B, G, R) to output order R, G, B.
float3 mode_encode(float3 D) {
	return ((95.0 + 500.0 * D) * (1.0 / 1023.0)).zyx;
}

// Output for scanner densities d (layer order B, G, R), reference path.
float3 mode_output_density(float3 d) {
	return mode_encode(d);
}

// LUT path: negative dye amounts c. The LUT is bound as scan_lut (encode_output).
// Subtract its value at zero dye: the trilinear fetch need not hit exact zero.
float3 mode_output(float3 c, Texture3D<float4> lut) {
	float3 c0 = (0.0 - u.neg_lo.xyz) * u.neg_scale.xyz;
	float3 D = lut3(lut, (c - u.neg_lo.xyz) * u.neg_scale.xyz, HW) - lut3(lut, c0, HW);
	return mode_encode(D);
}

Texture2D<float4> op_D : register(t32);
Texture3D<float4> op_print_lut : register(t33);
Texture2D<float4> op_pcurves : register(t34);
Texture3D<float4> op_view_lut : register(t35);
RWTexture2D<float4> op_out : register(u36);
Texture2D<float4> op_mask : register(t37);
Texture2D<float4> op_bias : register(t38);

// Stock character (film.metal includes look.h here; look.blood). u.look[0].x = 0 is identity.
//   look[0]: x amount, y black (display Y), z shoulder start Y, w shoulder scale
//   look[1]: xy OkLab a b tint at black, zw at white
//   look[2]: x chroma, y green hue move (rad), z green chroma, w share of the tints on skin
//   look[3]: x blue hue move (rad), y blue chroma, z red chroma, w contrast amount
static const float3x3 LOOK_LMS = float3x3(0.6166884, 0.3601591, 0.0230433,
                                          0.2651402, 0.6358565, 0.0990302,
                                          0.1001506, 0.2040043, 0.6963247);
static const float3x3 LOOK_RGB = float3x3(2.1401406, -1.2463560, 0.1064317,
                                          -0.8848324, 2.1631726, -0.2783615,
                                          -0.0485791, -0.4544909, 1.5023562);
static const float3x3 OK_LAB = float3x3(0.2104542553, 0.7936177850, -0.0040720468,
                                        1.9779984951, -2.4285922050, 0.4505937099,
                                        0.0259040371, 0.7827717662, -0.8086757660);
static const float3x3 OK_LMS = float3x3(1.0, 0.3963377774, 0.2158037573,
                                        1.0, -0.1055613458, -0.0638541728,
                                        1.0, -0.0894841775, -1.2914855480);

float look_band(float h, float c, float w) {
	float d = abs(h - c);
	d = min(d, 6.2831853 - d);
	float t = saturate(1.0 - d / w);
	return t * t * (3.0 - 2.0 * t);
}

float3 look_character(float3 rgb) {
	float k = u.look[0].x;
	if (k == 0.0) return rgb;
	float strength = u.look[3].w > 0.0 ? max(k, 1.0) : 1.0;
	float3 x0 = max(rgb, 0.0);
	const float3 luma = float3(0.2627, 0.6780, 0.0593);
	float y = dot(x0, luma);
	float v = y;
	if (u.look[3].w > 0.0 && y > 0.0 && y < 1.0) {
		float g = 1.0 + 0.4 * u.look[3].w * strength;
		float a = pow(y / 0.18, g), b = pow((1.0 - y) / 0.82, g);
		v = a / (a + (0.82 / 0.18) * b);
	}
	float s = u.look[0].z, e = u.look[0].w;
	float y2 = v > s ? s + (v - s) * e / (e + v - s) : v;
	float black = min(u.look[0].y * strength, 0.1);
	y2 = black + (1.0 - black) * y2;
	float3 c = y > 1e-7 ? x0 * (y2 / y) : float3(y2, y2, y2);
	float3 lms = mul(LOOK_LMS, c);
	lms = sign(lms) * pow(abs(lms), 1.0 / 3.0);
	float3 lab = mul(OK_LAB, lms);
	float C = length(lab.yz);
	float h = atan2(lab.z, lab.y);
	if (h < 0.0) h += 6.2831853;
	float wr = look_band(h, 0.51, 0.45);
	float ws = look_band(h, 1.05, 0.40) * saturate(C * 20.0);
	float wg = look_band(h, 2.36, 0.70);
	float wb = look_band(h, 4.36, 0.70);
	h += strength * (wg * u.look[2].y + wb * u.look[3].x);
	float cs = u.look[2].x * (1.0 + wg * (u.look[2].z - 1.0)) * (1.0 + wb * (u.look[3].y - 1.0)) * (1.0 + wr * (u.look[3].z - 1.0));
	if (strength > 1.0) cs = pow(max(cs, 1e-5), strength);
	cs = lerp(cs, min(cs, 1.0), ws);
	float2 ab = C * cs * float2(cos(h), sin(h));
	float L = lab.x;
	float t0 = saturate(1.0 - L / 0.6);
	float t1 = smoothstep(0.55, 1.0, L);
	ab += strength * (t0 * t0 * u.look[1].xy + t1 * u.look[1].zw) * lerp(1.0, u.look[2].w, ws);
	lms = mul(OK_LMS, float3(L, ab));
	float3 o = mul(LOOK_RGB, lms * lms * lms);
	return lerp(rgb, o, u.look[3].w > 0.0 ? min(k, 1.0) : k);
}

float3 output_rgb(float3 c) {
	if (u.mode.x != 0.0) return mode_output(c, op_print_lut);
	c = lab_density(c);
	if (u.path == PATH_SCAN) {
		float3 sd = lut3(op_print_lut, (c - u.neg_lo.xyz) * u.neg_scale.xyz, HW);
		sd += u.lift.z * (c.x + c.y + c.z) * (1.0 / 3.0);
		sd = wb_scan(sd);
		float3 rgb = scan_tone(sd, op_pcurves);
		if (u.flags & FF_BW_SCAN) rgb = bw_scan_white(rgb, op_pcurves);
		return look_character(rgb);
	}
	float3 cp = c;
	float3 L = 0.0;
	if (u.path == PATH_PRINT) {
		L = print_exposure(c, lut3(op_print_lut, (c - u.neg_lo.xyz) * u.neg_scale.xyz, HW));
		L = style_exposure(wb_print(L));
		cp = curve3(op_pcurves, 0, L, u.curve_dom.z, u.curve_dom.w, HW);
		if (u.flags & FF_MG) cp = float3(cp.x + cp.z, cp.x + cp.z, cp.x + cp.z);
		if (u.flags & FF_TONE) cp = tone_silver(cp.x);
	}
	float3 rgb = view_print(cp, lut3(op_view_lut, (cp - u.prt_lo.xyz) * u.prt_scale.xyz, HW));
	if (u.path == PATH_PRINT) rgb = print_style(rgb, c, L);
	if (u.flags & FF_DEBUG) return cp;
	return look_character(rgb);
}

// Grain mean correction.
struct Grain_Bias_Uniforms {
	int2  rem;
	uint  block;
	float rho;
	float d_max;
	uint  n;
	float2 _pad;
};
cbuffer Grain_Bias_CB : register(b2) { Grain_Bias_Uniforms gb; };
cbuffer Grain_Sigma_CB : register(b3) { float4 gsigma[64]; };
RWTexture2D<float4> gb_bias : register(u36);

[numthreads(16, 16, 1)]
void film_grain_bias(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	if (any(gid >= wm_grid.xy) || any(gid >= rwdim(gb_bias))) return;
	int B = int(gb.block);
	int2 b0 = int2(gid) * B - gb.rem;
	int2 size = int2(tdim(op_D));
	float3 c = 0.0;
	float n = 0.0;
	for (int y = max(b0.y, 0); y < min(b0.y + B, size.y); y++) {
		for (int x = max(b0.x, 0); x < min(b0.x + B, size.x); x++) {
			c += op_D[uint2(x, y)].xyz;
			n += 1.0;
		}
	}
	if (n == 0.0) {
		gb_bias[gid] = float4(0.0, 0.0, 0.0, 0.0);
		return;
	}
	c /= n;
	float3 sg;
	[unroll] for (int i = 0; i < 3; i++) {
		float x = clamp(c[i] / gb.d_max, 0.0, 1.0) * float(gb.n - 1);
		uint k = min(uint(x), gb.n - 2);
		sg[i] = lerp(gsigma[k][i], gsigma[k + 1][i], x - float(k));
	}
	float3 f0 = output_rgb(c);
	float3 ind = 0.0;
	if (gb.rho < 1.0) {
		[unroll] for (int i2 = 0; i2 < 3; i2++) {
			float3 e = 0.0;
			e[i2] = sg[i2];
			ind += 0.5 * (output_rgb(c + e) + output_rgb(max(c - e, 0.0))) - f0;
		}
	}
	float3 joint = 0.0;
	if (gb.rho > 0.0) joint = 0.5 * (output_rgb(c + sg) + output_rgb(max(c - sg, 0.0))) - f0;
	gb_bias[gid] = float4((1.0 - gb.rho) * ind + gb.rho * joint, 0.0);
}

float3 grain_bias_at(uint2 gid) {
	float2 p = (float2(gid) + 0.5 + u.gbias.xy) / u.gbias.z;
	if (ANCHORED) return bilinear_px(op_bias, (float2(gid) + 0.5 + u.gbias.xy) * u.gbias.w).xyz;
	return op_bias.SampleLevel(lin_smp, p / float2(tdim(op_bias)), 0).xyz;
}

[numthreads(16, 16, 1)]
void film_output(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	if (any(gid >= wm_grid.xy) || any(gid >= rwdim(op_out))) return;
	float4 d = op_D[gid];
	float3 c = d.xyz;
	if (u.flags & FF_BORDER) {
		c = border_density(c, op_mask[gid]);
		d.w = 1.0;
	}
	float3 rgb = output_rgb(c);
	if (u.flags & FF_GBIAS) rgb -= grain_bias_at(gid);
	op_out[gid] = float4(max(rgb, 0.0), d.w);
}

ByteAddressBuffer rt_out : register(t2);

[numthreads(16, 16, 1)]
void film_output_ref(uint3 id : SV_DispatchThreadID) {
	uint2 gid = id.xy;
	if (any(gid >= wm_grid.xy) || any(gid >= rwdim(op_out))) return;
	float4 d = op_D[gid];
	float3 c = d.xyz;
	if (u.flags & FF_BORDER) {
		c = border_density(c, op_mask[gid]);
		d.w = 1.0;
	}
	float3 rgb;
	bool neg_only = u.mode.x != 0.0;
	if (!neg_only) c = lab_density(c);
	if (neg_only) {
		rgb = mode_output_density(-log10f(max(ref_sum(rt_out, RT_SCAN, rt_range(rt_out, 2), c), float3(1e-30, 1e-30, 1e-30))));
	} else if (u.path == PATH_SCAN) {
		float3 sd = -log10f(max(ref_sum(rt_out, RT_SCAN, rt_range(rt_out, 2), c), float3(1e-30, 1e-30, 1e-30)));
		sd += u.lift.z * (c.x + c.y + c.z) * (1.0 / 3.0);
		sd = wb_scan(sd);
		rgb = scan_tone(sd, op_pcurves);
		if (u.flags & FF_BW_SCAN) rgb = bw_scan_white(rgb, op_pcurves);
	} else {
		float3 cp = c;
		float3 L = 0.0;
		if (u.path == PATH_PRINT) {
			L = print_exposure(c, log10f(max(ref_sum(rt_out, RT_PRINT, rt_range(rt_out, 0), c), float3(1e-30, 1e-30, 1e-30))));
			L = style_exposure(wb_print(L));
			cp = curve3(op_pcurves, 0, L, u.curve_dom.z, u.curve_dom.w, HW);
			if (u.flags & FF_MG) cp = float3(cp.x + cp.z, cp.x + cp.z, cp.x + cp.z);
			if (u.flags & FF_TONE) cp = tone_silver(cp.x);
		}
		rgb = view_print(cp, -log10f(max(ref_sum(rt_out, RT_VIEW, rt_range(rt_out, 1), cp), float3(1e-12, 1e-12, 1e-12))));
		if (u.path == PATH_PRINT) rgb = print_style(rgb, c, L);
	}
	if (!neg_only) rgb = look_character(rgb);
	if (u.flags & FF_GBIAS) rgb -= grain_bias_at(gid);
	op_out[gid] = float4(max(rgb, 0.0), d.w);
}

// ---------------------------------------------------------------------------
// Scene analysis of the lab auto balance (see film.metal film_scan_stats).

#define SS_N 512
#define SS_SAMPLES 16384.0
#define SS_BINS 128
#define SS_LO -4.0
#define SS_HI 4.0

Texture2D<float4> ss_H : register(t32);
Texture2D<float4> ss_curves : register(t33);
Texture3D<float4> ss_scan : register(t34);
Texture2D<float4> ss_st : register(t35);
RWByteAddressBuffer stats_rw : register(u1);

float4 stat_rw(uint i) { return asfloat(stats_rw.Load4(i * 16)); }
void stat_set(uint i, float4 v) { stats_rw.Store4(i * 16, asuint(v)); }

bool scan_pixel(uint2 p, out float l, out float2 k, out float rel, out float3 t, out float4 t0) {
	l = 0.0; k = 0.0; rel = 0.0; t = 0.0; t0 = 0.0;
	float4 v = ss_H[p];
	if (v.w <= 0.0) return false;
	float3 L = log_exposure(v.xyz);
	float3 c = develop_pixel(L, inhibitor(curve3(ss_curves, 0, L, u.curve_dom.x, u.curve_dom.y, HW)), ss_curves);
	float3 sd0 = lut3(ss_scan, (c - u.neg_lo.xyz) * u.neg_scale.xyz, HW);
	float3 sd = sd0 + u.lift.z * (c.x + c.y + c.z) * (1.0 / 3.0);
	float3 x = scan_logh_own(sd, ss_st);
	t = exp10f(-sd);
	l = dot(x, float3(0.2, 0.5, 0.3));
	t0 = float4(exp10f(-sd0), u.lift.z > 0.0 ? l - dot(scan_logh_own(sd0, ss_st), float3(0.2, 0.5, 0.3)) : 0.0);
	k = float2(x.z - x.y, x.x - x.y);
	float3 r = curve3(ss_st, 2, x, u.scan_dom.z, u.scan_dom.w, HW);
	rel = smoothstep(0.25, 0.7, min(r.x, min(r.y, r.z)));
	return true;
}

#define PT_AIM -0.15
#define PT_SLOPE 0.65
#define PT_DEAD 0.05
#define PT_MAX 0.6

float print_timing_of(float li) {
	float e = PT_SLOPE * (li - PT_AIM);
	e -= PT_DEAD * tanh(e / PT_DEAD);
	return -clamp(e, -PT_MAX, PT_MAX);
}

float print_timing_full(float l0, float ls) {
	return print_timing_of(l0) - clamp(ls, 0.0, 1.5);
}

float4 print_timing(float4 tsum, float4 tsum0) {
	if (tsum.w < 16.0) return 0.0;
	const float3 lw = float3(0.2, 0.5, 0.3);
	float li = dot(scan_logh_own(-log10f(max(tsum.xyz / tsum.w, float3(1e-6, 1e-6, 1e-6))), ss_st), lw);
	float l0 = dot(scan_logh_own(-log10f(max(tsum0.xyz / tsum.w, float3(1e-6, 1e-6, 1e-6))), ss_st), lw);
	return float4(print_timing_full(l0, 0.0), li, l0, 0.0);
}

float scan_level(float y, float lo, float hi) {
	for (int i = 0; i < 24; i++) {
		float m = 0.5 * (lo + hi);
		if (scan_curve(0.18 * exp10f(m), ss_st) < y) lo = m; else hi = m;
	}
	return 0.5 * (lo + hi);
}

groupshared uint ss_hist[SS_BINS];
groupshared uint ss_hist0[SS_BINS];
groupshared float4 ss_acc[SS_N];
groupshared float4 ss_acc2[SS_N];
groupshared float4 ss_shared_v;
groupshared float2 ss_shared_e;

[numthreads(SS_N, 1, 1)]
void film_scan_stats(uint lid : SV_GroupIndex) {
	uint w, h;
	ss_H.GetDimensions(w, h);
	uint sd = max(uint(ceil(sqrt(float(w * h) / SS_SAMPLES))), 1u);
	uint sw = (w + sd - 1) / sd, n = sw * ((h + sd - 1) / sd);
	for (uint b = lid; b < SS_BINS; b += SS_N) {
		ss_hist[b] = 0;
		ss_hist0[b] = 0;
	}
	GroupMemoryBarrierWithGroupSync();
	float4 tsum = 0.0;
	float4 tsum0 = 0.0;
	for (uint i = lid; i < n; i += SS_N) {
		float l, rel; float2 k; float3 t; float4 t0;
		if (!scan_pixel(uint2(i % sw, i / sw) * sd, l, k, rel, t, t0)) continue;
		tsum += float4(t, 1.0);
		tsum0 += t0;
		uint bb = uint(clamp((l - SS_LO) / (SS_HI - SS_LO) * SS_BINS, 0.0, float(SS_BINS - 1)));
		InterlockedAdd(ss_hist[bb], 1u);
		if (u.lift.z > 0.0) {
			uint b0 = uint(clamp((l - t0.w - SS_LO) / (SS_HI - SS_LO) * SS_BINS, 0.0, float(SS_BINS - 1)));
			InterlockedAdd(ss_hist0[b0], 1u);
		}
	}
	ss_acc[lid] = tsum;
	ss_acc2[lid] = tsum0;
	GroupMemoryBarrierWithGroupSync();
	[unroll] for (uint s = SS_N / 2; s > 0; s >>= 1) {
		if (lid < s) {
			ss_acc[lid] += ss_acc[lid + s];
			ss_acc2[lid] += ss_acc2[lid + s];
		}
		GroupMemoryBarrierWithGroupSync();
	}
	// Thread 0 keeps the stats it writes in registers (no device read back).
	float4 st5 = 0.0;
	if (lid == 0) {
		st5 = print_timing(ss_acc[0], ss_acc2[0]);
		uint total = 0;
		for (uint bi = 0; bi < SS_BINS; bi++) total += ss_hist[bi];
		float pts[5] = {0.05, 0.5, 0.97, 0.01, 0.99};
		float res[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
		for (int q = 0; q < 5; q++) {
			uint need = uint(pts[q] * float(total)), run = 0;
			for (uint b2 = 0; b2 < SS_BINS; b2++) {
				uint c = ss_hist[b2];
				if (run + c > need) {
					float f = c > 0 ? float(need - run) / float(c) : 0.5;
					res[q] = SS_LO + (float(b2) + f) * (SS_HI - SS_LO) / float(SS_BINS);
					break;
				}
				run += c;
			}
		}
		ss_shared_v = float4(res[0], res[1], res[2], float(total));
		ss_shared_e = float2(res[3], res[4]);
		if (u.lift.z > 0.0 && total > 0) {
			uint need = total / 2, run = 0;
			float m0 = res[1];
			for (uint b3 = 0; b3 < SS_BINS; b3++) {
				uint c = ss_hist0[b3];
				if (run + c > need) {
					m0 = SS_LO + (float(b3) + (c > 0 ? float(need - run) / float(c) : 0.5)) * (SS_HI - SS_LO) / float(SS_BINS);
					break;
				}
				run += c;
			}
			st5.w = max(res[1] - m0, 0.0);
			st5.x = print_timing_full(st5.z, st5.w);
		}
	}
	GroupMemoryBarrierWithGroupSync();
	float4 pv = ss_shared_v;
	// Too few pixels: the passes below still run (group barriers) but write nothing.
	bool empty = pv.w < 16.0;
	float lo = pv.x, hi = pv.z;
	float band = max(0.25 * (hi - lo), 0.05);
	float2 ax = u.scan_auto.xy, pe = float2(-ax.y, ax.x);
	float4 est = 0.0;
	float frac = 0.0;
	float wlo = lerp(pv.y, hi, 0.5);
	[unroll] for (int step = 0; step < 2; step++) {
		float4 t4 = 0.0, t5 = 0.0;
		for (uint i = lid; i < (empty ? 0 : n); i += SS_N) {
			float l, rel; float2 k; float3 t; float4 t0;
			if (!scan_pixel(uint2(i % sw, i / sw) * sd, l, k, rel, t, t0)) continue;
			float wl = smoothstep(lo, lo + band, l) * (1.0 - smoothstep(hi - band, hi, l));
			float wh = smoothstep(wlo, hi, l) * (1.0 - smoothstep(hi + 0.2, hi + 0.4, l));
			float a = dot(k, ax), b4 = dot(k, pe);
			float wn = rel * exp(-b4 * b4 / (2.0 * 0.12 * 0.12));
			if (u.scan_auto.w > 0.0) wn *= exp(-a * a / (2.0 * u.scan_auto.w * u.scan_auto.w));
			float wm = wn, ww = wn;
			if (step == 1) {
				wm *= exp(-(a - est.x) * (a - est.x) / (2.0 * 0.3 * 0.3));
				ww *= exp(-(a - est.z) * (a - est.z) / (2.0 * 0.3 * 0.3));
			}
			t4 += float4(a, b4, 1.0, 0.0) * (wm * wl) + float4(0.0, 0.0, 0.0, wl);
			t5 += float4(a, b4, 1.0, 0.0) * (ww * wh);
		}
		ss_acc[lid] = t4;
		ss_acc2[lid] = t5;
		GroupMemoryBarrierWithGroupSync();
		[unroll] for (uint s2 = SS_N / 2; s2 > 0; s2 >>= 1) {
			if (lid < s2) {
				ss_acc[lid] += ss_acc[lid + s2];
				ss_acc2[lid] += ss_acc2[lid + s2];
			}
			GroupMemoryBarrierWithGroupSync();
		}
		float4 tt = ss_acc[0], tw = ss_acc2[0];
		GroupMemoryBarrierWithGroupSync();
		if (tt.z > 1e-6) est.xy = tt.xy / tt.z;
		est.zw = tw.z > 1e-6 ? tw.xy / tw.z : est.xy;
		frac = tt.w > 1e-6 ? tt.z / tt.w : 0.0;
	}
	if (lid != 0) return;
	if (empty) {
		stat_set(0, 0.0);
		stat_set(1, 0.0);
		stat_set(3, 0.0);
		stat_set(4, float4(1.0, 1.0, 0.0, 0.0));
		stat_set(5, 0.0);
		return;
	}
	float2 cast = est.xy * est.zw > 0.0 ? sign(est.xy) * min(abs(est.xy), abs(est.zw)) : float2(0.0, 0.0);
	float guard = smoothstep(0.04, 0.2, frac);
	float2 cc = -guard * (0.9 * clamp(cast.x, -u.scan_auto.z, u.scan_auto.z) * ax + 0.6 * clamp(cast.y, -u.print_auto.w, u.print_auto.w) * pe);
	float3 corr = float3(cc.y, 0.0, cc.x);
	corr -= dot(corr, float3(0.2, 0.5, 0.3));
	float e = 0.5 * (pv.y + 0.2) + 0.5 * (pv.z - 0.65);
	float dens = -0.6 * tanh(0.8 * e / 0.6);
	float3 c0 = corr + dens;
	if (u.scan_fix.w > 0.0) c0 *= u.scan_rel.xyz;
	stat_set(0, float4(c0, frac));
	stat_set(1, float4(pv.x, pv.y, pv.z, dens));
	stat_set(2, est);
	float4 st3 = float4(cast, frac, 0.0);
	float2 k = 1.0;
	if (u.path == PATH_SCAN) {
		float xw = ss_shared_e.y + dens;
		float xt = scan_level(0.906, 0.0, 3.0);
		if (xw > 0.05) k.x = clamp(xt / xw, 1.0, 2.2);
		// Black point (film.metal): the 1 % point toward L* 5, at most x1.2.
		float xb = ss_shared_e.x + dens;
		float xbt = scan_level(0.0055, -3.0, 0.0);
		if (xb < -0.05) k.y = clamp(xbt / xb, 1.0, 1.2);
	}
	stat_set(4, float4(k, ss_shared_e));
	if (u.meter.x > 0.0) {
		// Low-key frame: the metered point moves to the lit subject.
		float med = lerp(pv.y, pv.z, u.meter_key.x) - u.meter.z;
		if (u.path == PATH_SCAN) {
			float dens0 = -0.6 * tanh(0.8 * (e - u.meter.z) / 0.6);
			[unroll] for (int a = 0; a < 2; a++) {
				float2 kk = a == 1 ? k : float2(1.0, 1.0);
				float lo2 = -1.0, hi2 = 1.0;
				for (int i = 0; i < 20; i++) {
					float mm = 0.5 * (lo2 + hi2);
					float y = scan_curve(scan_stretch(0.18 * exp10f(med + float(a) * dens0 + mm), kk), ss_st);
					if (y < u.meter.x) lo2 = mm; else hi2 = mm;
				}
				if (a == 1) st5.z = 0.5 * (lo2 + hi2);
				else st3.w = 0.5 * (lo2 + hi2);
			}
		} else {
			st3.w = print_timing_full(st5.z - u.meter.z, st5.w);
		}
	}
	stat_set(3, st3);
	stat_set(5, st5);
}

// Balance bound (wb.h, engine.md), a pass after film_scan_stats. Limits the
// auto balance stats[0].xyz to +-bound (log); the exposure part (dens,
// stats[1].w) is kept, so the light is corrected, not the film. The app dispatches
// it as one group of one thread (engine.blood, balance_bound > 0).
[numthreads(1, 1, 1)]
void film_balance_bound() {
	float bnd = u.wb[5].w;
	float3 rel = u.scan_fix.w > 0.0 ? u.scan_rel.xyz : float3(1.0, 1.0, 1.0);
	float3 d = stat_rw(1).w * rel;
	float4 s0 = stat_rw(0);
	s0.xyz = clamp(s0.xyz - d, -bnd, bnd) + d;
	stat_set(0, s0);
}

// Windows only: clear a texture (no render passes in winmetal).
RWTexture2D<float4> clr_dst : register(u32);

[numthreads(16, 16, 1)]
void wm_clear(uint3 id : SV_DispatchThreadID) {
	if (any(id.xy >= wm_grid.xy)) return;
	clr_dst[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
}
