// Ghest film engine, colour stages (docs/film/science.md 5.2, 5.3).
// Layer order B, G, R in xyz; dye order Y, M, C. w carries the coverage alpha.
// Spectral grid 380..780 nm, 5 nm (81 bands).
#include <metal_stdlib>
using namespace metal;

#define NL 81
#define COEF_N 128
#define CURVE_N 4096
#define LUT_N 65

struct Stock_Spectra {
	float sens[3][NL]; // linear layer sensitivity
	float dye[3][NL];  // spectral density per unit dye amount
	float dmin[NL];
};

struct Spectra {
	float cmf[3][NL];
	float d65[NL];     // Y-normalized
	float scene[NL];   // light that relights the scene reflectances
	float lamp[NL];    // printer lamp
	float view[NL];    // viewing light, Y-normalized
	float scanner[3][NL];
	Stock_Spectra neg;
	Stock_Spectra prt;
};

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
	uint   _pad[3];
};

static inline float sigmoid(float z) { return 0.5 + 0.5 * z * rsqrt(1.0 + z * z); }

static inline constant Stock_Spectra& stock_of(constant Spectra& s, uint which) {
	return which == 0 ? s.neg : s.prt;
}

// ---------------------------------------------------------------------------
// Natural reflectance prior (upsample.blood): the Otsu et al. 2018 basis of
// measured reflectances, a tree on xy made soft (logistic splits of width
// PRIOR_TAU), solved per cluster so the spectrum has the target colour,
// clamped to (0, 1); its logit z0 is the base of the sigmoid below. Near
// skin chromaticities a ninth cluster (NIST skin set, slot PRIOR_N of w / a)
// takes over (upsample.blood skin_weight).

#define PRIOR_N 8
#define PRIOR_K 9 // clusters with the skin cluster
#define PRIOR_TAU 0.04
#define PRIOR_FLAT 0.02
#define PRIOR_NEUTRAL 0.1

struct Prior {
	float4 sel[PRIOR_N];      // xy threshold, axis, child if <=, child if > (negative: node -child, else cluster)
	float4 xyz_rgb[3];        // white-normalized Rec.2020 -> XYZ, rows
	float4 mrgb[PRIOR_N];     // rgb of each cluster mean
	float4 minv[PRIOR_N][3];  // inverse of the rgb of each cluster basis, rows
	float  mean[PRIOR_N][NL];
	float  basis[PRIOR_N][3][NL];
	float  dev[NL];           // shape of the prior at white relative to flat (divided out near white)
	uint   n_sel;
	uint   n;
	uint   _pad[5];
	float4 skin_mrgb;
	float4 skin_minv[3];
	float  skin_mean[NL];
	float  skin_basis[3][NL];
	float4 skin_mu;           // xy mean, inner, outer (outer 0: none)
	float4 skin_icov;         // a, b, c of the inverse xy covariance
	float4 skin_gate;         // distance from white: skin weight 0, full
};

// Brightness target (rgb sum) for a chromaticity: 0.8 at white, 0.25 on the edge.
static float fit_brightness(float3 b) {
	float e = saturate((1.0 / 3.0 - min(b.x, min(b.y, b.z))) * 3.0);
	return 0.8 - 0.55 * e;
}

// Cluster weights w, basis weights a and the neutral flattening factor nf of
// chromaticity b.
static void prior_weights(device const Prior& p, float3 b, thread float* w, thread float3* a, thread float& nf) {
	float t = saturate((length(b - 1.0 / 3.0) - PRIOR_FLAT) / (PRIOR_NEUTRAL - PRIOR_FLAT));
	nf = 1.0 - t * t * (3.0 - 2.0 * t);
	float3 rgb = b * fit_brightness(b);
	float3 xyz = float3(dot(p.xyz_rgb[0].xyz, rgb), dot(p.xyz_rgb[1].xyz, rgb), dot(p.xyz_rgb[2].xyz, rgb));
	float2 xy = xyz.xy / max(xyz.x + xyz.y + xyz.z, 1e-12);
	float node[PRIOR_N];
	for (uint k = 0; k < PRIOR_N; k++) {
		node[k] = 0.0;
		w[k] = 0.0;
		a[k] = 0.0;
	}
	node[0] = 1.0;
	// Children have larger node indices than their parents: one pass top-down.
	for (uint i = 0; i < p.n_sel; i++) {
		if (node[i] == 0.0) continue;
		float4 r = p.sel[i];
		float s = 1.0 / (1.0 + exp(-(xy[int(r.y)] - r.x) / PRIOR_TAU));
		float q0 = node[i] * (1.0 - s), q1 = node[i] * s;
		if (r.z < 0.0) node[int(-r.z)] += q0; else w[int(r.z)] += q0;
		if (r.w < 0.0) node[int(-r.w)] += q1; else w[int(r.w)] += q1;
	}
	for (uint k = 0; k < p.n; k++) {
		if (w[k] < 1e-6) continue;
		float3 d = rgb - p.mrgb[k].xyz;
		a[k] = float3(dot(p.minv[k][0].xyz, d), dot(p.minv[k][1].xyz, d), dot(p.minv[k][2].xyz, d));
	}
	w[PRIOR_N] = 0.0;
	a[PRIOR_N] = 0.0;
	if (p.skin_mu.w > p.skin_mu.z) {
		float2 e = xy - p.skin_mu.xy;
		float m = sqrt(max(p.skin_icov.x * e.x * e.x + 2.0 * p.skin_icov.y * e.x * e.y + p.skin_icov.z * e.y * e.y, 0.0));
		float t = saturate((m - p.skin_mu.z) / (p.skin_mu.w - p.skin_mu.z));
		float g = saturate((length(b - 1.0 / 3.0) - p.skin_gate.x) / (p.skin_gate.y - p.skin_gate.x));
		float sw = (1.0 - t * t * (3.0 - 2.0 * t)) * g * g * (3.0 - 2.0 * g); // only as saturated as skin
		for (uint k = 0; k < p.n; k++) w[k] *= 1.0 - sw;
		w[PRIOR_N] = sw;
		float3 d = rgb - p.skin_mrgb.xyz;
		a[PRIOR_N] = float3(dot(p.skin_minv[0].xyz, d), dot(p.skin_minv[1].xyz, d), dot(p.skin_minv[2].xyz, d));
	}
}

// Logit of the prior at band i.
static float prior_z(device const Prior& p, thread const float* w, thread const float3* a, float nf, int i) {
	float r = 0.0;
	for (uint k = 0; k < p.n; k++) {
		if (w[k] < 1e-6) continue;
		r += w[k] * (p.mean[k][i] + a[k].x * p.basis[k][0][i] + a[k].y * p.basis[k][1][i] + a[k].z * p.basis[k][2][i]);
	}
	float3 s = a[PRIOR_N];
	if (w[PRIOR_N] >= 1e-6) r += w[PRIOR_N] * (p.skin_mean[i] + s.x * p.skin_basis[0][i] + s.y * p.skin_basis[1][i] + s.z * p.skin_basis[2][i]);
	r /= 1.0 + nf * p.dev[i];
	float u = 2.0 * clamp(r, 1e-3, 1.0 - 1e-3) - 1.0;
	return u * rsqrt(1.0 - u * u);
}

// ---------------------------------------------------------------------------
// Coefficient table: per chromaticity of the Rec.2020 triangle, the quadratic
// correction c of the reflectance S(z0 + c.x x^2 + c.y x + c.z) (Jakob & Hanika
// 2019 on top of the natural prior z0). Texel (i, j): s = r + g = i / (N - 1),
// t = g / (r + g) = j / (N - 1). Stores (c0, c1, c2, alpha) with alpha scaling
// the reflectance to rgb sum 1. Fit by Levenberg-Marquardt with a continuation
// from the prior's own colour.

#define LANE_BANDS 3 // ceil(NL / 32)

// w: per band rgb weights (white-normalized Rec.2020 of cmf * D65). The 32
// lanes of a SIMD group share the bands of one texel; z0: the prior of the
// lane's bands.
static void refl_rgb(float3 c, constant float4* w, thread const float* z0, uint lane, thread float3& rgb, thread float3x3& J) {
	rgb = 0.0;
	J = float3x3(0.0);
	for (int j = 0; j < LANE_BANDS; j++) {
		int i = int(lane) + 32 * j;
		if (i >= NL) break;
		float x = float(i) * (1.0 / float(NL - 1));
		float z = z0[j] + (c.x * x + c.y) * x + c.z;
		float r = rsqrt(1.0 + z * z);
		float S = 0.5 + 0.5 * z * r;
		float3 g = (0.5 * r * r * r) * float3(x * x, x, 1.0); // d S / d c
		float3 wi = w[i].xyz;
		rgb += S * wi;
		J[0] += g * wi.x; // J[j][m] = d rgb_j / d c_m
		J[1] += g * wi.y;
		J[2] += g * wi.z;
	}
	rgb = simd_sum(rgb);
	J = float3x3(simd_sum(J[0]), simd_sum(J[1]), simd_sum(J[2]));
}

// Residual: chromaticity (2 rows) and a weak pull of log brightness toward a
// target that falls with saturation, which keeps the coefficients small (smooth
// spectra) instead of the box spectra of the brightest reflectance.
// Jacobian: column m = d r / d c_m.
static float3 fit_residual(float3 c, float3 target, float st, constant float4* w, thread const float* z0, uint lane, thread float3x3& Jr) {
	float3 rgb;
	float3x3 J;
	refl_rgb(c, w, z0, lane, rgb, J);
	float S = max(rgb.x + rgb.y + rgb.z, 1e-6);
	float3 dS = J[0] + J[1] + J[2];
	const float wb = 0.05;
	float3 r = float3(rgb.x / S - target.x, rgb.y / S - target.y, wb * (log(S) - log(st)));
	float3 d0 = (J[0] * S - rgb.x * dS) / (S * S);
	float3 d1 = (J[1] * S - rgb.y * dS) / (S * S);
	float3 d2 = wb * dS / S;
	Jr = float3x3(float3(d0.x, d1.x, d2.x), float3(d0.y, d1.y, d2.y), float3(d0.z, d1.z, d2.z));
	return r;
}

static float3 texel_chromaticity(uint2 gid) {
	float sr = float(gid.x) / float(COEF_N - 1);
	float tg = float(gid.y) / float(COEF_N - 1);
	return float3(sr * (1.0 - tg), sr * tg, 1.0 - sr);
}

// Dispatch (32 * COEF_N, COEF_N) threads in groups 32 wide: one SIMD group per texel.
// The prior's logit per texel and band goes to z0_out (half, texel-major)
// for the exposure table and the reference kernel.
kernel void coef_fit(constant float4* w [[buffer(0)]],
                     device const Prior& prior [[buffer(1)]],
                     device half* z0_out [[buffer(2)]],
                     constant uint& row0 [[buffer(3)]],
                     texture2d<float, access::write> out [[texture(0)]],
                     uint2 tpos [[thread_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
	uint2 gid = uint2(tpos.x / 32, tpos.y + row0);
	if (any(gid >= uint2(COEF_N))) return;
	float3 b = texel_chromaticity(gid);
	float pw[PRIOR_K];
	float3 pa[PRIOR_K];
	float nf;
	prior_weights(prior, b, pw, pa, nf);
	float z0[LANE_BANDS];
	for (int j = 0; j < LANE_BANDS; j++) {
		int i = int(lane) + 32 * j;
		z0[j] = i < NL ? prior_z(prior, pw, pa, nf, i) : 0.0;
		if (i < NL) z0_out[(gid.y * COEF_N + gid.x) * NL + uint(i)] = half(z0[j]);
	}
	float3 c = 0.0;
	float st_end = fit_brightness(b);
	// Continuation from the prior's own colour and brightness.
	float3 rgb0;
	float3x3 J0;
	refl_rgb(c, w, z0, lane, rgb0, J0);
	float S0 = max(rgb0.x + rgb0.y + rgb0.z, 1e-6);
	float3 b0 = rgb0 / S0;
	const int STEPS = 16;
	for (int k = 1; k <= STEPS; k++) {
		float f = float(k) / float(STEPS);
		float3 target = mix(b0, b, f);
		float st = exp(mix(log(S0), log(st_end), f));
		float mu = 1e-3;
		float3x3 J;
		float3 r = fit_residual(c, target, st, w, z0, lane, J);
		float cost = dot(r, r);
		for (int it = 0; it < 14; it++) {
			float3x3 A = transpose(J) * J;
			float3 g = transpose(J) * r;
			float3x3 Ad = A;
			for (int m = 0; m < 3; m++) Ad[m][m] += mu * (A[m][m] + 1e-9);
			float det = determinant(Ad);
			if (det == 0.0) break;
			// Ad is symmetric: the cross products of its columns are the rows of the adjugate.
			float3 dc = -(float3x3(cross(Ad[1], Ad[2]), cross(Ad[2], Ad[0]), cross(Ad[0], Ad[1])) * g) / det;
			float3x3 Jn;
			float3 cn = clamp(c + dc, float3(-1e4), float3(1e4));
			float3 rn = fit_residual(cn, target, st, w, z0, lane, Jn);
			float cn2 = dot(rn, rn);
			if (cn2 < cost) {
				c = cn; r = rn; J = Jn; cost = cn2;
				mu = max(mu * 0.3, 1e-7);
			} else {
				mu = min(mu * 4.0, 1e7);
			}
		}
	}
	float3 rgb;
	float3x3 Jd;
	refl_rgb(c, w, z0, lane, rgb, Jd);
	float S = max(rgb.x + rgb.y + rgb.z, 1e-9);
	if (lane == 0) out.write(float4(c, 1.0 / S), gid);
}

// ---------------------------------------------------------------------------
// Exposure table T: per chromaticity texel, relative layer exposure of the
// fitted reflectance (rgb sum 1) under the scene light, times the gray-card scale k.

kernel void exposure_table(constant Spectra& s [[buffer(0)]],
                           constant Build_Uniforms& u [[buffer(1)]],
                           device const half* z0 [[buffer(2)]],
                           texture2d<float, access::read> coef [[texture(0)]],
                           texture2d<float, access::write> out [[texture(1)]],
                           uint2 gid [[thread_position_in_grid]]) {
	if (any(gid >= uint2(COEF_N))) return;
	float4 c = coef.read(gid);
	device const half* zt = z0 + (gid.y * COEF_N + gid.x) * NL;
	float3 h = 0.0;
	for (int i = 0; i < NL; i++) {
		float x = float(i) / float(NL - 1);
		float S = sigmoid(float(zt[i]) + (c.x * x + c.y) * x + c.z) * s.scene[i];
		h += S * float3(s.neg.sens[0][i], s.neg.sens[1][i], s.neg.sens[2][i]);
	}
	out.write(float4(h * c.w * u.k.xyz, 1.0), gid);
}

// ---------------------------------------------------------------------------
// Dye curves. The targets are dye amounts already (stock curve samples).

// Negative (which 0): row 0 dye curve C, row 1 C0, rows 2..4 fast, mid, slow
// share per layer. Other tables: the targets row by row.
kernel void build_curves(constant Spectra& s [[buffer(0)]],
                         constant Build_Uniforms& u [[buffer(1)]],
                         device const float4* targets [[buffer(2)]],
                         device const float4* shares [[buffer(3)]],
                         texture2d<float, access::write> out [[texture(0)]],
                         uint2 gid2 [[thread_position_in_grid]]) {
	uint gid = gid2.x;
	if (gid >= CURVE_N || gid2.y >= out.get_height()) return;
	if (u.which != 0) {
		out.write(float4(targets[gid2.y * CURVE_N + gid].xyz, 0.0), gid2);
		return;
	}
	float3 c = targets[gid].xyz;
	out.write(float4(c, 0.0), uint2(gid, 0));
	out.write(float4(c, 0.0), uint2(gid, 1)); // C0 = C until the DIR solve runs
	for (uint k = 0; k < 3; k++) out.write(shares[gid * 3 + k], uint2(gid, 2 + k));
}

// DIR: x_i(L) = L - sum_k M_ki q_k(C(L)); then C0_i(x_i(L)) = C_i(L).
kernel void dir_warp(constant Build_Uniforms& u [[buffer(1)]],
                     texture2d<float, access::read> curves [[texture(0)]],
                     device float4* xs [[buffer(2)]],
                     uint gid [[thread_position_in_grid]]) {
	if (gid >= CURVE_N) return;
	float L = u.curve_dom.x + float(gid) * u.curve_dom.y;
	float3 C = curves.read(uint2(gid, 0)).xyz;
	float3 q = u.reversal ? max(u.qmax.xyz - C, 0.0) : C;
	xs[gid] = float4(L - dot(u.dir_m[0].xyz, q), L - dot(u.dir_m[1].xyz, q), L - dot(u.dir_m[2].xyz, q), 0.0);
}

// Fold safety: a strong DIR can make x(L) fall; keep the running maximum.
kernel void dir_monotone(device float4* xs [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
	if (gid >= 3) return;
	float m = -1e30;
	for (uint n = 0; n < CURVE_N; n++) {
		m = max(m, xs[n][gid]);
		xs[n][gid] = m;
	}
}

kernel void dir_invert(constant Build_Uniforms& u [[buffer(1)]],
                       device const float4* xs [[buffer(2)]],
                       texture2d<float, access::read_write> curves [[texture(0)]],
                       uint gid [[thread_position_in_grid]]) {
	if (gid >= CURVE_N) return;
	float X = u.curve_dom.x + float(gid) * u.curve_dom.y;
	float4 res = 0.0;
	for (uint i = 0; i < 3; i++) {
		float pos;
		if (X <= xs[0][i]) {
			pos = 0.0;
		} else if (X >= xs[CURVE_N - 1][i]) {
			pos = float(CURVE_N - 1);
		} else {
			uint lo = 0, hi = CURVE_N - 1; // xs[lo] < X <= xs[hi]
			while (hi - lo > 1) {
				uint m = (lo + hi) / 2;
				if (xs[m][i] < X) lo = m; else hi = m;
			}
			float a = xs[lo][i], b = xs[hi][i];
			pos = float(lo) + (b > a ? (X - a) / (b - a) : 1.0);
		}
		uint k = min(uint(pos), uint(CURVE_N - 2));
		float f = pos - float(k);
		res[i] = mix(curves.read(uint2(k, 0))[i], curves.read(uint2(k + 1, 0))[i], f);
	}
	curves.write(res, uint2(gid, 1));
}

// ---------------------------------------------------------------------------
// 3D LUTs on dye amounts.

static float3 lut_coord(uint3 gid, constant Build_Uniforms& u) {
	return u.lo.xyz + float3(gid) / u.scale.xyz;
}

// Printer: log10 relative exposure of each print layer through the negative.
kernel void print_lut(constant Spectra& s [[buffer(0)]],
                      constant Build_Uniforms& u [[buffer(1)]],
                      texture3d<float, access::write> out [[texture(0)]],
                      uint3 gid [[thread_position_in_grid]]) {
	if (any(gid >= uint3(LUT_N))) return;
	float3 c = lut_coord(gid, u);
	float3 num = 0.0, den = 0.0;
	for (int k = 0; k < NL; k++) {
		float t = exp10(-(c.x * s.neg.dye[0][k] + c.y * s.neg.dye[1][k] + c.z * s.neg.dye[2][k] + s.neg.dmin[k]));
		float3 w = s.lamp[k] * float3(s.prt.sens[0][k], s.prt.sens[1][k], s.prt.sens[2][k]);
		num += t * w;
		den += w;
	}
	out.write(float4(log10(max(num / den, float3(1e-30))), 0.0), gid);
}

// View: -log10 XYZ (viewing light Y = 1) of a viewed stock (which = 1 print, 0 slide).
kernel void view_lut(constant Spectra& s [[buffer(0)]],
                     constant Build_Uniforms& u [[buffer(1)]],
                     texture3d<float, access::write> out [[texture(0)]],
                     uint3 gid [[thread_position_in_grid]]) {
	if (any(gid >= uint3(LUT_N))) return;
	float3 c = lut_coord(gid, u);
	constant Stock_Spectra& st = stock_of(s, u.which);
	float3 xyz = 0.0;
	for (int k = 0; k < NL; k++) {
		float t = s.view[k] * exp10(-(c.x * st.dye[0][k] + c.y * st.dye[1][k] + c.z * st.dye[2][k] + st.dmin[k]));
		xyz += t * float3(s.cmf[0][k], s.cmf[1][k], s.cmf[2][k]);
	}
	out.write(float4(-log10(max(xyz, float3(1e-12))), 0.0), gid);
}

// Scanner: channel densities of the negative above its base (Dmin pick).
kernel void scan_lut(constant Spectra& s [[buffer(0)]],
                     constant Build_Uniforms& u [[buffer(1)]],
                     texture3d<float, access::write> out [[texture(0)]],
                     uint3 gid [[thread_position_in_grid]]) {
	if (any(gid >= uint3(LUT_N))) return;
	float3 c = lut_coord(gid, u);
	float3 num = 0.0, den = 0.0;
	for (int k = 0; k < NL; k++) {
		float3 base = exp10(-s.neg.dmin[k]) * float3(s.scanner[0][k], s.scanner[1][k], s.scanner[2][k]);
		num += base * exp10(-(c.x * s.neg.dye[0][k] + c.y * s.neg.dye[1][k] + c.z * s.neg.dye[2][k]));
		den += base;
	}
	out.write(float4(-log10(max(num / den, float3(1e-30))), 0.0), gid);
}

// ---------------------------------------------------------------------------
// Per pixel stages.

enum : uint {
	PATH_PRINT = 0,
	PATH_SLIDE = 1,
	PATH_SCAN  = 2,
};

enum : uint {
	FF_REVERSAL = 1u << 0,
	FF_SUB      = 1u << 1, // write sublayer shares
	FF_TAIL     = 1u << 2, // coarse DIR tail present
	FF_BORDER   = 1u << 3,
	FF_PREFLASH = 1u << 4,
	FF_DEBUG    = 1u << 5, // write print dye amounts (tests)
	FF_HW       = 1u << 6, // hardware linear filtering of the curve and 3D LUTs (proxy)
	FF_MG       = 1u << 7, // multigrade paper: print curve x is the grade curve (x + z)
	FF_GBIAS    = 1u << 8, // subtract the grain mean shift (film_grain_bias)
	FF_BW_SCAN  = 1u << 12, // B&W negative on the scan path: white point from the frame
	FF_TONE     = 1u << 13, // toned B&W print: print dye slots silver, silver, toned silver
	FF_ANCHORED = 1u << 14, // zoomed view region: c2p[i].w = anchor, canvas-sized textures read in texel units
};

constexpr sampler lin_smp(filter::linear, address::clamp_to_edge, coord::normalized);
#define ANCHORED ((u.flags & FF_ANCHORED) != 0)

// Bilinear read at q in texel units (texel k covers [k, k + 1)), clamped to
// the edge. Exact float weights: unlike the sampler, the result does not
// depend on the texture size, so regions of any size agree (FF_ANCHORED).
static float4 bilinear_px(texture2d<float, access::sample> t, float2 q) {
	float2 p = q - 0.5;
	float2 i = floor(p);
	float2 f = p - i;
	int2 m = int2(t.get_width() - 1, t.get_height() - 1);
	int2 a = clamp(int2(i), int2(0), m), b = clamp(int2(i) + 1, int2(0), m);
	float4 v00 = t.read(uint2(a.x, a.y)), v10 = t.read(uint2(b.x, a.y));
	float4 v01 = t.read(uint2(a.x, b.y)), v11 = t.read(uint2(b.x, b.y));
	return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}
#define HW ((u.flags & FF_HW) != 0)

struct Film_Uniforms {
	float4 recip;        // xyz: reciprocity logH offset per layer, w: logH of the gray card
	float4 dir_m[3];
	float4 qmax;
	float4 curve_dom;    // x: lo, y: 1 / step of the negative curves; z, w: same for print curves
	float4 neg_lo;
	float4 neg_scale;    // print / scan LUT index = (c - lo) * scale
	float4 prt_lo;
	float4 prt_scale;    // view LUT
	float4 print_off;    // print logH offset per print layer (neutral calibration, lights, EV)
	float4 preflash;     // linear exposure added per print layer
	float4 white_m[3];   // XYZ -> output Rec.2020, white normalized
	float4 lift;         // x: black lift, y: 1 - x, z: silver per dye on the negative, w: on the print
	float4 c2p[2];       // canvas px -> coarse uv
	float4 scan_dom;     // x: density lo, y: 1 / step of the scan inversion table
	float4 scan_auto;    // xy: illuminant axis in (R - G, B - G) log exposure; z: max cast along it; w: axis weight sigma (0 = none)
	float4 scan_off;     // xyz: preset colour offsets (density), w: preset shadow tint (log exposure)
	float4 scan_tone;    // x: exponent p, y: k, z: black, w: 1 / white
	float4 scan_m[3];    // layer log exposures (rgb) -> scene log Rec.2020 (gray card 0)
	float4 scan_u[3];    // scanner densities -> dye estimates
	float4 view;         // display adaptation: x surround exponent, y knee, z log2 expansion at white, w gain (0 = off)
	float4 print_auto;   // xyz print path: printing gamma of the negative per layer (auto timing); w green-magenta cast limit
	float4 gbias;        // grain mean correction: xy region origin mod block, z block (px)
	float4 tone;         // B&W print toning: x amount, y toner (1 selenium, 2 sepia, 3 gold), w 1 / paper Dmax
	float4 scan_fix;     // scan path, colour negative: xyz 1 / scanner gamma per layer, w 1 = shared lab profile
	float4 scan_gd;      // scanner densities of the gray card per layer (gray point), w: per-channel share of the tone
	float4 scan_rel;     // shared profile: stock scanner gamma / profile gamma per layer (frame analysis -> profile units)
	float4 meter;        // median target: x display Y (0 = off), y print: camera log H of a gray at that Y, z film exposure (log); w rating of the negative (log, engine.blood neg_rating)
	float4 meter_key;    // x: share of the highlight point in the metered point (low-key frame: the lit subject)
	float  gain;         // relative exposure scale (2^EV)
	float  sigma_px;     // DIR fine blur
	int    radius;
	float  tail_w;
	float  auto_balance;
	float  scan_sat;
	uint   path;
	uint   flags;
	// Pipeline v2 stages (docs/film/engine.md); all zero = identity.
	float4 lab[4];       // lab.h
	float4 style[6];     // style.h
	float4 style_curve[4]; // style.h: print exposure remap, 16 knots
	float4 wb[6];        // wb.h
	float4 mode;         // mode.h
	float4 look[4];      // look.h
};

static inline float2 affine(constant float4* a, float2 p) {
	return float2(dot(a[0].xy, p) + a[0].z, dot(a[1].xy, p) + a[1].z);
}

// Coarse uv of canvas pixel g: c2p rows carry the region anchor in w.
static inline float2 canvas_to_coarse(constant float4* a, uint2 g) {
	// Integer sum first: the float math then sees the frame pixel only.
	return affine(a, float2(int2(g) + int2(a[0].w, a[1].w)) + 0.5);
}

static float3 table_lookup(texture2d<float, access::read> t, float3 b) {
	float s = b.r + b.g;
	float tg = s > 1e-6 ? b.g / s : 0.5;
	float2 p = clamp(float2(s, tg), 0.0, 1.0) * float(COEF_N - 1);
	uint2 i = min(uint2(p), uint2(COEF_N - 2));
	float2 f = p - float2(i);
	float3 a = mix(t.read(i).xyz, t.read(i + uint2(1, 0)).xyz, f.x);
	float3 c = mix(t.read(i + uint2(0, 1)).xyz, t.read(i + uint2(1, 1)).xyz, f.x);
	return mix(a, c, f.y);
}

static float4 coef_lookup(texture2d<float, access::read> t, float3 b) {
	float s = b.r + b.g;
	float tg = s > 1e-6 ? b.g / s : 0.5;
	float2 p = clamp(float2(s, tg), 0.0, 1.0) * float(COEF_N - 1);
	uint2 i = min(uint2(p), uint2(COEF_N - 2));
	float2 f = p - float2(i);
	return mix(mix(t.read(i), t.read(i + uint2(1, 0)), f.x), mix(t.read(i + uint2(0, 1)), t.read(i + uint2(1, 1)), f.x), f.y);
}

// Scene rgb -> barycentric chromaticity inside the Rec.2020 triangle (soft knee
// near the edges) and the rgb sum. Returns false for black or negative light.
static bool chromaticity(float3 rgb, thread float3& b, thread float& sum) {
	sum = rgb.r + rgb.g + rgb.b;
	if (!(sum > 1e-12)) return false;
	b = rgb / sum;
	float m = min(b.r, min(b.g, b.b));
	float e = (1.0 / 3.0 - m) * 3.0; // 0 at white, 1 on the edge
	const float knee = 0.85;
	if (e > knee) {
		float en = knee + (1.0 - knee) * tanh((e - knee) / (1.0 - knee));
		b = 1.0 / 3.0 + (b - 1.0 / 3.0) * (en / e);
	}
	return true;
}

// Border mask (spatial.metal sp_border): x film present, y exposed image area,
// z edge print, w opaque carrier. Only the gate opening is exposed; the edge
// print is a pre-exposure of the rebate (B, G, R; orange on the positive).
constant float3 EDGE_PRINT_H = float3(0.7, 2.0, 4.5);

static inline float3 border_exposure(float3 h, float4 m) {
	return h * m.y + m.z * EDGE_PRINT_H;
}

// Perforations and air (x = 0) pass clear light: the thinnest density the
// tables hold (the base stays, so holes are only a little clearer than the
// rebate). The carrier (w) blocks all light: the densest one.
static inline float3 border_density(float3 c, float4 m, constant Film_Uniforms& u) {
	float3 hi = u.neg_lo.xyz + float(LUT_N - 1) / max(u.neg_scale.xyz, 1e-6);
	return mix(mix(u.neg_lo.xyz, c, m.x), hi, m.w);
}

// Stage 3: scene-linear Rec.2020 -> relative layer exposure (1 = gray card).
kernel void film_expose(texture2d<float, access::read> scene [[texture(0)]],
                        texture2d<float, access::read> table [[texture(1)]],
                        texture2d<float, access::read> mask [[texture(2)]],
                        texture2d<float, access::write> H [[texture(3)]],
                        constant Film_Uniforms& u [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= H.get_width() || gid.y >= H.get_height()) return;
	float4 s = scene.read(gid);
	float3 b;
	float sum;
	float3 h = 0.0;
	if (chromaticity(s.rgb, b, sum)) h = sum * u.gain * table_lookup(table, b);
	if (u.flags & FF_BORDER) h = border_exposure(h, mask.read(gid));
	H.write(float4(h, s.a), gid);
}

// Reference kernels: per band weights prepared on the CPU (engine.blood
// ref_tables), dye densities scaled for exp2.
struct Ref_Band {
	float4 e; // dye density x log2(10) per dye
	float4 w; // per channel weight, Dmin and normalization folded in
};

struct Ref_Tables {
	uint4    range[4]; // first, end band: print, view, scan, expose
	Ref_Band print[NL];
	Ref_Band view[NL];
	Ref_Band scan[NL];
	float4   expo[NL];
};

static inline float3 ref_sum(constant Ref_Band* t, uint4 r, float3 c) {
	float3 acc = 0.0;
	for (uint k = r.x; k < r.y; k++) acc += exp2(-dot(c, t[k].e.xyz)) * t[k].w.xyz;
	return acc;
}

// Same, per pixel spectral (reference mode).
kernel void film_expose_ref(texture2d<float, access::read> scene [[texture(0)]],
                            texture2d<float, access::read> coef [[texture(1)]],
                            texture2d<float, access::read> mask [[texture(2)]],
                            texture2d<float, access::write> H [[texture(3)]],
                            constant Film_Uniforms& u [[buffer(0)]],
                            constant Ref_Tables& rt [[buffer(1)]],
                            device const half* z0 [[buffer(2)]],
                            uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= H.get_width() || gid.y >= H.get_height()) return;
	float4 s = scene.read(gid);
	float3 b;
	float sum;
	float3 h = 0.0;
	if (chromaticity(s.rgb, b, sum)) {
		float4 c = coef_lookup(coef, b);
		// The prior, bilinear between the four texels as the coefficients.
		float s2 = b.r + b.g;
		float tg = s2 > 1e-6 ? b.g / s2 : 0.5;
		float2 p = clamp(float2(s2, tg), 0.0, 1.0) * float(COEF_N - 1);
		uint2 ti = min(uint2(p), uint2(COEF_N - 2));
		float2 f = p - float2(ti);
		device const half* z00 = z0 + (ti.y * COEF_N + ti.x) * NL;
		device const half* z10 = z00 + NL;
		device const half* z01 = z00 + COEF_N * NL;
		device const half* z11 = z01 + NL;
		for (uint i = rt.range[3].x; i < rt.range[3].y; i++) {
			float x = float(i) / float(NL - 1);
			float zp = mix(mix(float(z00[i]), float(z10[i]), f.x), mix(float(z01[i]), float(z11[i]), f.x), f.y);
			h += sigmoid(zp + (c.x * x + c.y) * x + c.z) * rt.expo[i].xyz;
		}
		h *= sum * c.w * u.gain;
	}
	if (u.flags & FF_BORDER) h = border_exposure(h, mask.read(gid));
	H.write(float4(h, s.a), gid);
}

static inline float curve1(texture2d<float, access::sample> t, uint row, float x, uint ch, bool hw) {
	x = clamp(x, 0.0, float(CURVE_N - 1));
	if (hw) return t.sample(lin_smp, float2((x + 0.5) / float(CURVE_N), (float(row) + 0.5) / float(t.get_height())), level(0))[ch];
	uint i = min(uint(x), uint(CURVE_N - 2));
	float f = x - float(i);
	return mix(t.read(uint2(i, row))[ch], t.read(uint2(i + 1, row))[ch], f);
}

static inline float4 curve_row(texture2d<float, access::sample> t, uint row, float x, bool hw) {
	x = clamp(x, 0.0, float(CURVE_N - 1));
	if (hw) return t.sample(lin_smp, float2((x + 0.5) / float(CURVE_N), (float(row) + 0.5) / float(t.get_height())), level(0));
	uint i = min(uint(x), uint(CURVE_N - 2));
	return mix(t.read(uint2(i, row)), t.read(uint2(i + 1, row)), x - float(i));
}

static inline float3 curve3(texture2d<float, access::sample> t, uint row, float3 L, float lo, float inv_step, bool hw) {
	float3 x = (L - lo) * inv_step;
	return float3(curve1(t, row, x.x, 0, hw), curve1(t, row, x.y, 1, hw), curve1(t, row, x.z, 2, hw));
}

static inline float3 log_exposure(float3 h, constant Film_Uniforms& u) {
	return log10(max(h, float3(1e-10))) + u.recip.w + u.recip.xyz;
}

static inline float3 inhibitor(float3 C, constant Film_Uniforms& u) {
	return (u.flags & FF_REVERSAL) ? max(u.qmax.xyz - C, 0.0) : C;
}

// Curve rows 2..4 hold per layer (B, G, R) the fast, mid, slow shares; the
// grain pass reads the fast share of each layer (xyz).
static void write_shares(texture2d<half, access::write> sub, texture2d<float, access::sample> curves, float3 L, uint2 gid, constant Film_Uniforms& u) {
	float3 x = (L - u.curve_dom.x) * u.curve_dom.y;
	sub.write(half4(half(curve_row(curves, 2, x.x, HW).x), half(curve_row(curves, 3, x.y, HW).x), half(curve_row(curves, 4, x.z, HW).x), 1.0h), gid);
}

static float3 develop_pixel(float3 L, float3 Qb, texture2d<float, access::sample> curves, constant Film_Uniforms& u) {
	float3 corr = float3(dot(u.dir_m[0].xyz, Qb), dot(u.dir_m[1].xyz, Qb), dot(u.dir_m[2].xyz, Qb));
	return curve3(curves, 1, L - corr, u.curve_dom.x, u.curve_dom.y, HW);
}

// Stages 5-6 without a fine DIR blur: the inhibitor acts at the pixel itself.
kernel void film_develop(texture2d<float, access::read> H [[texture(0)]],
                         texture2d<float, access::sample> curves [[texture(1)]],
                         texture2d<float, access::sample> tail [[texture(2)]],
                         texture2d<float, access::write> D [[texture(3)]],
                         texture2d<half, access::write> sub [[texture(4)]],
                         sampler smp [[sampler(0)]],
                         constant Film_Uniforms& u [[buffer(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= D.get_width() || gid.y >= D.get_height()) return;
	float4 h = H.read(gid);
	float3 L = log_exposure(h.xyz, u);
	float3 Q = inhibitor(curve3(curves, 0, L, u.curve_dom.x, u.curve_dom.y, HW), u);
	if (u.flags & FF_TAIL) Q = mix(Q, tail.sample(smp, canvas_to_coarse(u.c2p, gid), level(0)).xyz, u.tail_w);
	D.write(float4(develop_pixel(L, Q, curves, u), h.w), gid);
	if (u.flags & FF_SUB) write_shares(sub, curves, L, gid, u);
}

// Stages 5-6 with the fine DIR blur in threadgroup memory (radius <= TILE_R).
// wts: normalized Gaussian taps.
#define TG 16
#define TG_M 1
#define OUT_T (TG * TG_M)
#define TILE_R 8
#define SPAN_MAX (OUT_T + 2 * TILE_R)

// RT > 0: the radius at compile time (unrolled taps); 0: u.radius.
template <int RT>
static void develop_tiled(texture2d<float, access::read> H, texture2d<float, access::sample> curves,
                          texture2d<float, access::sample> tail, texture2d<float, access::write> D,
                          texture2d<half, access::write> sub, sampler smp, constant Film_Uniforms& u,
                          constant float* wts, threadgroup half4* q, threadgroup half4* hb, uint2 tid, uint2 tg) {
	int2 size = int2(H.get_width(), H.get_height());
	int r = RT > 0 ? RT : u.radius;
	int span = OUT_T + 2 * r;
	int2 base = int2(tg) * OUT_T - r;
	int lid = int(tid.y * TG + tid.x);
	for (int i = lid; i < span * span; i += TG * TG) {
		int2 p = clamp(base + int2(i % span, i / span), int2(0), size - 1);
		float3 L = log_exposure(H.read(uint2(p)).xyz, u);
		q[i] = half4(half3(inhibitor(curve3(curves, 0, L, u.curve_dom.x, u.curve_dom.y, HW), u)), 0.0h);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (int i = lid; i < span * OUT_T; i += TG * TG) {
		int row = i / OUT_T, col = i % OUT_T;
		float3 acc = 0.0;
		#pragma unroll
		for (int k = 0; k <= 2 * r; k++) acc += float3(q[row * span + col + k].xyz) * wts[k];
		hb[i] = half4(half3(acc), 0.0h);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (int j = 0; j < TG_M * TG_M; j++) {
		int2 o = int2(tid) + int2(j % TG_M, j / TG_M) * TG;
		int2 gp = int2(tg) * OUT_T + o;
		if (any(gp >= size)) continue;
		float3 Q = 0.0;
		#pragma unroll
		for (int k = 0; k <= 2 * r; k++) Q += float3(hb[(o.y + k) * OUT_T + o.x].xyz) * wts[k];
		uint2 g = uint2(gp);
		if (u.flags & FF_TAIL) Q = mix(Q, tail.sample(smp, canvas_to_coarse(u.c2p, g), level(0)).xyz, u.tail_w);
		float4 h = H.read(g);
		float3 L = log_exposure(h.xyz, u);
		D.write(float4(develop_pixel(L, Q, curves, u), h.w), g);
		if (u.flags & FF_SUB) write_shares(sub, curves, L, g, u);
	}
}

kernel void film_develop_tiled(texture2d<float, access::read> H [[texture(0)]],
                               texture2d<float, access::sample> curves [[texture(1)]],
                               texture2d<float, access::sample> tail [[texture(2)]],
                               texture2d<float, access::write> D [[texture(3)]],
                               texture2d<half, access::write> sub [[texture(4)]],
                               sampler smp [[sampler(0)]],
                               constant Film_Uniforms& u [[buffer(0)]],
                               constant float* wts [[buffer(1)]],
                               uint2 tid [[thread_position_in_threadgroup]],
                               uint2 tg [[threadgroup_position_in_grid]]) {
	threadgroup half4 q[SPAN_MAX * SPAN_MAX];
	threadgroup half4 hb[SPAN_MAX * OUT_T];
	// The fit view has radii 2-4 (sigma 0.7-1.6 px).
	switch (u.radius) {
	case 2:  develop_tiled<2>(H, curves, tail, D, sub, smp, u, wts, q, hb, tid, tg); break;
	case 3:  develop_tiled<3>(H, curves, tail, D, sub, smp, u, wts, q, hb, tid, tg); break;
	case 4:  develop_tiled<4>(H, curves, tail, D, sub, smp, u, wts, q, hb, tid, tg); break;
	case 5:  develop_tiled<5>(H, curves, tail, D, sub, smp, u, wts, q, hb, tid, tg); break;
	default: develop_tiled<0>(H, curves, tail, D, sub, smp, u, wts, q, hb, tid, tg); break;
	}
}

// Large radii: inhibitor field (at half resolution when the blur is at least
// 2 px: the field is smooth at that scale), blur, then develop.
static float3 inhibitor_at(texture2d<float, access::sample> H, texture2d<float, access::sample> curves, uint2 p, uint f, constant Film_Uniforms& u) {
	uint2 size = uint2(H.get_width(), H.get_height());
	if (f == 2 && HW) {
		// Proxy: one filtered read of the 2 x 2 block.
		float4 hs = ANCHORED ? bilinear_px(H, float2(p * 2 + 1)) : H.sample(lin_smp, float2(p * 2 + 1) / float2(size), level(0));
		float3 L = log_exposure(hs.xyz, u);
		return inhibitor(curve3(curves, 0, L, u.curve_dom.x, u.curve_dom.y, HW), u);
	}
	float3 acc = 0.0;
	for (uint j = 0; j < f; j++) for (uint i = 0; i < f; i++) {
		float3 L = log_exposure(H.read(min(p * f + uint2(i, j), size - 1)).xyz, u);
		acc += inhibitor(curve3(curves, 0, L, u.curve_dom.x, u.curve_dom.y, HW), u);
	}
	return acc / float(f * f);
}

kernel void film_inhibitor(texture2d<float, access::sample> H [[texture(0)]],
                           texture2d<float, access::sample> curves [[texture(1)]],
                           texture2d<float, access::write> Q [[texture(2)]],
                           constant Film_Uniforms& u [[buffer(0)]],
                           uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= Q.get_width() || gid.y >= Q.get_height()) return;
	uint f = H.get_width() > Q.get_width() ? 2 : 1;
	Q.write(float4(inhibitor_at(H, curves, gid, f, u), 1.0), gid);
}

// Inhibitor field and its Gaussian blur in one pass on the Q grid (radius <=
// TILE_R in Q pixels). taps: radius, then the normalized weights.
struct Inhibitor_Taps {
	int   radius;
	float w[2 * TILE_R + 1];
};

template <int RT>
static void inhibitor_tiled(texture2d<float, access::sample> H, texture2d<float, access::sample> curves,
                            texture2d<float, access::write> Q, constant Film_Uniforms& u, constant Inhibitor_Taps& t,
                            threadgroup half4* q, threadgroup half4* hb, uint2 tid, uint2 tg) {
	int2 size = int2(Q.get_width(), Q.get_height());
	uint f = H.get_width() > Q.get_width() ? 2 : 1;
	int r = RT > 0 ? RT : t.radius;
	int span = OUT_T + 2 * r;
	int2 base = int2(tg) * OUT_T - r;
	int lid = int(tid.y * TG + tid.x);
	for (int i = lid; i < span * span; i += TG * TG) {
		int2 p = clamp(base + int2(i % span, i / span), int2(0), size - 1);
		q[i] = half4(half3(inhibitor_at(H, curves, uint2(p), f, u)), 0.0h);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (int i = lid; i < span * OUT_T; i += TG * TG) {
		int row = i / OUT_T, col = i % OUT_T;
		float3 acc = 0.0;
		#pragma unroll
		for (int k = 0; k <= 2 * r; k++) acc += float3(q[row * span + col + k].xyz) * t.w[k];
		hb[i] = half4(half3(acc), 0.0h);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	int2 gp = int2(tg) * OUT_T + int2(tid);
	if (any(gp >= size)) return;
	float3 acc = 0.0;
	#pragma unroll
	for (int k = 0; k <= 2 * r; k++) acc += float3(hb[(int(tid.y) + k) * OUT_T + int(tid.x)].xyz) * t.w[k];
	Q.write(float4(acc, 1.0), uint2(gp));
}

kernel void film_inhibitor_tiled(texture2d<float, access::sample> H [[texture(0)]],
                                 texture2d<float, access::sample> curves [[texture(1)]],
                                 texture2d<float, access::write> Q [[texture(2)]],
                                 constant Film_Uniforms& u [[buffer(0)]],
                                 constant Inhibitor_Taps& t [[buffer(1)]],
                                 uint2 tid [[thread_position_in_threadgroup]],
                                 uint2 tg [[threadgroup_position_in_grid]]) {
	threadgroup half4 q[SPAN_MAX * SPAN_MAX];
	threadgroup half4 hb[SPAN_MAX * OUT_T];
	switch (t.radius) {
	case 2:  inhibitor_tiled<2>(H, curves, Q, u, t, q, hb, tid, tg); break;
	case 3:  inhibitor_tiled<3>(H, curves, Q, u, t, q, hb, tid, tg); break;
	case 4:  inhibitor_tiled<4>(H, curves, Q, u, t, q, hb, tid, tg); break;
	case 5:  inhibitor_tiled<5>(H, curves, Q, u, t, q, hb, tid, tg); break;
	case 6:  inhibitor_tiled<6>(H, curves, Q, u, t, q, hb, tid, tg); break;
	default: inhibitor_tiled<0>(H, curves, Q, u, t, q, hb, tid, tg); break;
	}
}

struct Blur_Uniforms {
	int2  dir;
	int   radius;
	float inv_two_sigma2;
};

kernel void film_blur(texture2d<float, access::read> src [[texture(0)]],
                      texture2d<float, access::write> dst [[texture(1)]],
                      constant Blur_Uniforms& b [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
	int2 size = int2(src.get_width(), src.get_height());
	if (any(int2(gid) >= size)) return;
	float4 acc = 0.0;
	float ws = 0.0;
	for (int i = -b.radius; i <= b.radius; i++) {
		int2 p = clamp(int2(gid) + b.dir * i, int2(0), size - 1);
		float w = exp(-float(i * i) * b.inv_two_sigma2);
		acc += src.read(uint2(p)) * w;
		ws += w;
	}
	dst.write(acc / ws, gid);
}

kernel void film_develop_q(texture2d<float, access::read> H [[texture(0)]],
                           texture2d<float, access::sample> curves [[texture(1)]],
                           texture2d<float, access::sample> tail [[texture(2)]],
                           texture2d<float, access::write> D [[texture(3)]],
                           texture2d<half, access::write> sub [[texture(4)]],
                           texture2d<float, access::sample> Qb [[texture(5)]],
                           sampler smp [[sampler(0)]],
                           constant Film_Uniforms& u [[buffer(0)]],
                           uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= D.get_width() || gid.y >= D.get_height()) return;
	float4 h = H.read(gid);
	float3 L = log_exposure(h.xyz, u);
	float2 dsz = float2(D.get_width(), D.get_height());
	// Qb is full or half size; a division here would round differently per region size.
	float3 Q = ANCHORED ? bilinear_px(Qb, (float2(gid) + 0.5) * (Qb.get_width() < D.get_width() ? 0.5 : 1.0)).xyz
	                    : Qb.sample(smp, (float2(gid) + 0.5) / dsz, level(0)).xyz;
	if (u.flags & FF_TAIL) Q = mix(Q, tail.sample(smp, canvas_to_coarse(u.c2p, gid), level(0)).xyz, u.tail_w);
	D.write(float4(develop_pixel(L, Q, curves, u), h.w), gid);
	if (u.flags & FF_SUB) write_shares(sub, curves, L, gid, u);
}

// Coarse inhibitor source (no DIR) for the 200 um tail.
kernel void film_coarse_q(texture2d<float, access::read> H [[texture(0)]],
                          texture2d<float, access::sample> curves [[texture(1)]],
                          texture2d<float, access::write> Q [[texture(2)]],
                          constant Film_Uniforms& u [[buffer(0)]],
                          uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= Q.get_width() || gid.y >= Q.get_height()) return;
	float3 L = log_exposure(H.read(gid).xyz, u);
	Q.write(float4(inhibitor(curve3(curves, 0, L, u.curve_dom.x, u.curve_dom.y, HW), u), 1.0), gid);
}

// ---------------------------------------------------------------------------
// Stages 9-11.

// Tetrahedral interpolation; p in LUT index units.
static float3 lut3(texture3d<float, access::sample> t, float3 p, bool hw) {
	p = clamp(p, 0.0, float(LUT_N - 1));
	if (hw) return t.sample(lin_smp, (p + 0.5) / float(LUT_N), level(0)).xyz;
	uint3 i = min(uint3(p), uint3(LUT_N - 2));
	float3 f = p - float3(i);
	float3 c000 = t.read(i).xyz;
	float3 c111 = t.read(i + 1).xyz;
	float3 r;
	if (f.x >= f.y) {
		if (f.y >= f.z) {
			r = (1.0 - f.x) * c000 + (f.x - f.y) * t.read(i + uint3(1, 0, 0)).xyz + (f.y - f.z) * t.read(i + uint3(1, 1, 0)).xyz + f.z * c111;
		} else if (f.x >= f.z) {
			r = (1.0 - f.x) * c000 + (f.x - f.z) * t.read(i + uint3(1, 0, 0)).xyz + (f.z - f.y) * t.read(i + uint3(1, 0, 1)).xyz + f.y * c111;
		} else {
			r = (1.0 - f.z) * c000 + (f.z - f.x) * t.read(i + uint3(0, 0, 1)).xyz + (f.x - f.y) * t.read(i + uint3(1, 0, 1)).xyz + f.y * c111;
		}
	} else {
		if (f.x >= f.z) {
			r = (1.0 - f.y) * c000 + (f.y - f.x) * t.read(i + uint3(0, 1, 0)).xyz + (f.x - f.z) * t.read(i + uint3(1, 1, 0)).xyz + f.z * c111;
		} else if (f.y >= f.z) {
			r = (1.0 - f.y) * c000 + (f.y - f.z) * t.read(i + uint3(0, 1, 0)).xyz + (f.z - f.x) * t.read(i + uint3(0, 1, 1)).xyz + f.x * c111;
		} else {
			r = (1.0 - f.z) * c000 + (f.z - f.y) * t.read(i + uint3(0, 0, 1)).xyz + (f.y - f.x) * t.read(i + uint3(0, 1, 1)).xyz + f.x * c111;
		}
	}
	return r;
}

// Viewing mode (engine.blood display_adaptation): exposure gain and surround
// power on luminance; above the knee (one stop over the gray card) the
// highlights expand smoothly so the medium's white lands at the display white
// or the EDR peak. Chromaticity is kept.
static float3 view_adapt(float3 rgb, constant Film_Uniforms& u) {
	const float3 luma = float3(0.2627, 0.6780, 0.0593);
	float y = dot(rgb, luma);
	if (!(y > 1e-9)) return rgb;
	float t = saturate((y - u.view.y) / (1.0 - u.view.y));
	float y2 = u.view.w * pow(y, u.view.x) * exp2(u.view.z * t * t);
	return rgb * (y2 / y);
}

static float3 to_output(float3 xyz, constant Film_Uniforms& u) {
	float3 rgb = float3(dot(u.white_m[0].xyz, xyz), dot(u.white_m[1].xyz, xyz), dot(u.white_m[2].xyz, xyz));
	rgb = rgb * u.lift.y + u.lift.x;
	return u.view.w > 0.0 ? view_adapt(rgb, u) : rgb;
}

// First-pick meter (film_scan_stats): camera log H offset that puts the
// median gray on the film-off render's median luminance.
static inline float meter_offset(device const float4* stats, constant Film_Uniforms& u) {
	if (u.meter.x <= 0.0) return 0.0;
	if (u.path == PATH_SCAN) return mix(stats[3].w, stats[5].z, u.auto_balance);
	return clamp(u.meter.y - (mix(stats[1].y, stats[1].z, u.meter_key.x) - u.meter.z + u.auto_balance * stats[3].w), -1.0, 1.0);
}

static float3 print_exposure(float3 c, float3 L, device const float4* stats, constant Film_Uniforms& u) {
	L -= u.lift.z * (c.x + c.y + c.z) * (1.0 / 3.0); // retained silver, neutral
	L += u.print_off.xyz;
	// Auto timing: the colour correction of the frame analysis and the density
	// of the optical printer (print_timing), as printer lights.
	L -= u.auto_balance * u.print_auto.xyz * (stats[0].xyz - stats[1].w + stats[5].x);
	L -= u.print_auto.xyz * meter_offset(stats, u);
	if (u.flags & FF_PREFLASH) L = log10(exp10(L) + u.preflash.xyz);
	return L;
}

static float3 view_print(float3 cp, float3 xyzd, constant Film_Uniforms& u) {
	xyzd += u.lift.w * (cp.x + cp.y + cp.z) * (1.0 / 3.0);
	return to_output(exp10(-xyzd), u);
}

// Lab scanner: inversion (density above base -> log exposure per channel),
// frame balance from the scene analysis, print-like tone.
// Scanner densities -> layer log exposure (0 = gray card), layer order B, G, R.
// Colour negatives on the scan path: the scanner's own profile, one gamma per
// channel for every film of the process from the gray point (prepare.blood
// SCAN_PROFILES), so
// the stock's contrast, toe and crossover stay. Else (frame analysis of the
// print path, B&W) the gray-balanced inversion through the stock's own curves.
// Both read the exposure relative to the gray card exposed at the rating
// (meter.w; the shared profile's gray point is calibrated on that card).
static inline float3 scan_logh_own(float3 d, texture2d<float, access::sample> st, constant Film_Uniforms& u) {
	float3 c = float3(dot(u.scan_u[0].xyz, d), dot(u.scan_u[1].xyz, d), dot(u.scan_u[2].xyz, d));
	return curve3(st, 0, c, u.scan_dom.x, u.scan_dom.y, HW) - u.meter.w;
}
static inline float3 scan_logh(float3 d, texture2d<float, access::sample> st, constant Film_Uniforms& u) {
	if (u.scan_fix.w > 0.0) return (d - u.scan_gd.xyz) * u.scan_fix.xyz;
	return scan_logh_own(d, st, u);
}

// Tone of the lab scan for one value: the negative's average toe and shoulder
// (row 1; with the shared profile they are in the densities already), then the
// print-like curve of the scanner preset.
// The preset contrast p is the log slope of the curve's input; it fades to 1
// (linear light, as the film-off tone) from 1 to 4 stops under the gray card,
// so the deep shadows of a lab scan stay open (-5 EV: Neutral L* 2.9 -> 4.3,
// film off 4.1) and the mid tones keep the preset's contrast.
#define SCAN_TOE_HI -0.3
#define SCAN_TOE_W 0.9
static inline float scan_toe_log(float x, float p) {
	if (x >= SCAN_TOE_HI) return p * x;
	float t = min(SCAN_TOE_HI - x, SCAN_TOE_W);
	float l = p * SCAN_TOE_HI - (p * t - (p - 1.0) * t * t / (2.0 * SCAN_TOE_W));
	return l - max(SCAN_TOE_HI - SCAN_TOE_W - x, 0.0);
}
static inline float scan_curve(float v, texture2d<float, access::sample> st, constant Film_Uniforms& u) {
	float x = log10(max(v, 1e-7) * (1.0 / 0.18));
	if (u.scan_fix.w == 0.0) x = curve1(st, 1, (x - u.scan_dom.z) * u.scan_dom.w, 0, HW);
	float e = pow(0.18, u.scan_tone.x) * exp10(scan_toe_log(x, u.scan_tone.x));
	float y = e / (e + u.scan_tone.y);
	// Black point as a soft toe: y - black above it, quadratic into 0 below
	// (a hard offset clipped more than a stop of shadows to black).
	float b = u.scan_tone.z;
	return y * y * (1.0 + b) / (y + b) * u.scan_tone.w;
}

// Per-frame white and black point of the scanner operator: log exposure
// above the gray card scaled by k.x, below it by k.y (smooth across gray).
static inline float scan_stretch(float v, float2 k) {
	float x = log10(max(v, 1e-7) * (1.0 / 0.18));
	return 0.18 * exp10(x * mix(k.y, k.x, smoothstep(-0.15, 0.15, x)));
}

// Auto render: log H of the frame median (0 = gray card) below which a frame is a thin negative.
#define RENDER_THIN_MEDIAN -0.3

static float3 scan_tone(float3 d, texture2d<float, access::sample> st, device const float4* stats, constant Film_Uniforms& u) {
	float3 m = meter_offset(stats, u) * (u.scan_fix.w > 0.0 ? u.scan_rel.xyz : float3(1.0));
	float3 L = (scan_logh(d + u.scan_off.xyz, st, u) + u.auto_balance * stats[0].xyz + m).zyx; // layer order B, G, R -> rgb
	// Preset shadow tint (Frontier: cyan-blue shadows), fading in below the gray card.
	if (u.scan_off.w != 0.0) {
		float sh = 1.0 - smoothstep(-1.2, 0.0, dot(L, float3(0.3, 0.5, 0.2)));
		L += u.scan_off.w * sh * float3(-1.0, 0.0, 0.5);
	}
	// Colour correction in log exposure (density) space.
	float3 e = exp10(float3(dot(u.scan_m[0].xyz, L), dot(u.scan_m[1].xyz, L), dot(u.scan_m[2].xyz, L))) * 0.18;
	// The tone curve acts on the largest and smallest channel and the middle one
	// keeps its place between them: hues stay put (a per-channel curve turns
	// reds orange and yellows green).
	// Frame white / black point: one gain from the luminance, so the
	// stretch does not raise the chroma.
	float2 k = 1.0 + u.auto_balance * (stats[4].xy - 1.0);
	const float3 luma = float3(0.2627, 0.6780, 0.0593);
	float ye = dot(e, luma);
	if (any(k != 1.0) && ye > 1e-9) e *= scan_stretch(ye, k) / ye;
	float mx = max(e.x, max(e.y, e.z)), mn = min(e.x, min(e.y, e.z));
	float fmx = scan_curve(mx, st, u), fmn = scan_curve(mn, st, u);
	float span = mx - mn;
	float3 y = span > 1e-6 * mx + 1e-9 ? clamp(fmn + (e - mn) * ((fmx - fmn) / span), fmn, fmx) : float3(fmx);
	// Shared profile: part of the curve per channel, as a lab scanner's RGB
	// curves (saturation and hue move a little with density, the film look).
	// Render mode (engine.md): Dramatic is all per-channel, Clean none; Auto
	// is Clean on a thin negative (frame median well under the gray card).
	float share = u.scan_gd.w;
	if (u.wb[4].w == 1.0) share = 1.0;
	else if (u.wb[4].w == 2.0 || (u.wb[4].w == 3.0 && stats[1].y < RENDER_THIN_MEDIAN)) share = 0.0;
	if (share > 0.0) {
		float3 yc = float3(scan_curve(e.x, st, u), scan_curve(e.y, st, u), scan_curve(e.z, st, u));
		y = mix(y, yc, share);
	}
	float l = dot(y, luma);
	return max(l + (y - l) * u.scan_sat, 0.0);
}

// B&W lab scan: like a lab scanner, the frame's highlight point (97 %, frame
// analysis) is set near white, so a negative with a long shoulder (XP2,
// Delta 3200) still reaches white. Gain 1..1.5, scaled by the auto balance;
// a soft shoulder above 0.9 keeps the brightest 3 % from a hard clip.
#define BW_SCAN_WHITE 0.94
static float3 bw_scan_white(float3 rgb, texture2d<float, access::sample> st, device const float4* stats, constant Film_Uniforms& u) {
	if (stats[1].w == 0.0 && stats[1].z == 0.0) return rgb;
	float x = stats[1].z + u.auto_balance * stats[0].y; // highlight log exposure after the frame balance
	float v = scan_curve(exp10(x) * 0.18, st, u);
	float g = mix(1.0, clamp(BW_SCAN_WHITE / max(v, 1e-3), 1.0, 1.5), u.auto_balance);
	float3 y = rgb * g;
	const float k = 0.9;
	return select(y, k + (1.0 - k) * tanh((y - k) / (1.0 - k)), y > k);
}

// Toned B&W print: part a of the silver s is converted, by density:
// selenium acts on the shadows first and deepens them (+12 % density at
// Dmax), sepia on all tones a little more in the highlights (-5 %), gold on
// all tones a little more in the highlights (+3 %). Estimates, not measured.
static float3 tone(float s, constant Film_Uniforms& u) {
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

#include "lab.h"
#include "wb.h"
#include "style.h"
#include "mode.h"
#include "look.h"

// Stages 9-11 of one negative dye triple (LUT path).
static float3 output_rgb(float3 c, texture3d<float, access::sample> print_lut, texture2d<float, access::sample> pcurves,
                         texture3d<float, access::sample> view_lut, device const float4* stats, constant Film_Uniforms& u) {
	if (u.mode.x != 0.0) return mode_output(c, print_lut, u);
	c = lab_density(c, u);
	if (u.path == PATH_SCAN) {
		float3 sd = lut3(print_lut, (c - u.neg_lo.xyz) * u.neg_scale.xyz, HW);
		sd += u.lift.z * (c.x + c.y + c.z) * (1.0 / 3.0);
		sd = wb_scan(sd, u);
		float3 rgb = scan_tone(sd, pcurves, stats, u);
		if (u.flags & FF_BW_SCAN) rgb = bw_scan_white(rgb, pcurves, stats, u);
		return look_character(rgb, u);
	}
	float3 cp = c;
	float3 L = 0.0;
	if (u.path == PATH_PRINT) {
		L = print_exposure(c, lut3(print_lut, (c - u.neg_lo.xyz) * u.neg_scale.xyz, HW), stats, u);
		L = style_exposure(wb_print(L, u), u);
		cp = curve3(pcurves, 0, L, u.curve_dom.z, u.curve_dom.w, HW);
		if (u.flags & FF_MG) cp = float3(cp.x + cp.z);
		if (u.flags & FF_TONE) cp = tone(cp.x, u);
	}
	float3 rgb = view_print(cp, lut3(view_lut, (cp - u.prt_lo.xyz) * u.prt_scale.xyz, HW), u);
	if (u.path == PATH_PRINT) rgb = print_style(rgb, c, L, u);
	if (u.flags & FF_DEBUG) return cp;
	return look_character(rgb, u);
}

// Grain mean correction. Grain is zero-mean in density, but the print or
// scan is not linear, so the mean output of a grainy area moves by about
// 1/2 sum f'' sigma^2: more when zoomed in (more noise per pixel). On a grid
// of GB_BLOCK px: f at the block mean density and at +-sigma per layer
// (independent layers) and +-sigma on all layers (shared grain), weighted by
// the layer correlation rho; the output pass subtracts the bilinear result.
struct Grain_Bias_Uniforms {
	int2  rem;    // region origin mod block (block grid anchored in frame px)
	uint  block;
	float rho;    // correlation of the grain between layers (1 = silver)
	float d_max;  // density at the last table row
	uint  n;      // table rows
	float2 _pad;
};

kernel void film_grain_bias(texture2d<float, access::read> D [[texture(0)]],
                            texture3d<float, access::sample> print_lut [[texture(1)]],
                            texture2d<float, access::sample> pcurves [[texture(2)]],
                            texture3d<float, access::sample> view_lut [[texture(3)]],
                            texture2d<half, access::write> bias [[texture(4)]],
                            constant Film_Uniforms& u [[buffer(0)]],
                            device const float4* stats [[buffer(1)]],
                            constant Grain_Bias_Uniforms& g [[buffer(2)]],
                            constant float4* sigma [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= bias.get_width() || gid.y >= bias.get_height()) return;
	int B = int(g.block);
	// Block of the frame-anchored grid; its pixels inside the region.
	int2 b0 = int2(gid) * B - g.rem;
	int2 size = int2(D.get_width(), D.get_height());
	float3 c = 0.0;
	float n = 0.0;
	for (int y = max(b0.y, 0); y < min(b0.y + B, size.y); y++) {
		for (int x = max(b0.x, 0); x < min(b0.x + B, size.x); x++) {
			c += D.read(uint2(x, y)).xyz;
			n += 1.0;
		}
	}
	if (n == 0.0) {
		bias.write(half4(0.0h), gid);
		return;
	}
	c /= n;
	float3 sg;
	for (int i = 0; i < 3; i++) {
		float x = clamp(c[i] / g.d_max, 0.0, 1.0) * float(g.n - 1);
		uint k = min(uint(x), g.n - 2);
		sg[i] = mix(sigma[k][i], sigma[k + 1][i], x - float(k));
	}
	float3 f0 = output_rgb(c, print_lut, pcurves, view_lut, stats, u);
	float3 ind = 0.0;
	if (g.rho < 1.0) {
		for (int i = 0; i < 3; i++) {
			float3 e = 0.0;
			e[i] = sg[i];
			ind += 0.5 * (output_rgb(c + e, print_lut, pcurves, view_lut, stats, u) + output_rgb(max(c - e, 0.0), print_lut, pcurves, view_lut, stats, u)) - f0;
		}
	}
	float3 joint = 0.0;
	if (g.rho > 0.0) joint = 0.5 * (output_rgb(c + sg, print_lut, pcurves, view_lut, stats, u) + output_rgb(max(c - sg, 0.0), print_lut, pcurves, view_lut, stats, u)) - f0;
	bias.write(half4(half3((1.0 - g.rho) * ind + g.rho * joint), 0.0h), gid);
}

static inline float3 grain_bias_at(texture2d<float, access::sample> bias, uint2 gid, constant Film_Uniforms& u) {
	// Block centres sit at (k + 0.5) B - origin mod B in region px.
	float2 p = (float2(gid) + 0.5 + u.gbias.xy) / u.gbias.z;
	// gbias.w = 1 / block: an exact product instead of a fast-math division.
	if (ANCHORED) return bilinear_px(bias, (float2(gid) + 0.5 + u.gbias.xy) * u.gbias.w).xyz;
	return bias.sample(lin_smp, p / float2(bias.get_width(), bias.get_height()), level(0)).xyz;
}

kernel void film_output(texture2d<float, access::read> D [[texture(0)]],
                        texture3d<float, access::sample> print_lut [[texture(1)]],
                        texture2d<float, access::sample> pcurves [[texture(2)]],
                        texture3d<float, access::sample> view_lut [[texture(3)]],
                        texture2d<half, access::write> out [[texture(4)]],
                        texture2d<float, access::read> mask [[texture(5)]],
                        texture2d<float, access::sample> bias [[texture(6)]],
                        constant Film_Uniforms& u [[buffer(0)]],
                        device const float4* stats [[buffer(1)]],
                        uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= out.get_width() || gid.y >= out.get_height()) return;
	float4 d = D.read(gid);
	float3 c = d.xyz;
	if (u.flags & FF_BORDER) {
		c = border_density(c, mask.read(gid), u);
		d.w = 1.0;
	}
	float3 rgb = output_rgb(c, print_lut, pcurves, view_lut, stats, u);
	if (u.flags & FF_GBIAS) rgb -= grain_bias_at(bias, gid, u);
	out.write(half4(half3(max(rgb, 0.0)), half(d.w)), gid);
}

// Reference: per pixel spectral printing and viewing.
kernel void film_output_ref(texture2d<float, access::read> D [[texture(0)]],
                            texture2d<float, access::sample> pcurves [[texture(2)]],
                            texture2d<half, access::write> out [[texture(4)]],
                            texture2d<float, access::read> mask [[texture(5)]],
                            texture2d<float, access::sample> bias [[texture(6)]],
                            constant Film_Uniforms& u [[buffer(0)]],
                            device const float4* stats [[buffer(1)]],
                            constant Ref_Tables& rt [[buffer(2)]],
                            uint2 gid [[thread_position_in_grid]]) {
	if (gid.x >= out.get_width() || gid.y >= out.get_height()) return;
	float4 d = D.read(gid);
	float3 c = d.xyz;
	if (u.flags & FF_BORDER) {
		c = border_density(c, mask.read(gid), u);
		d.w = 1.0;
	}
	float3 rgb;
	bool neg_only = u.mode.x != 0.0;
	if (!neg_only) c = lab_density(c, u);
	if (neg_only) {
		rgb = mode_output_density(-log10(max(ref_sum(rt.scan, rt.range[2], c), float3(1e-30))), u);
	} else if (u.path == PATH_SCAN) {
		float3 sd = -log10(max(ref_sum(rt.scan, rt.range[2], c), float3(1e-30)));
		sd += u.lift.z * (c.x + c.y + c.z) * (1.0 / 3.0);
		sd = wb_scan(sd, u);
		rgb = scan_tone(sd, pcurves, stats, u);
		if (u.flags & FF_BW_SCAN) rgb = bw_scan_white(rgb, pcurves, stats, u);
	} else {
		float3 cp = c;
		float3 L = 0.0;
		if (u.path == PATH_PRINT) {
			L = print_exposure(c, log10(max(ref_sum(rt.print, rt.range[0], c), float3(1e-30))), stats, u);
			L = style_exposure(wb_print(L, u), u);
			cp = curve3(pcurves, 0, L, u.curve_dom.z, u.curve_dom.w, HW);
			if (u.flags & FF_MG) cp = float3(cp.x + cp.z);
			if (u.flags & FF_TONE) cp = tone(cp.x, u);
		}
		rgb = view_print(cp, -log10(max(ref_sum(rt.view, rt.range[1], cp), float3(1e-12))), u);
		if (u.path == PATH_PRINT) rgb = print_style(rgb, c, L, u);
	}
	if (!neg_only) rgb = look_character(rgb, u);
	if (u.flags & FF_GBIAS) rgb -= grain_bias_at(bias, gid, u);
	out.write(half4(half3(max(rgb, 0.0)), half(d.w)), gid);
}

// Scene analysis of the lab auto balance (Frontier / Noritsu scanners, and the
// LATD analyzer of an optical printer for the print path),
// on the coarse negative of the whole frame. Per pixel: log exposure x per
// layer after the gray-balanced inversion; luminance l = 0.2 B + 0.5 G + 0.3 R;
// chroma k = (R - G, B - G), split into a (along the illuminant axis: amber -
// blue, where light-colour casts lie) and b (green - magenta, across it).
//  1. Histogram of l: shadow (5 %), median and highlight (97 %) points.
//  2. Weight w = mid tones (falls off near the shadow and highlight points),
//     times the reliability of the pixel's channels (toe and shoulder of the
//     negative compress colour differences).
//  3. Colour: grays of the frame sit near the illuminant axis, whatever the
//     cast; large coloured areas (grass, a red wall) mostly do not. Mean a
//     and b of pixels near the axis (|b| ~ 0.12), then again near that mean
//     (a within ~0.3), once over the mid tones and once over the near-white
//     tones (a cast tints whites too; a yellow wall does not make the shirt
//     yellow). Where the two disagree the smaller common cast is used. The
//     cast along the axis is removed for 90 % (up to scan_auto.z), the green -
//     magenta part for 60 % up to 0.15 log. Few near-axis pixels fade the
//     correction. On camera-balanced raws (scan_auto.w > 0) pixels far out on
//     the axis (blue sky, sea, sand) do not vote either.
//  4. Density: median toward -0.2 (key of an average scene) and the highlight
//     point toward +0.65 (diffuse white), half each; 80 % of the error near
//     normal, smoothly limited to +-0.6 log.
// The input is the scene as the camera exposed it (develop/film.blood
// analysis_params): the user's exposure, tone and WB edits act after it.
// stats[0].xyz: log exposure correction per layer; w: near-axis fraction.
// stats[1]: shadow, median, highlight points, density correction.
// stats[2]: (a, b) of the mid tones and of the near-white tones; stats[3]: cast used, near-axis fraction, w first-pick meter (see meter_offset).
// stats[5]: print_timing (printer density correction, integrated log exposure, the same
// without retained silver, silver as log exposure); scan path: z = first-pick meter at auto 1.
// stats[4]: scan path white / black stretch (x above gray, y below), white (1 %) and black (99 %) points.
//  5. Scan white and black point (a Frontier / Noritsu operator): the frame's
//     99 % point goes to L* 96 and its 1 % point to L* 5 (or just above the
//     preset's floor) by scaling the log exposure above / below the gray card
//     (1..1.8 above, 1..1.5 below; never a compression).
#define SS_N 512
#define SS_SAMPLES 16384.0
#define SS_BINS 128
#define SS_LO -4.0
#define SS_HI 4.0

static inline bool scan_pixel(texture2d<float, access::read> H, texture2d<float, access::sample> curves, texture3d<float, access::sample> scan,
                              texture2d<float, access::sample> st, uint2 p, constant Film_Uniforms& u, thread float& l, thread float2& k, thread float& rel,
                              thread float3& t, thread float4& t0) {
	float4 v = H.read(p);
	if (v.w <= 0.0) return false;
	float3 L = log_exposure(v.xyz, u);
	// Developed as a uniform area (interimage included, like the image itself).
	float3 c = develop_pixel(L, inhibitor(curve3(curves, 0, L, u.curve_dom.x, u.curve_dom.y, HW), u), curves, u);
	// Retained silver of a bleach bypass on the negative (as scan_tone / print_exposure).
	float3 sd0 = lut3(scan, (c - u.neg_lo.xyz) * u.neg_scale.xyz, HW);
	float3 sd = sd0 + u.lift.z * (c.x + c.y + c.z) * (1.0 / 3.0);
	// The analysis reads the stock's own gray scale (as on the print path), so
	// the same scene gets the same correction on every stock and the stock's
	// contrast and crossover stay in the shared profile's scan.
	float3 x = scan_logh_own(sd, st, u);
	t = exp10(-sd);
	l = dot(x, float3(0.2, 0.5, 0.3));
	t0 = float4(exp10(-sd0), u.lift.z > 0.0 ? l - dot(scan_logh_own(sd0, st, u), float3(0.2, 0.5, 0.3)) : 0.0); // w: silver as log exposure
	k = float2(x.z - x.y, x.x - x.y);
	float3 r = curve3(st, 2, x, u.scan_dom.z, u.scan_dom.w, HW);
	rel = smoothstep(0.25, 0.7, min(r.x, min(r.y, r.z)));
	return true;
}

// Printer auto timing of the print path (an LATD optical printer, not a
// scanner): the printer integrates the light through the whole negative, so a
// frame that is mostly thin (mostly dark scene) prints lighter, a mostly dense
// one darker; it does not protect highlights. tsum: sum of the negative's
// transmittance per channel (scanner densities above base) and the pixel
// count. The integrated density goes through the negative's own inversion to
// log exposure (gray card = 0); an average scene integrates to PT_AIM.
// Average-frame aim checked by film_test auto (print rows).
// The retained silver of a bleach bypass on the negative is processing
// density, not scene: the printer takes its shift of the median out in full
// (up to 1.5 log; the 0.65 slope and 0.6 limit are for scene content), so the
// bypass keeps its contrast and blown highlights but the frame is not
// printed 2 stops light.
// tsum0: xyz the same without the silver.
// Returns x: print density correction (log exposure, sign of stats[0]),
// y: integrated log exposure, z: the same without silver, w: the silver's
// mean log exposure.
#define PT_AIM -0.15  // integrated log exposure of an average frame (log-uniform 3-90 % reflectance)
#define PT_SLOPE 0.65 // correction slope: less than full, against subject failure
#define PT_DEAD 0.05  // soft dead zone: average frames keep their timing
#define PT_MAX 0.6

// Printer density correction of an integrated log exposure li.
static inline float print_timing_of(float li) {
	float e = PT_SLOPE * (li - PT_AIM);
	e -= PT_DEAD * tanh(e / PT_DEAD);
	return -clamp(e, -PT_MAX, PT_MAX);
}

static inline float print_timing_full(float l0, float ls) {
	return print_timing_of(l0) - clamp(ls, 0.0, 1.5);
}

static float4 print_timing(float4 tsum, float4 tsum0, texture2d<float, access::sample> st, constant Film_Uniforms& u) {
	if (tsum.w < 16.0) return 0.0;
	const float3 lw = float3(0.2, 0.5, 0.3);
	float li = dot(scan_logh_own(-log10(max(tsum.xyz / tsum.w, float3(1e-6))), st, u), lw);
	// Scene part: the integrated negative without the silver; the silver
	// part (the median shift) is set from the histograms in film_scan_stats.
	float l0 = dot(scan_logh_own(-log10(max(tsum0.xyz / tsum.w, float3(1e-6))), st, u), lw);
	return float4(print_timing_full(l0, 0.0), li, l0, 0.0);
}

// Log exposure (gray card 0) where the scan tone reaches y, by bisection in [lo, hi].
static float scan_level(texture2d<float, access::sample> st, constant Film_Uniforms& u, float y, float lo, float hi) {
	for (int i = 0; i < 24; i++) {
		float m = 0.5 * (lo + hi);
		if (scan_curve(0.18 * exp10(m), st, u) < y) lo = m; else hi = m;
	}
	return 0.5 * (lo + hi);
}

kernel void film_scan_stats(texture2d<float, access::read> H [[texture(0)]],
                            texture2d<float, access::sample> curves [[texture(1)]],
                            texture3d<float, access::sample> scan [[texture(2)]],
                            texture2d<float, access::sample> st [[texture(3)]],
                            device float4* stats [[buffer(1)]],
                            constant Film_Uniforms& u [[buffer(0)]],
                            uint lid [[thread_index_in_threadgroup]]) {
	threadgroup atomic_uint hist[SS_BINS];
	threadgroup atomic_uint hist0[SS_BINS]; // without retained silver (bleach bypass on the negative)
	threadgroup float4 acc[SS_N];
	threadgroup float4 acc2[SS_N];
	threadgroup float4 shared_v;
	threadgroup float2 shared_e;
	uint w = H.get_width(), h = H.get_height();
	// About 16k samples on a regular grid: plenty for a frame statistic.
	uint sd = max(uint(ceil(sqrt(float(w * h) / SS_SAMPLES))), 1u);
	uint sw = (w + sd - 1) / sd, n = sw * ((h + sd - 1) / sd);
	for (uint b = lid; b < SS_BINS; b += SS_N) {
		atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
		atomic_store_explicit(&hist0[b], 0u, memory_order_relaxed);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	float4 tsum = 0.0; // transmittance of the negative per channel, pixel count
	float4 tsum0 = 0.0; // the same without retained silver
	for (uint i = lid; i < n; i += SS_N) {
		float l, rel; float2 k; float3 t; float4 t0;
		if (!scan_pixel(H, curves, scan, st, uint2(i % sw, i / sw) * sd, u, l, k, rel, t, t0)) continue;
		tsum += float4(t, 1.0);
		tsum0 += t0;
		uint b = uint(clamp((l - SS_LO) / (SS_HI - SS_LO) * SS_BINS, 0.0, float(SS_BINS - 1)));
		atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
		if (u.lift.z > 0.0) {
			uint b0 = uint(clamp((l - t0.w - SS_LO) / (SS_HI - SS_LO) * SS_BINS, 0.0, float(SS_BINS - 1)));
			atomic_fetch_add_explicit(&hist0[b0], 1u, memory_order_relaxed);
		}
	}
	acc[lid] = tsum;
	acc2[lid] = tsum0;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (uint s = SS_N / 2; s > 0; s >>= 1) {
		if (lid < s) {
			acc[lid] += acc[lid + s];
			acc2[lid] += acc2[lid + s];
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	if (lid == 0) stats[5] = print_timing(acc[0], acc2[0], st, u);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (lid == 0) {
		uint total = 0;
		for (uint b = 0; b < SS_BINS; b++) total += atomic_load_explicit(&hist[b], memory_order_relaxed);
		float pts[5] = {0.05, 0.5, 0.97, 0.01, 0.99};
		float res[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
		for (int q = 0; q < 5; q++) {
			uint need = uint(pts[q] * float(total)), run = 0;
			for (uint b = 0; b < SS_BINS; b++) {
				uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
				if (run + c > need) {
					float f = c > 0 ? float(need - run) / float(c) : 0.5;
					res[q] = SS_LO + (float(b) + f) * (SS_HI - SS_LO) / float(SS_BINS);
					break;
				}
				run += c;
			}
		}
		shared_v = float4(res[0], res[1], res[2], float(total));
		shared_e = float2(res[3], res[4]);
		// Bleach bypass on the negative: the silver as the shift of the
		// median log exposure (the operator prints for the mid tones).
		if (u.lift.z > 0.0 && total > 0) {
			uint need = total / 2, run = 0;
			float m0 = res[1];
			for (uint b = 0; b < SS_BINS; b++) {
				uint c = atomic_load_explicit(&hist0[b], memory_order_relaxed);
				if (run + c > need) {
					m0 = SS_LO + (float(b) + (c > 0 ? float(need - run) / float(c) : 0.5)) * (SS_HI - SS_LO) / float(SS_BINS);
					break;
				}
				run += c;
			}
			float4 pt = stats[5];
			pt.w = max(res[1] - m0, 0.0);
			pt.x = print_timing_full(pt.z, pt.w);
			stats[5] = pt;
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	float4 pv = shared_v;
	if (pv.w < 16.0) {
		if (lid == 0) {
			stats[0] = 0.0;
			stats[1] = 0.0;
			stats[3] = 0.0;
			stats[4] = float4(1.0, 1.0, 0.0, 0.0);
			stats[5] = 0.0;
		}
		return;
	}
	float lo = pv.x, hi = pv.z;
	float band = max(0.25 * (hi - lo), 0.05);
	float2 ax = u.scan_auto.xy, pe = float2(-ax.y, ax.x);
	float4 est = 0.0; // (a, b) of the mid tones, (a, b) of the near-white tones
	float frac = 0.0;
	float wlo = mix(pv.y, hi, 0.5);
	for (int pass = 0; pass < 2; pass++) {
		float4 t4 = 0.0, t5 = 0.0; // a w, b w, w, mid-tone weight; same for the near-white weight
		for (uint i = lid; i < n; i += SS_N) {
			float l, rel; float2 k; float3 t; float4 t0;
			if (!scan_pixel(H, curves, scan, st, uint2(i % sw, i / sw) * sd, u, l, k, rel, t, t0)) continue;
			float wl = smoothstep(lo, lo + band, l) * (1.0 - smoothstep(hi - band, hi, l));
			float wh = smoothstep(wlo, hi, l) * (1.0 - smoothstep(hi + 0.2, hi + 0.4, l));
			float a = dot(k, ax), b = dot(k, pe);
			float wn = rel * exp(-b * b / (2.0 * 0.12 * 0.12));
			if (u.scan_auto.w > 0.0) wn *= exp(-a * a / (2.0 * u.scan_auto.w * u.scan_auto.w));
			float wm = wn, ww = wn;
			if (pass == 1) {
				wm *= exp(-(a - est.x) * (a - est.x) / (2.0 * 0.3 * 0.3));
				ww *= exp(-(a - est.z) * (a - est.z) / (2.0 * 0.3 * 0.3));
			}
			t4 += float4(a, b, 1.0, 0.0) * (wm * wl) + float4(0.0, 0.0, 0.0, wl);
			t5 += float4(a, b, 1.0, 0.0) * (ww * wh);
		}
		acc[lid] = t4;
		acc2[lid] = t5;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		for (uint s = SS_N / 2; s > 0; s >>= 1) {
			if (lid < s) {
				acc[lid] += acc[lid + s];
				acc2[lid] += acc2[lid + s];
			}
			threadgroup_barrier(mem_flags::mem_threadgroup);
		}
		float4 t = acc[0], tw = acc2[0];
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (t.z > 1e-6) est.xy = t.xy / t.z;
		est.zw = tw.z > 1e-6 ? tw.xy / tw.z : est.xy;
		frac = t.w > 1e-6 ? t.z / t.w : 0.0;
	}
	// A cast lights the whites too. Where mid tones and whites disagree, a
	// coloured subject is the likelier cause: keep the smaller common cast.
	float2 cast = select(float2(0.0), sign(est.xy) * min(abs(est.xy), abs(est.zw)), est.xy * est.zw > 0.0);
	if (lid == 0) {
		float guard = smoothstep(0.04, 0.2, frac);
		float2 cc = -guard * (0.9 * clamp(cast.x, -u.scan_auto.z, u.scan_auto.z) * ax + 0.6 * clamp(cast.y, -u.print_auto.w, u.print_auto.w) * pe); // R and B relative to G
		float3 corr = float3(cc.y, 0.0, cc.x);
		corr -= dot(corr, float3(0.2, 0.5, 0.3)); // keep the luminance
		float e = 0.5 * (pv.y + 0.2) + 0.5 * (pv.z - 0.65);
		// Partial correction (80 % near normal), smoothly limited to +-0.6 log:
		// no dead zone, so the result moves continuously with the frame.
		float dens = -0.6 * tanh(0.8 * e / 0.6);
		// Shared profile: the correction in its units (stock gamma / profile gamma).
		float3 c0 = corr + dens;
		if (u.scan_fix.w > 0.0) c0 *= u.scan_rel.xyz;
		stats[0] = float4(c0, frac);
		stats[1] = float4(pv.x, pv.y, pv.z, dens);
		stats[2] = est;
		stats[3] = float4(cast, frac, 0.0);
		// Scan white and black point, in the corrected log exposure of the
		// frame. The black: the operator's shadow point, the 1 % point toward
		// L* 5, but at most x1.2 below the gray card (x1.5 pulled soft frames
		// 12 L* under film off on Oahu; without it frames kept the film
		// base's grey, p1 L* 10 against 2-7 in lab scans, ghest-inspo).
		float2 k = 1.0;
		if (u.path == PATH_SCAN) {
			float xw = shared_e.y + dens;
			float xt = scan_level(st, u, 0.906, 0.0, 3.0); // L* 96
			if (xw > 0.05) k.x = clamp(xt / xw, 1.0, 2.2);
			float xb = shared_e.x + dens;
			float xbt = scan_level(st, u, 0.0055, -3.0, 0.0); // L* 5
			if (xb < -0.05) k.y = clamp(xbt / xb, 1.0, 1.2);
		}
		stats[4] = float4(k, shared_e);
		// First-pick meter: one exposure (camera log H, applied after the lab
		// correction and outside auto balance) that puts the median gray on
		// the film-off render's median luminance. Solved for the frame at film
		// exposure 0 (median and lab correction without it), so the film
		// exposure keeps its own effect, the lab's partial correction included.
		// Auto balance, flare and the display mode are not in the analysis
		// key: the scan path solves for auto 1 (stats[5].z) and auto 0
		// (stats[3].w) and the output blends; the print path stores the
		// printer correction at film exposure 0 (stats[3].w) and the output
		// solves (meter_offset).
		if (u.meter.x > 0.0) {
			// Low-key frame: the median lies in the black ground, under the
			// medium's black; the metered point moves to the lit subject.
			float med = mix(pv.y, pv.z, u.meter_key.x) - u.meter.z;
			if (u.path == PATH_SCAN) {
				float dens0 = -0.6 * tanh(0.8 * (e - u.meter.z) / 0.6);
				for (int a = 0; a < 2; a++) {
					float2 kk = a == 1 ? k : float2(1.0);
					float lo2 = -1.0, hi2 = 1.0;
					for (int i = 0; i < 20; i++) {
						float mm = 0.5 * (lo2 + hi2);
						float y = scan_curve(scan_stretch(0.18 * exp10(med + float(a) * dens0 + mm), kk), st, u);
						if (y < u.meter.x) lo2 = mm; else hi2 = mm;
					}
					if (a == 1) stats[5].z = 0.5 * (lo2 + hi2);
					else stats[3].w = 0.5 * (lo2 + hi2);
				}
			} else {
				stats[3].w = print_timing_full(stats[5].z - u.meter.z, stats[5].w);
			}
		}
	}
}
