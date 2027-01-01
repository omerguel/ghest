// White balance as density and region colour (docs/film/engine.md).
// Uniforms: u.wb, filled by wb.blood wb_uniforms. Zero offsets = identity.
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
static inline float wb_weight(float n, float kind) {
	if (kind == 1.0) return smoothstep(0.0, 0.25, n) * smoothstep(0.0, 0.25, 1.0 - n);
	if (kind == 2.0) return exp(-(n - 0.5) * (n - 0.5) / (2.0 * 0.18 * 0.18));
	if (kind == 3.0) return exp(-(n - 0.85) * (n - 0.85) / (2.0 * 0.12 * 0.12));
	if (kind == 4.0) return exp(-(n - 0.15) * (n - 0.15) / (2.0 * 0.12 * 0.12));
	return 1.0;
}

// Gaussian window of a region: centre c, base width w, scaled by the region range.
static inline float wb_window(float n, float c, float w, float range) {
	float s = w * range;
	return exp(-(n - c) * (n - c) / (2.0 * s * s));
}

// Density offset (Y, M, C) at tone n: the balance and the three region colours.
static inline float3 wb_offset(float n, constant Film_Uniforms& u) {
	float r = u.wb[1].w;
	float3 o = u.wb[0].xyz * wb_weight(n, u.wb[0].w);
	o += u.wb[1].xyz * wb_window(n, 0.15, 0.12, r);
	o += u.wb[2].xyz * wb_window(n, 0.5, 0.18, r);
	o += u.wb[3].xyz * wb_window(n, 0.85, 0.12, r);
	return o;
}

static inline bool wb_none(constant Film_Uniforms& u) {
	return all(u.wb[0].xyz == 0.0) && all(u.wb[1].xyz == 0.0) && all(u.wb[2].xyz == 0.0) && all(u.wb[3].xyz == 0.0);
}

// Scan path: scanner densities sd (layer order B, G, R) before the scan tone.
// Filtration adds density, so the scan's density goes down by the offset.
static inline float3 wb_scan(float3 sd, constant Film_Uniforms& u) {
	if (wb_none(u)) return sd;
	float x = dot((sd - u.wb[4].xyz) * u.wb[5].xyz, float3(1.0 / 3.0)); // log H from the gray card
	float n = clamp(0.5 + WB_TONE_SCALE * x, 0.0, 1.0);
	return sd - wb_offset(n, u);
}

// Print path: print log exposure L per print layer (B, G, R) before the print curve.
// More print exposure is more print density, so the offset adds to L.
static inline float3 wb_print(float3 L, constant Film_Uniforms& u) {
	if (wb_none(u)) return L;
	float x = dot(L - u.wb[4].xyz, float3(1.0 / 3.0)); // log H from the neutral aim
	float n = clamp(0.5 - WB_TONE_SCALE * x, 0.0, 1.0); // a bright scene gives less print exposure
	return L + wb_offset(n, u);
}

// Balance bound (engine.md), a pass after film_scan_stats (engine.blood dispatches
// it only when balance_bound > 0, so the analysis kernel stays exact at the default).
// Limits the auto balance stats[0].xyz to +-bound (log); the exposure part (dens,
// stats[1].w) is kept, so the light is corrected, not the film.
kernel void film_balance_bound(device float4* stats [[buffer(1)]], constant Film_Uniforms& u [[buffer(0)]]) {
	float bnd = u.wb[5].w;
	float3 rel = u.scan_fix.w > 0.0 ? u.scan_rel.xyz : float3(1.0);
	float3 d = stats[1].w * rel;
	stats[0].xyz = clamp(stats[0].xyz - d, -bnd, bnd) + d;
}
