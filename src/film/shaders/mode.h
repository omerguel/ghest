// Film modes (docs/film/engine.md). Called only when u.mode.x != 0.
// Uniforms: u.mode, filled by mode.blood mode_uniforms.
//
// Negative_Only writes the negative as a Cineon-like log scan:
//   code = 95 + 500 D per channel, value = code / 1023,
// D = scanner density above the film base. The scan LUT and the reference
// scan band are zero at zero dye by construction (engine.blood, scan_lut).

// Encode scanner densities D above base (layer order B, G, R) to output order R, G, B.
static inline float3 mode_encode(float3 D) {
	return ((95.0 + 500.0 * D) * (1.0 / 1023.0)).zyx;
}

// Output for scanner densities d (layer order B, G, R), reference path.
static inline float3 mode_output_density(float3 d, constant Film_Uniforms& u) {
	return mode_encode(d);
}

// LUT path: negative dye amounts c. The LUT is bound as scan_lut (encode_output).
// Subtract its value at zero dye: the trilinear fetch need not hit exact zero.
static inline float3 mode_output(float3 c, texture3d<float, access::sample> lut, constant Film_Uniforms& u) {
	float3 c0 = (0.0 - u.neg_lo.xyz) * u.neg_scale.xyz;
	float3 D = lut3(lut, (c - u.neg_lo.xyz) * u.neg_scale.xyz, HW) - lut3(lut, c0, HW);
	return mode_encode(D);
}
