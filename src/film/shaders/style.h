// Print system and print style (docs/film/engine.md), print path only.
// Uniforms: u.style, filled by style.blood style_uniforms. Legacy contact
// printing is identity; v5 Full colour paper uses the finished-print weights.
//   style[1] = telecine: display gray, flag, curve exponent, curve scale
//   style[2] = telecine: black, print-like share
//   style[3] = telecine: print log exposure of the gray card per layer
//   style[4] = xyz print log exposure of the neutral aim per layer, w 1 = remap on
//   style_curve = print-equivalent camera log H at scene log H -2.4 + 0.32 k, k = 0..15
//   style[5] = x chroma scale, y black point (1 = paper lift kept), z share of the tone remap

// Print style as a lab would print a long-scale scene: each scene exposure is
// moved, in print exposure and before the paper, to where the print shows it
// on a filmic scale (style.blood STYLE_TONE): open shadows, a long highlight
// roll-off. The move is one camera log H shift for all layers (x each layer's
// printing gamma), so the print's own colour at each level stays. style[5].z
// blends from the contact print (0) to the full remap (1).
#define STYLE_KNOT_LO -2.4
#define STYLE_KNOT_STEP 0.32
static inline float style_knot(constant Film_Uniforms& u, int i) {
	i = clamp(i, 0, 15);
	return u.style_curve[i >> 2][i & 3];
}
static inline float style_remap(float h, constant Film_Uniforms& u) {
	float x = (h - STYLE_KNOT_LO) / STYLE_KNOT_STEP;
	if (x <= 0.0) return style_knot(u, 0) + x * (style_knot(u, 1) - style_knot(u, 0));
	if (x >= 15.0) return style_knot(u, 15) + (x - 15.0) * (style_knot(u, 15) - style_knot(u, 14));
	int i = int(x);
	float t = x - float(i);
	// Catmull-Rom: smooth slope across the knots, no kinks in gradients.
	float p0 = style_knot(u, i - 1), p1 = style_knot(u, i), p2 = style_knot(u, i + 1), p3 = style_knot(u, i + 2);
	if (i == 0) p0 = 2.0 * p1 - p2;
	if (i >= 14) p3 = 2.0 * p2 - p1;
	return p1 + 0.5 * t * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)));
}
static inline float3 style_exposure(float3 L, constant Film_Uniforms& u) {
	if (u.style[4].w == 0.0) return L;
	float3 gm = max(u.print_auto.xyz, 0.05);
	const float3 w = float3(0.2, 0.5, 0.3);
	float h = dot(u.style[4].xyz - L, w) / dot(gm, w);
	float h2 = mix(h, style_remap(h, u), u.style[5].z);
	return L - gm * (h2 - h);
}

// Telecine_Curve: a tone curve on the scene exposure, no print colour.
static inline float3 telecine_output(float3 rgb, float3 L, constant Film_Uniforms& u) {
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
static inline float3 print_style(float3 rgb, float3 c, float3 L, constant Film_Uniforms& u) {
	if (u.style[1].y > 0.5) return telecine_output(max(rgb, 1e-6), L, u);
	float color = u.style[5].x, black = u.style[5].y;
	if (color == 1.0 && black == 1.0) return rgb;
	const float3 luma = float3(0.2627, 0.6780, 0.0593);
	float3 out = rgb;
	if (color != 1.0) {
		float3 lr = log(max(rgb, 1e-6));
		float ll = dot(lr, luma);
		out = exp(ll + (lr - ll) * color);
	}
	// Black point: 1 keeps the paper lift, 0 moves the lift to display zero.
	float d = (1.0 - black) * u.lift.x;
	out = (out - d) / (1.0 - d);
	return max(out, 0.0);
}
