// Lab layer (DI zone): creative density moves on the negative dye amounts c
// before the print or scan (docs/film/engine.md). Uniforms: u.lab, filled
// by lab.blood lab_uniforms. u.lab[3].w = 0 is identity: the stage returns early.
//   lab[0]: xyz gray card dye (B, G, R); w contrast stretch of the highlights
//   lab[1]: x richness, y vibrance, z hi-sat k (hisat - 1), w de-fog floor (dye)
//   lab[2]: x split hue (rad), y highlight push, z shadow push, w pivot (-1..1)
//   lab[3]: x split dead zone (0..1), w 1 = block on

// Zero-mean basis of the dye chroma plane (yellow, magenta, cyan layers).
constant float3 LAB_E1 = float3(0.8164966, -0.4082483, -0.4082483);
constant float3 LAB_E2 = float3(0.0, 0.7071068, -0.7071068);
// Skin: more yellow and magenta dye than cyan (zero-mean, unit).
constant float3 LAB_SKIN = float3(0.5345225, 0.2672612, -0.8017837);

static inline float3 lab_density(float3 c, constant Film_Uniforms& u) {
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
