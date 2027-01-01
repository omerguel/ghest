// Stock character (look.blood): the signature of the stock on top of the
// neutral print or scan. Display linear Rec.2020 in and out. u.look[0].x = 0
// is identity (early return).
//   look[0]: x amount, y black (display Y), z shoulder start Y, w shoulder scale
//   look[1]: xy OkLab a b tint at black, zw at white
//   look[2]: x chroma, y green hue move (rad), z green chroma, w share of the tints on skin
//   look[3]: x blue hue move (rad), y blue chroma, z red chroma, w contrast amount

static constant float3x3 LOOK_LMS = float3x3(float3(0.6166884, 0.2651402, 0.1001506),
                                             float3(0.3601591, 0.6358565, 0.2040043),
                                             float3(0.0230433, 0.0990302, 0.6963247));
static constant float3x3 LOOK_RGB = float3x3(float3(2.1401406, -0.8848324, -0.0485791),
                                             float3(-1.2463560, 2.1631726, -0.4544909),
                                             float3(0.1064317, -0.2783615, 1.5023562));
static constant float3x3 OK_LAB = float3x3(float3(0.2104542553, 1.9779984951, 0.0259040371),
                                           float3(0.7936177850, -2.4285922050, 0.7827717662),
                                           float3(-0.0040720468, 0.4505937099, -0.8086757660));
static constant float3x3 OK_LMS = float3x3(float3(1.0, 1.0, 1.0),
                                           float3(0.3963377774, -0.1055613458, -0.0894841775),
                                           float3(0.2158037573, -0.0638541728, -1.2914855480));

// Smooth bump on the hue circle: 1 at c, 0 beyond w (rad).
static inline float look_band(float h, float c, float w) {
	float d = abs(h - c);
	d = min(d, 6.2831853 - d);
	float t = saturate(1.0 - d / w);
	return t * t * (3.0 - 2.0 * t);
}

static float3 look_character(float3 rgb, constant Film_Uniforms& u) {
	float k = u.look[0].x;
	if (k == 0.0) return rgb;
	// Above 100%, strengthen the transform itself. Extrapolating two tone
	// curves with mix(..., k > 1) can reverse the brightest tones.
	float strength = u.look[3].w > 0.0 ? max(k, 1.0) : 1.0;
	float3 x0 = max(rgb, 0.0);
	const float3 luma = float3(0.2627, 0.6780, 0.0593);
	// Tone: a soft shoulder, then the black lifted (luminance only).
	float y = dot(x0, luma);
	// Add separation around mid gray with fixed black and white endpoints,
	// then apply the shoulder. Highlights cannot exceed white from contrast.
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
	float3 c = y > 1e-7 ? x0 * (y2 / y) : float3(y2);
	// OkLab.
	float3 lms = LOOK_LMS * c;
	lms = sign(lms) * pow(abs(lms), 1.0 / 3.0);
	float3 lab = OK_LAB * lms;
	float C = length(lab.yz);
	float h = atan2(lab.z, lab.y);
	if (h < 0.0) h += 6.2831853;
	// Hue bands: reds 29, skin 60, greens 135, blues 250 degrees.
	float wr = look_band(h, 0.51, 0.45);
	float ws = look_band(h, 1.05, 0.40) * saturate(C * 20.0);
	float wg = look_band(h, 2.36, 0.70);
	float wb = look_band(h, 4.36, 0.70);
	h += strength * (wg * u.look[2].y + wb * u.look[3].x);
	float cs = u.look[2].x * (1.0 + wg * (u.look[2].z - 1.0)) * (1.0 + wb * (u.look[3].y - 1.0)) * (1.0 + wr * (u.look[3].z - 1.0));
	if (strength > 1.0) cs = pow(max(cs, 1e-5), strength);
	cs = mix(cs, min(cs, 1.0), ws);
	float2 ab = C * cs * float2(cos(h), sin(h));
	// Tints: shadows below the mid gray (OkLab L 0.57), highlights above it.
	float L = lab.x;
	float t0 = saturate(1.0 - L / 0.6);
	float t1 = smoothstep(0.55, 1.0, L);
	ab += strength * (t0 * t0 * u.look[1].xy + t1 * u.look[1].zw) * mix(1.0, u.look[2].w, ws);
	lms = OK_LMS * float3(L, ab);
	float3 out = LOOK_RGB * (lms * lms * lms);
	return mix(rgb, out, u.look[3].w > 0.0 ? min(k, 1.0) : k);
}
