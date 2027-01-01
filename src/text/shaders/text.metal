#include <metal_stdlib>
using namespace metal;

// One glyph cell in the atlas. Curves are quadratic beziers in cell pixel
// space (origin top-left of the cell, y down).
struct Raster_Job {
	ushort2 origin;
	ushort2 size;
	uint    curve_start;
	uint    curve_count;
};

struct Curve {
	float2 p0, p1, p2;
};

constant uint SAMPLE_ROWS = 16;

// Signed horizontal coverage of the pixel row [px, px + 1] at height y.
// Each crossing at x adds dir * the part of the pixel right of x, which
// integrates the nonzero winding number over the row exactly.
static float row_coverage(device const Curve *curves, uint count, float px, float y) {
	float cov = 0;
	for (uint i = 0; i < count; i++) {
		Curve c = curves[i];
		float y0 = c.p0.y - y, y1 = c.p1.y - y, y2 = c.p2.y - y;

		// Root eligibility from the endpoint and control signs (Lengyel, Slug).
		uint code = (0x2E74u >> (((y0 > 0) ? 2u : 0u) + ((y1 > 0) ? 4u : 0u) + ((y2 > 0) ? 8u : 0u))) & 3u;
		if (code == 0) continue;

		float a = y0 - 2 * y1 + y2;
		float b = y0 - y1;
		float t0, t1;
		if (abs(a) < 1.0 / 65536.0) {
			t0 = t1 = y0 / (2 * b);
		} else {
			float d = sqrt(max(b * b - a * y0, 0.0));
			// Stable form of (b -+ d) / a.
			if (b >= 0) {
				t0 = y0 / (b + d);
				t1 = (b + d) / a;
			} else {
				t0 = (b - d) / a;
				t1 = y0 / (b - d);
			}
		}

		float ax = c.p0.x - 2 * c.p1.x + c.p2.x;
		float bx = c.p0.x - c.p1.x;
		if (code & 1u) {
			float x = (ax * t0 - 2 * bx) * t0 + c.p0.x;
			cov += saturate(px + 1 - x);
		}
		if (code > 1u) {
			float x = (ax * t1 - 2 * bx) * t1 + c.p0.x;
			cov -= saturate(px + 1 - x);
		}
	}
	return cov;
}

// Grid: (ceil(max_w / 8), ceil(max_h / 8), job_count) threadgroups of 8x8.
kernel void rasterize_glyphs(
	device const Raster_Job *jobs   [[buffer(0)]],
	device const Curve      *curves [[buffer(1)]],
	texture2d<float, access::write> atlas [[texture(0)]],
	uint3 gid [[thread_position_in_grid]])
{
	Raster_Job job = jobs[gid.z];
	if (gid.x >= job.size.x || gid.y >= job.size.y) return;

	device const Curve *glyph = curves + job.curve_start;
	float px = float(gid.x);
	float sum = 0;
	for (uint r = 0; r < SAMPLE_ROWS; r++) {
		float y = float(gid.y) + (float(r) + 0.5) / float(SAMPLE_ROWS);
		// abs: TrueType and CFF use opposite contour orientations.
		// min: overlapping contours (variable fonts) reach winding 2.
		sum += min(abs(row_coverage(glyph, job.curve_count, px, y)), 1.0);
	}
	float coverage = sum / float(SAMPLE_ROWS);
	atlas.write(float4(coverage, 0, 0, 0), uint2(job.origin) + gid.xy);
}
