// The same quadratic outline coverage used by text.metal.
ByteAddressBuffer jobs : register(t0);
ByteAddressBuffer curves : register(t1);
RWTexture2D<float> atlas : register(u32);

float row_coverage(uint start, uint count, float px, float y) {
    float cov = 0;
    [loop] for (uint i = 0; i < count; i++) {
        uint offset = (start + i) * 24;
        float2 p0 = asfloat(curves.Load2(offset));
        float2 p1 = asfloat(curves.Load2(offset + 8));
        float2 p2 = asfloat(curves.Load2(offset + 16));
        float y0 = p0.y-y, y1 = p1.y-y, y2 = p2.y-y;
        uint code = (0x2E74u >> ((y0>0 ? 2u:0u) + (y1>0 ? 4u:0u) + (y2>0 ? 8u:0u))) & 3u;
        if (code == 0) continue;
        float a = y0-2*y1+y2, b = y0-y1;
        float t0, t1;
        if (abs(a) < 1.0/65536.0) {t0 = t1 = y0/(2*b);}
        else {
            float d = sqrt(max(b*b-a*y0, 0.0));
            if (b >= 0) {t0=y0/(b+d); t1=(b+d)/a;}
            else {t0=(b-d)/a; t1=y0/(b-d);}
        }
        float ax=p0.x-2*p1.x+p2.x, bx=p0.x-p1.x;
        if ((code&1u) != 0) {float x=(ax*t0-2*bx)*t0+p0.x; cov+=saturate(px+1-x);}
        if (code > 1u) {float x=(ax*t1-2*bx)*t1+p0.x; cov-=saturate(px+1-x);}
    }
    return cov;
}

[numthreads(8,8,1)]
void rasterize_glyphs(uint3 gid : SV_DispatchThreadID) {
    uint4 job = jobs.Load4(gid.z * 16);
    uint2 origin=uint2(job.x&65535u, job.x>>16);
    uint2 size=uint2(job.y&65535u, job.y>>16);
    if (any(gid.xy >= size)) return;
    float sum=0;
    [unroll] for (uint r=0; r<16; r++) {
        float y=float(gid.y)+(float(r)+0.5)/16.0;
        sum+=min(abs(row_coverage(job.z, job.w, float(gid.x), y)), 1.0);
    }
    atlas[origin+gid.xy]=sum/16.0;
}
