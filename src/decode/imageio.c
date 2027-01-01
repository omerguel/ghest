// The image decoders of macOS (ImageIO) for the files that libjpeg-turbo and LibRaw do not read. The values are the ones that the
// file stores: no color conversion, no blending with the alpha, no rotation. Handles and structs: see native.c.
#include <Accelerate/Accelerate.h>
#include <ImageIO/ImageIO.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
	CGImageSourceRef src;
	CGImageRef img;
	CFDataRef data;        // pixels of img, as macOS decoded them
	CGColorSpaceRef space; // of the values that ghd_pic_read gives
	CFDataRef icc;
} Pic;

#define PIC(h) ((Pic *)(uintptr_t)(h))

typedef struct {
	int32_t width, height;
	int32_t bits;                // of a value: 8, or 16 for all files with more
	int32_t icc;                 // bytes of the color profile
	int32_t primaries, transfer; // numbers of H.273, 2: not known
} PicInfo;

_Static_assert(sizeof(PicInfo) == 24, "struct of native.blood");

static void release(CFTypeRef o) {
	if (o) CFRelease(o);
}

static void drop_image(Pic *p) {
	release(p->img);
	release(p->data);
	release(p->space);
	release(p->icc);
	*p = (Pic){.src = p->src};
}

void ghd_pic_close(uint64_t h) {
	drop_image(PIC(h));
	release(PIC(h)->src);
	free(PIC(h));
}

// 0 when macOS does not read the file as an image.
uint64_t ghd_pic_open(const uint8_t *path, size_t n) {
	CFURLRef url = CFURLCreateFromFileSystemRepresentation(NULL, path, (CFIndex)n, false);
	CGImageSourceRef src = url ? CGImageSourceCreateWithURL(url, NULL) : NULL;
	release(url);
	Pic *p = src && CGImageSourceGetCount(src) > 0 ? calloc(1, sizeof(Pic)) : NULL;
	if (!p) {
		release(src);
		return 0;
	}
	p->src = src;
	return (uint64_t)(uintptr_t)p;
}

// The main image of the file, or only the thumbnail that the file has beside it.
static CGImageRef make_image(CGImageSourceRef src, int thumb) {
	const void *keys[] = {kCGImageSourceShouldCache, kCGImageSourceShouldAllowFloat, kCGImageSourceCreateThumbnailFromImageAlways,
		kCGImageSourceCreateThumbnailFromImageIfAbsent, kCGImageSourceCreateThumbnailWithTransform};
	const void *values[] = {kCFBooleanFalse, kCFBooleanFalse, kCFBooleanFalse, kCFBooleanFalse, kCFBooleanFalse};
	CFDictionaryRef o = CFDictionaryCreate(NULL, keys, values, 5, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
	size_t i = CGImageSourceGetPrimaryImageIndex(src);
	CGImageRef img = thumb ? CGImageSourceCreateThumbnailAtIndex(src, i, o) : CGImageSourceCreateImageAtIndex(src, i, o);
	release(o);
	return img;
}

static CGColorSpaceModel model_of(CGColorSpaceRef s) { return s ? CGColorSpaceGetModel(s) : kCGColorSpaceModelUnknown; }

// RGB and gray stay in the space of the file. macOS converts all others (CMYK, Lab) to sRGB.
static CGColorSpaceRef values_space(CGImageRef img) {
	CGColorSpaceRef s = CGImageGetColorSpace(img);
	if (model_of(s) == kCGColorSpaceModelIndexed) s = CGColorSpaceGetBaseColorSpace(s);
	CGColorSpaceModel m = model_of(s);
	if (m == kCGColorSpaceModelRGB || m == kCGColorSpaceModelMonochrome) return CGColorSpaceRetain(s);
	return CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
}

static int has(CFStringRef name, CFStringRef part) { return name && CFStringFind(name, part, 0).location != kCFNotFound; }

// Loads the image, or with thumb > 0 the thumbnail in the file when its long edge has at least thumb pixels. Returns 0 when there
// is none, or when macOS cannot decode it.
int32_t ghd_pic_load(uint64_t h, int32_t thumb, PicInfo *o) {
	Pic *p = PIC(h);
	drop_image(p);
	p->img = make_image(p->src, thumb > 0);
	size_t w = p->img ? CGImageGetWidth(p->img) : 0, ht = p->img ? CGImageGetHeight(p->img) : 0;
	if (w == 0 || ht == 0 || w > INT32_MAX / 8 || ht > INT32_MAX / 8 || (thumb > 0 && (w > ht ? w : ht) < (size_t)thumb)) return 0;
	p->data = CGDataProviderCopyData(CGImageGetDataProvider(p->img));
	size_t row = CGImageGetBytesPerRow(p->img), last = (w * CGImageGetBitsPerPixel(p->img) + 7) / 8;
	if (!p->data || last > row || (size_t)CFDataGetLength(p->data) < row * (ht - 1) + last) return 0;
	p->space = values_space(p->img);
	p->icc = CGColorSpaceCopyICCData(p->space);

	CFStringRef name = CGColorSpaceCopyName(p->space);
	*o = (PicInfo){.width = (int32_t)w, .height = (int32_t)ht, .bits = CGImageGetBitsPerComponent(p->img) > 8 ? 16 : 8,
		.icc = p->icc ? (int32_t)CFDataGetLength(p->icc) : 0,
		.primaries = has(name, CFSTR("2100")) || has(name, CFSTR("2020")) ? 9 : has(name, CFSTR("P3")) ? 12 : 2,
		.transfer = CGColorSpaceIsPQBased(p->space) ? 16 : CGColorSpaceIsHLGBased(p->space) ? 18 : has(name, CFSTR("Linear")) ? 8 : 2};
	release(name);
	return 1;
}

void ghd_pic_icc(uint64_t h, uint8_t *dst, size_t n) {
	CFDataRef icc = PIC(h)->icc;
	if (!icc || (size_t)CFDataGetLength(icc) != n) abort();
	memcpy(dst, CFDataGetBytePtr(icc), n);
}

// RGBA of 16 bits into pixel i of dst.
static inline void put(void *dst, int bits, size_t i, const uint16_t v[4]) {
	for (int c = 0; c < 4; c++) {
		if (bits == 16) ((uint16_t *)dst)[i * 4 + c] = v[c];
		else ((uint8_t *)dst)[i * 4 + c] = (uint8_t)(v[c] >> 8);
	}
}

static uint16_t load16(const uint8_t *p, int swap) {
	uint16_t v;
	memcpy(&v, p, 2);
	return swap ? __builtin_bswap16(v) : v;
}

// The two layouts that vImage does not take: gray with an alpha, and three values of 10 bits in 32.
static int read_by_hand(const Pic *p, int bits, void *dst) {
	size_t w = CGImageGetWidth(p->img), h = CGImageGetHeight(p->img), row = CGImageGetBytesPerRow(p->img);
	size_t bpc = CGImageGetBitsPerComponent(p->img), bpp = CGImageGetBitsPerPixel(p->img);
	CGImageAlphaInfo a = CGImageGetAlphaInfo(p->img);
	int first = a == kCGImageAlphaFirst || a == kCGImageAlphaPremultipliedFirst || a == kCGImageAlphaNoneSkipFirst;
	int no_alpha = a == kCGImageAlphaNone || a == kCGImageAlphaNoneSkipFirst || a == kCGImageAlphaNoneSkipLast;
	CGImageByteOrderInfo order = CGImageGetByteOrderInfo(p->img);
	int packed = CGImageGetPixelFormatInfo(p->img) == kCGImagePixelFormatRGB101010;
	if (packed ? bpp != 32 : bpp != bpc * 2 || (bpc != 8 && bpc != 16)) return 0;
	const uint8_t *px = CFDataGetBytePtr(p->data);
	for (size_t y = 0; y < h; y++) {
		for (size_t x = 0; x < w; x++) {
			const uint8_t *at = px + y * row + x * bpp / 8;
			uint16_t v[4] = {0, 0, 0, 65535};
			if (packed) {
				uint32_t t;
				memcpy(&t, at, 4);
				if (order != kCGImageByteOrder32Little) t = __builtin_bswap32(t);
				if (!first) t >>= 2;
				for (int c = 0; c < 3; c++) {
					uint32_t ten = t >> (20 - 10 * c) & 1023;
					v[c] = (uint16_t)(ten << 6 | ten >> 4);
				}
			} else {
				int swap = order != kCGImageByteOrder16Little;
				uint16_t two[2] = {bpc == 16 ? load16(at, swap) : at[0] * 257, bpc == 16 ? load16(at + 2, swap) : at[1] * 257};
				v[0] = v[1] = v[2] = two[first];
				if (!no_alpha) v[3] = two[!first];
			}
			put(dst, bits, y * w + x, v);
		}
	}
	return 1;
}

static int convert(const Pic *p, const vImage_CGImageFormat *to, vImage_Buffer *dst) {
	vImage_CGImageFormat from = {.bitsPerComponent = (uint32_t)CGImageGetBitsPerComponent(p->img),
		.bitsPerPixel = (uint32_t)CGImageGetBitsPerPixel(p->img), .colorSpace = CGImageGetColorSpace(p->img),
		.bitmapInfo = CGImageGetBitmapInfo(p->img), .decode = CGImageGetDecode(p->img), .renderingIntent = CGImageGetRenderingIntent(p->img)};
	vImage_Buffer src = {(void *)(uintptr_t)CFDataGetBytePtr(p->data), dst->height, dst->width, CGImageGetBytesPerRow(p->img)};
	vImageConverterRef c = vImageConverter_CreateWithCGImageFormat(&from, to, NULL, kvImageNoFlags, NULL);
	if (!c) return 0;
	vImage_Error e = vImageConvert_AnyToAny(c, &src, dst, NULL, kvImageNoFlags);
	vImageConverter_Release(c);
	return e == kvImageNoError;
}

// Writes the loaded image as RGBA with bits per value (8 only when PicInfo.bits is 8). n: bytes of dst. Returns 0 on an error.
int32_t ghd_pic_read(uint64_t h, int32_t bits, void *dst, size_t n) {
	const Pic *p = PIC(h);
	if (!p->space || (bits != 16 && bits != 8)) return 0;
	size_t w = CGImageGetWidth(p->img), ht = CGImageGetHeight(p->img);
	if (w * ht * (size_t)bits / 2 != n) abort();
	CGImageAlphaInfo a = CGImageGetAlphaInfo(p->img);
	int gray = model_of(p->space) == kCGColorSpaceModelMonochrome;
	if ((gray && a != kCGImageAlphaNone) || CGImageGetPixelFormatInfo(p->img) == kCGImagePixelFormatRGB101010) return read_by_hand(p, bits, dst);

	// Values that the file stores multiplied with the alpha stay so.
	int multiplied = a == kCGImageAlphaPremultipliedLast || a == kCGImageAlphaPremultipliedFirst;
	CGImageAlphaInfo alpha = gray ? kCGImageAlphaNone : multiplied ? kCGImageAlphaPremultipliedLast : kCGImageAlphaLast;
	vImage_CGImageFormat to = {.bitsPerComponent = (uint32_t)bits, .bitsPerPixel = (uint32_t)bits * (gray ? 1 : 4), .colorSpace = p->space,
		.bitmapInfo = (CGBitmapInfo)alpha | (CGBitmapInfo)(bits == 16 ? kCGBitmapByteOrder16Little : kCGBitmapByteOrderDefault)};
	if (!gray) return convert(p, &to, &(vImage_Buffer){dst, ht, w, w * (size_t)bits / 2});

	// Each gray value goes to R, G and B as it is: a conversion to an RGB space would bend it. Also files with 1, 2 or 4 bits and
	// files where 0 is white.
	vImage_Buffer line = {malloc(w * ht * (size_t)bits / 8), ht, w, w * (size_t)bits / 8};
	int ok = line.data && convert(p, &to, &line);
	for (size_t i = 0; ok && i < w * ht; i++) {
		uint16_t v = bits == 16 ? ((const uint16_t *)line.data)[i] : ((const uint8_t *)line.data)[i] * 257;
		put(dst, bits, i, (const uint16_t[4]){v, v, v, 65535});
	}
	free(line.data);
	return ok;
}
