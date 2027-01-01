// Flat C API over stb_truetype (outlines) and kb_text_shape (shaping). stb_truetype.h is an
// unchanged copy. kb_text_shape.h is version 2.21 with fixes: search it for "Ghest:".
// Faces and shapers are pointers as 64-bit numbers. The structs here have a twin with @repr(C)
// in native.blood.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"

#define KB_TEXT_SHAPE_IMPLEMENTATION
#define KB_TEXT_SHAPE_STATIC
#define KB_TEXT_SHAPE_NO_CRT
// Some fonts ask for 0 bytes (Apple Symbols), and NULL means that there is no memory.
#define KBTS_MALLOC(data, size) calloc(1, (size) + 1)
#define KBTS_FREE(data, p) free(p)
#include "kb_text_shape.h"

#define STB_TRUETYPE_IMPLEMENTATION
#define STBTT_STATIC
#include "stb_truetype.h"

#pragma clang diagnostic pop

#define HANDLE64(p) ((uint64_t)(uintptr_t)(p))
#define FACE(h) ((Face *)(uintptr_t)(h))
#define SHAPER(h) ((Shaper *)(uintptr_t)(h))

// ---- Faces

// Both libraries read the file in place. kb_text_shape also compares the address of kb.
typedef struct {
	kbts_font kb;
	stbtt_fontinfo info;
	stbtt_vertex *vertices;
	const uint8_t *data;
	size_t size;
} Face;

typedef struct {
	float upem;
	int32_t ascent, descent, line_gap, cap_height; // font units, y up
} Metrics;

// Maps a file for reading. NULL when there is no such file.
static const uint8_t *map_file(const uint8_t *path, size_t n, size_t *size) {
	const uint8_t *data = NULL;
#ifdef _WIN32
	wchar_t name[1024];
	int len = n < 1024 ? MultiByteToWideChar(CP_UTF8, 0, (const char *)path, (int)n, name, 1023) : 0;
	if (len <= 0) return NULL;
	name[len] = 0;
	HANDLE file = CreateFileW(name, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
	if (file == INVALID_HANDLE_VALUE) return NULL;
	LARGE_INTEGER bytes;
	if (GetFileSizeEx(file, &bytes) && bytes.QuadPart > 0 && bytes.QuadPart <= INT32_MAX) {
		HANDLE mapping = CreateFileMappingW(file, NULL, PAGE_READONLY, 0, 0, NULL);
		if (mapping) {
			data = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
			*size = (size_t)bytes.QuadPart;
			CloseHandle(mapping);
		}
	}
	CloseHandle(file);
#else
	char name[1024];
	if (n >= sizeof(name)) return NULL;
	memcpy(name, path, n);
	name[n] = 0;
	int file = open(name, O_RDONLY | O_CLOEXEC);
	if (file < 0) return NULL;
	struct stat st;
	if (fstat(file, &st) == 0 && st.st_size > 0 && st.st_size <= INT32_MAX) {
		void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, file, 0);
		if (p != MAP_FAILED) {
			data = p;
			*size = (size_t)st.st_size;
		}
	}
	close(file);
#endif
	return data;
}

static void unmap_file(const uint8_t *data, size_t size) {
#ifdef _WIN32
	(void)size;
	UnmapViewOfFile(data);
#else
	munmap((void *)data, size);
#endif
}

void ghtext_face_close(uint64_t face) {
	Face *f = FACE(face);
	if (f->vertices) stbtt_FreeShape(&f->info, f->vertices);
	kbts_FreeFont(&f->kb);
	unmap_file(f->data, f->size);
	free(f);
}

// Face index of a font file or collection. 0 when the file is missing or is no font.
uint64_t ghtext_face_open(const uint8_t *path, size_t n, int32_t index, Metrics *out) {
	Face *f = calloc(1, sizeof(Face));
	if (!f) return 0;
	f->data = map_file(path, n, &f->size);
	if (!f->data) {
		free(f);
		return 0;
	}
	int offset = stbtt_GetFontOffsetForIndex(f->data, index);
	if (offset >= 0 && stbtt_InitFont(&f->info, f->data, offset)) {
		f->kb = kbts_FontFromMemory((void *)f->data, (int)f->size, index, NULL, NULL);
		if (kbts_FontIsValid(&f->kb)) {
			kbts_font_info2_2 info = {0};
			info.Base.Size = sizeof(info);
			kbts_GetFontInfo2(&f->kb, &info.Base);
			int ascent, descent, line_gap;
			stbtt_GetFontVMetrics(&f->info, &ascent, &descent, &line_gap);
			*out = (Metrics){1 / stbtt_ScaleForMappingEmToPixels(&f->info, 1), ascent, descent, line_gap, info.CapitalHeight};
			return HANDLE64(f);
		}
	}
	ghtext_face_close(HANDLE64(f));
	return 0;
}

// The outline of a glyph: the number of its vertices, for ghtext_vertices.
int32_t ghtext_outline(uint64_t face, int32_t glyph) {
	Face *f = FACE(face);
	if (f->vertices) stbtt_FreeShape(&f->info, f->vertices);
	f->vertices = NULL;
	return stbtt_GetGlyphShape(&f->info, glyph, &f->vertices);
}

// Copies the first n vertices of the last outline.
void ghtext_vertices(uint64_t face, stbtt_vertex *out, size_t n) { memcpy(out, FACE(face)->vertices, n * sizeof(*out)); }

// ---- Shaping

typedef struct {
	kbts_shape_context *ctx;
	kbts_run run;
} Shaper;

typedef struct {
	uint64_t face; // 0: no font
	int32_t rtl, paragraph_rtl;
} Run;

typedef struct {
	int32_t advance, dx, dy; // font units, y up
	int32_t cluster;         // byte offset of its character in the text
	uint32_t id;
} Glyph;

uint64_t ghtext_shaper_new(void) {
	Shaper *s = calloc(1, sizeof(Shaper));
	if (s) s->ctx = kbts_CreateShapeContext(NULL, NULL);
	if (s && s->ctx) return HANDLE64(s);
	free(s);
	return 0;
}

void ghtext_shaper_free(uint64_t shaper) {
	kbts_DestroyShapeContext(SHAPER(shaper)->ctx);
	free(SHAPER(shaper));
}

// The face that was pushed last is tried first.
void ghtext_shaper_push(uint64_t shaper, uint64_t face) { kbts_ShapePushFont(SHAPER(shaper)->ctx, &FACE(face)->kb); }

// Shapes one line. Read the result with ghtext_next_run and ghtext_next_glyph.
void ghtext_shape(uint64_t shaper, const uint8_t *text, size_t n, int32_t tabular) {
	kbts_shape_context *ctx = SHAPER(shaper)->ctx;
	// UI paragraphs are LTR; RTL runs inside are still reordered.
	kbts_ShapeBegin(ctx, KBTS_DIRECTION_LTR, KBTS_LANGUAGE_DONT_KNOW);
	if (tabular) kbts_ShapePushFeature(ctx, KBTS_FEATURE_TAG_tnum, 1);
	kbts_ShapeUtf8(ctx, (const char *)text, (int)n, KBTS_USER_ID_GENERATION_MODE_SOURCE_INDEX);
	if (tabular) kbts_ShapePopFeature(ctx, KBTS_FEATURE_TAG_tnum);
	kbts_ShapeEnd(ctx);
}

// The runs come in logical order. 0 after the last one.
int32_t ghtext_next_run(uint64_t shaper, Run *out) {
	Shaper *s = SHAPER(shaper);
	if (!kbts_ShapeRun(s->ctx, &s->run)) return 0;
	// kb is the first field of its face.
	*out = (Run){HANDLE64(s->run.Font), s->run.Direction == KBTS_DIRECTION_RTL, s->run.ParagraphDirection == KBTS_DIRECTION_RTL};
	return 1;
}

// The glyphs of the run, in visual order, without control characters. 0 after the last one.
int32_t ghtext_next_glyph(uint64_t shaper, Glyph *out) {
	Shaper *s = SHAPER(shaper);
	kbts_glyph *g;
	while (kbts_GlyphIteratorNext(&s->run.Glyphs, &g)) {
		kbts_shape_codepoint cp = {0};
		if (kbts_ShapeGetShapeCodepoint(s->ctx, g->UserIdOrCodepointIndex, &cp) && (cp.Codepoint < 0x20 || cp.Codepoint == 0x7F)) continue;
		*out = (Glyph){g->AdvanceX, g->OffsetX, g->OffsetY, cp.UserId, g->Id};
		return 1;
	}
	return 0;
}

// ---- Characters as pixels, without shaping

typedef struct {
	int32_t width, height, x, y; // pixels; x, y: from the pen to the top left
} Box;

// Font units.
int32_t ghtext_char_advance(uint64_t face, int32_t c) {
	int advance;
	stbtt_GetCodepointHMetrics(&FACE(face)->info, c, &advance, NULL);
	return advance;
}

// The coverage of a character, for ghtext_take_bitmap. 0 when it has no pixels.
uint64_t ghtext_char_bitmap(uint64_t face, float scale, int32_t c, Box *out) {
	return HANDLE64(stbtt_GetCodepointBitmap(&FACE(face)->info, scale, scale, c, &out->width, &out->height, &out->x, &out->y));
}

// Copies the n bytes of a bitmap and frees it.
void ghtext_take_bitmap(uint64_t bitmap, uint8_t *out, size_t n) {
	memcpy(out, (void *)(uintptr_t)bitmap, n);
	stbtt_FreeBitmap((void *)(uintptr_t)bitmap, NULL);
}
