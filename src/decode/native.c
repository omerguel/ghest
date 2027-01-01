// Flat C API over LibRaw, a few system calls and, on Windows, FFmpeg. It is built with the real headers, so
// no offset into a struct of these libraries is written down on the Blood side. Handles are
// pointers as 64-bit numbers. The structs here have a twin with @repr(C) in native.blood.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <libraw/libraw.h>

#ifdef _WIN32
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/log.h>
#include <libswscale/swscale.h>

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/sysctl.h>
#include <unistd.h>
#endif

#define HANDLE64(p) ((uint64_t)(uintptr_t)(p))

// A NUL terminated copy of a path. The caller frees it.
static char *path_copy(const uint8_t *path, size_t n) {
	char *s = malloc(n + 1);
	if (!s) return NULL;
	memcpy(s, path, n);
	s[n] = 0;
	return s;
}

// ---- Flags of a job. They are here because LibRaw reads them in its progress callback.

typedef struct {
	int32_t canceled, priority;
} Flags;

#define FLAGS(h) ((Flags *)(uintptr_t)(h))

uint64_t ghd_flags_new(int32_t priority) {
	Flags *f = calloc(1, sizeof(Flags));
	if (!f) abort();
	f->priority = priority;
	return HANDLE64(f);
}
void ghd_flags_free(uint64_t f) { free(FLAGS(f)); }
int32_t ghd_flags_canceled(uint64_t f) { return __atomic_load_n(&FLAGS(f)->canceled, __ATOMIC_SEQ_CST); }
void ghd_flags_cancel(uint64_t f) { __atomic_store_n(&FLAGS(f)->canceled, 1, __ATOMIC_SEQ_CST); }
int32_t ghd_flags_priority(uint64_t f) { return __atomic_load_n(&FLAGS(f)->priority, __ATOMIC_SEQ_CST); }
void ghd_flags_set_priority(uint64_t f, int32_t p) { __atomic_store_n(&FLAGS(f)->priority, p, __ATOMIC_SEQ_CST); }

// ---- System

#ifdef _WIN32

void ghd_init(void) {}
static void omp_team(int32_t n) { (void)n; }

// Physical cores (no hyperthreads).
int32_t ghd_cores(void) {
	DWORD size = 0;
	GetLogicalProcessorInformation(NULL, &size);
	SYSTEM_LOGICAL_PROCESSOR_INFORMATION *info = malloc(size ? size : 1);
	int32_t n = 0;
	if (info && GetLogicalProcessorInformation(info, &size)) {
		for (DWORD i = 0; i < size / sizeof(*info); i++) n += info[i].Relationship == RelationProcessorCore;
	}
	free(info);
	return n > 0 ? n : 1;
}

// Not done here: the file cache of the system stays.
void ghd_uncache(const uint8_t *path, size_t n) { (void)path, (void)n; }

#else

static pthread_once_t omp_once = PTHREAD_ONCE_INIT;
static void (*omp_threads)(int);
static void (*kmp_blocktime)(int);
static int omp_env_set; // OMP_NUM_THREADS was given by the user: leave libomp alone

// LibRaw on macOS links Homebrew's LLVM libomp. Ghest parallelizes across files in its decode
// pool; letting every worker spawn a full OpenMP team with a 200 ms spin-wait barrier livelocks
// on Apple Silicon P+E cores when several large RAW files decode concurrently. Keep preview and
// thumbnail workers single-threaded inside LibRaw, and give only one Full decode at a time a
// small team unless OMP_NUM_THREADS is set.
static void omp_find(void) {
	omp_threads = (void (*)(int))dlsym(RTLD_DEFAULT, "omp_set_num_threads");
	kmp_blocktime = (void (*)(int))dlsym(RTLD_DEFAULT, "kmp_set_blocktime");
	if (getenv("OMP_NUM_THREADS")) {
		omp_env_set = 1;
		return;
	}
	setenv("OMP_NUM_THREADS", "1", 0);
	setenv("KMP_BLOCKTIME", "0", 0);
}

// Before other threads run: it sets environment variables.
void ghd_init(void) { pthread_once(&omp_once, omp_find); }

// Threads for the next LibRaw call. OpenMP keeps this number per thread, so set it each time.
static void omp_team(int32_t n) {
	ghd_init();
	if (omp_env_set) return;
	if (omp_threads) omp_threads(n > 1 ? n : 1);
	if (kmp_blocktime) kmp_blocktime(0);
}

int32_t ghd_cores(void) {
	int32_t n = 0;
	size_t size = sizeof(n);
	if (sysctlbyname("hw.physicalcpu", &n, &size, NULL, 0) != 0 || n <= 0) {
		size = sizeof(n);
		if (sysctlbyname("hw.logicalcpu", &n, &size, NULL, 0) != 0) n = 1;
	}
	return n > 1 ? n : 1;
}

// Drops the pages of a file from the file cache. Changed pages are written first.
void ghd_uncache(const uint8_t *path, size_t n) {
	char *s = path_copy(path, n);
	if (!s) return;
	int fd = open(s, O_RDONLY | O_CLOEXEC);
	free(s);
	if (fd < 0) return;
	struct stat st;
	if (fstat(fd, &st) == 0 && st.st_size > 0) {
		void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
		if (p != MAP_FAILED) {
			msync(p, (size_t)st.st_size, MS_SYNC | MS_INVALIDATE);
			munmap(p, (size_t)st.st_size);
		}
	}
	close(fd);
}

#endif

// ---- Files of many 16-bit values. Each call opens the file, so threads share no position.

#ifdef _WIN32

static HANDLE file_open(const uint8_t *path, size_t n, int write) {
	wchar_t name[32768];
	int len = MultiByteToWideChar(CP_UTF8, 0, (const char *)path, (int)n, name, 32767);
	if (len <= 0) return INVALID_HANDLE_VALUE;
	name[len] = 0;
	if (write) return CreateFileW(name, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
	return CreateFileW(name, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
}

// Fills dst from byte `at` of the file. 1: all values are there.
int32_t ghd_file_read(const uint8_t *path, size_t n, uint64_t at, uint16_t *dst, size_t count) {
	HANDLE f = file_open(path, n, 0);
	if (f == INVALID_HANDLE_VALUE) return 0;
	uint8_t *p = (uint8_t *)dst;
	size_t left = count * 2;
	while (left > 0) {
		OVERLAPPED o = {0};
		o.Offset = (DWORD)at;
		o.OffsetHigh = (DWORD)(at >> 32);
		DWORD got = 0;
		if (!ReadFile(f, p, (DWORD)(left < (64u << 20) ? left : (64u << 20)), &got, &o) || got == 0) break;
		p += got, at += got, left -= got;
	}
	CloseHandle(f);
	return left == 0;
}

static int write_all(HANDLE f, const uint8_t *p, size_t left) {
	while (left > 0) {
		DWORD put = 0;
		if (!WriteFile(f, p, (DWORD)(left < (64u << 20) ? left : (64u << 20)), &put, NULL) || put == 0) return 0;
		p += put, left -= put;
	}
	return 1;
}

int32_t ghd_file_write(const uint8_t *path, size_t n, const uint8_t *head, size_t head_len, const uint16_t *src, size_t count) {
	HANDLE f = file_open(path, n, 1);
	if (f == INVALID_HANDLE_VALUE) return 0;
	int ok = write_all(f, head, head_len) && write_all(f, (const uint8_t *)src, count * 2);
	return CloseHandle(f) && ok;
}

uint64_t ghd_disk_free(const uint8_t *path, size_t n) {
	wchar_t name[32768];
	int len = MultiByteToWideChar(CP_UTF8, 0, (const char *)path, (int)n, name, 32767);
	if (len <= 0) return 0;
	name[len] = 0;
	ULARGE_INTEGER left;
	return GetDiskFreeSpaceExW(name, &left, NULL, NULL) ? left.QuadPart : 0;
}

#else

// Fills dst from byte `at` of the file. 1: all values are there.
int32_t ghd_file_read(const uint8_t *path, size_t n, uint64_t at, uint16_t *dst, size_t count) {
	char *s = path_copy(path, n);
	if (!s) return 0;
	int fd = open(s, O_RDONLY | O_CLOEXEC);
	free(s);
	if (fd < 0) return 0;
	uint8_t *p = (uint8_t *)dst;
	size_t left = count * 2;
	while (left > 0) {
		ssize_t got = pread(fd, p, left, (off_t)at);
		if (got <= 0) break;
		p += got, at += (uint64_t)got, left -= (size_t)got;
	}
	close(fd);
	return left == 0;
}

static int write_all(int fd, const uint8_t *p, size_t left) {
	while (left > 0) {
		ssize_t put = write(fd, p, left < (256u << 20) ? left : (256u << 20));
		if (put <= 0) return 0;
		p += put, left -= (size_t)put;
	}
	return 1;
}

// Makes the file from both parts. 1: it is complete.
int32_t ghd_file_write(const uint8_t *path, size_t n, const uint8_t *head, size_t head_len, const uint16_t *src, size_t count) {
	char *s = path_copy(path, n);
	if (!s) return 0;
	int fd = open(s, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
	free(s);
	if (fd < 0) return 0;
	int ok = write_all(fd, head, head_len) && write_all(fd, (const uint8_t *)src, count * 2);
	return close(fd) == 0 && ok;
}

// Bytes that the user can still write on the disk of a folder, 0 = not known.
uint64_t ghd_disk_free(const uint8_t *path, size_t n) {
	char *s = path_copy(path, n);
	if (!s) return 0;
	struct statvfs v;
	int ok = statvfs(s, &v) == 0;
	free(s);
	return ok ? (uint64_t)v.f_bavail * v.f_frsize : 0;
}

#endif

// ---- LibRaw

#define LR(h) ((libraw_data_t *)(uintptr_t)(h))

typedef struct {
	int64_t time; // unix seconds
	int32_t raw_width, raw_height, width, height, left, top;
	int32_t iwidth, iheight; // of the processed image
	int32_t raw_pitch; // bytes
	int32_t flip;
	uint32_t dng_version, is_foveon, filters;
	int32_t colors;
	float iso, shutter, aperture, focal;
	float cam_mul[4], pre_mul[4], rgb_cam[3][4], cam_xyz[4][3];
	float baseline_exposure, adjust_maximum_thr;
	uint32_t black, maximum, cblack[10];
	int32_t as_shot_wb_applied;
	int32_t has_white; // one value of color.white is not 0
	int32_t has_raw; // raw_image is there
	int32_t has_image; // the processed image is there
	uint8_t make[64], model[64], normalized_make[64], lens[128];
} RawInfo;

_Static_assert(sizeof(RawInfo) == 600, "RawInfo of native.blood");

uint64_t ghd_raw_new(void) { return HANDLE64(libraw_init(0)); }
void ghd_raw_close(uint64_t h) { libraw_close(LR(h)); }
void ghd_raw_recycle(uint64_t h) { libraw_recycle(LR(h)); }

// LibRaw keeps the pointer to data until recycle or close, and reads it in open and unpack.
int32_t ghd_raw_open(uint64_t h, const uint8_t *data, size_t n) { return libraw_open_buffer(LR(h), data, n); }

int32_t ghd_raw_open_path(uint64_t h, const uint8_t *path, size_t n) {
	if (n == 0) return LIBRAW_IO_ERROR;
#ifdef _WIN32
	// LibRaw's char path is in the ANSI code page; the wide one takes any name.
	int size = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char *)path, (int)n, NULL, 0);
	wchar_t *wide = size > 0 ? malloc(((size_t)size + 1) * sizeof(wchar_t)) : NULL;
	if (!wide) return LIBRAW_IO_ERROR;
	MultiByteToWideChar(CP_UTF8, 0, (const char *)path, (int)n, wide, size);
	wide[size] = 0;
	int32_t r = libraw_open_wfile(LR(h), wide);
	free(wide);
#else
	char *s = path_copy(path, n);
	if (!s) return LIBRAW_IO_ERROR;
	int32_t r = libraw_open_file(LR(h), s);
	free(s);
#endif
	return r;
}

void ghd_raw_info(uint64_t h, RawInfo *o) {
	const libraw_data_t *lr = LR(h);
	const libraw_colordata_t *c = &lr->color;
	memset(o, 0, sizeof(*o));
	o->time = (int64_t)lr->other.timestamp;
	o->raw_width = lr->sizes.raw_width, o->raw_height = lr->sizes.raw_height;
	o->width = lr->sizes.width, o->height = lr->sizes.height;
	o->left = lr->sizes.left_margin, o->top = lr->sizes.top_margin;
	o->iwidth = lr->sizes.iwidth, o->iheight = lr->sizes.iheight;
	o->raw_pitch = (int32_t)lr->sizes.raw_pitch;
	o->flip = lr->sizes.flip;
	o->dng_version = lr->idata.dng_version, o->is_foveon = lr->idata.is_foveon;
	o->filters = lr->idata.filters, o->colors = lr->idata.colors;
	o->iso = lr->other.iso_speed, o->shutter = lr->other.shutter;
	o->aperture = lr->other.aperture, o->focal = lr->other.focal_len;
	memcpy(o->cam_mul, c->cam_mul, sizeof(o->cam_mul));
	memcpy(o->pre_mul, c->pre_mul, sizeof(o->pre_mul));
	memcpy(o->rgb_cam, c->rgb_cam, sizeof(o->rgb_cam));
	memcpy(o->cam_xyz, c->cam_xyz, sizeof(o->cam_xyz));
	o->baseline_exposure = c->dng_levels.baseline_exposure;
	o->adjust_maximum_thr = lr->params.adjust_maximum_thr;
	o->black = c->black, o->maximum = c->maximum;
	memcpy(o->cblack, c->cblack, sizeof(o->cblack));
	o->as_shot_wb_applied = c->as_shot_wb_applied;
	for (int i = 0; i < 64; i++) o->has_white |= c->white[i / 8][i % 8] != 0;
	o->has_raw = lr->rawdata.raw_image != NULL;
	o->has_image = lr->image != NULL;
	memcpy(o->make, lr->idata.make, sizeof(o->make));
	memcpy(o->model, lr->idata.model, sizeof(o->model));
	memcpy(o->normalized_make, lr->idata.normalized_make, sizeof(o->normalized_make));
	memcpy(o->lens, lr->lens.Lens, sizeof(o->lens));
}

// Name of LibRaw's decoder for the open file. Returns its length, 0 when there is none.
int32_t ghd_raw_decoder(uint64_t h, uint8_t *out, size_t cap) {
	libraw_decoder_info_t info = {0};
	if (libraw_get_decoder_info(LR(h), &info) != LIBRAW_SUCCESS || !info.decoder_name) return 0;
	size_t n = strlen(info.decoder_name);
	if (n > cap) return 0;
	memcpy(out, info.decoder_name, n);
	return (int32_t)n;
}

static int raw_progress(void *flags, enum LibRaw_progress stage, int iteration, int expected) {
	(void)stage, (void)iteration, (void)expected;
	return ghd_flags_canceled(HANDLE64(flags)) ? 1 : 0;
}

int32_t ghd_raw_unpack(uint64_t h, uint64_t flags, int32_t team) {
	omp_team(team);
	libraw_set_progress_handler(LR(h), raw_progress, (void *)(uintptr_t)flags);
	int32_t r = libraw_unpack(LR(h));
	libraw_set_progress_handler(LR(h), NULL, NULL);
	return r;
}

// For our own decoder of Sony tiles. LibRaw stops at a tile without a JPEG header, so with this
// byte of the first one cleared it only allocates the frame and does its bookkeeping.
int32_t ghd_raw_unpack_no_tiles(uint64_t h, uint8_t *file, size_t n, uint64_t at) {
	if (at >= n) return LIBRAW_IO_ERROR;
	omp_team(1);
	uint8_t keep = file[at];
	file[at] = 0;
	int32_t r = libraw_unpack(LR(h));
	file[at] = keep;
	return r;
}

// For our own decoder of Sony rows: with no rows LibRaw only allocates the frame and does its
// bookkeeping.
int32_t ghd_raw_unpack_no_rows(uint64_t h) {
	omp_team(1);
	ushort height = LR(h)->sizes.height;
	LR(h)->sizes.height = 0;
	int32_t r = libraw_unpack(LR(h));
	LR(h)->sizes.height = height;
	return r;
}

// The first n values of the tone curve of the file.
void ghd_raw_curve(uint64_t h, uint16_t *dst, size_t n) {
	if (n > 65536) abort();
	memcpy(dst, LR(h)->color.curve, n * 2);
}

static uint16_t *raw_at(uint64_t h, uint64_t at, size_t n) {
	const libraw_image_sizes_t *s = &LR(h)->sizes;
	uint64_t size = (uint64_t)(s->raw_pitch / 2) * s->raw_height;
	if (!LR(h)->rawdata.raw_image || at > size || n > size - at) abort();
	return LR(h)->rawdata.raw_image + at;
}

// Raw values from and to the frame of LibRaw, at: raw_pitch / 2 * row + column.
void ghd_raw_load(uint64_t h, uint64_t at, uint16_t *dst, size_t n) { memcpy(dst, raw_at(h, at, n), n * 2); }
void ghd_raw_store(uint64_t h, uint64_t at, const uint16_t *src, size_t n) { memcpy(raw_at(h, at, n), src, n * 2); }

// Linear 16 bit without auto brightness and rotation, white balance of the camera. LibRaw keeps
// params across recycle() on an instance, so all of them are set each time: without the reset of
// no_interpolation a CPU decode after a GPU one skips the demosaic and comes out green.
void ghd_raw_params(uint64_t h, int32_t color, int32_t highlight, int32_t half, int32_t no_interpolation) {
	libraw_output_params_t *p = &LR(h)->params;
	p->output_bps = 16;
	p->gamm[0] = 1;
	p->gamm[1] = 1;
	p->no_auto_bright = 1;
	p->output_color = color;
	p->user_qual = 3; // AHD
	p->highlight = highlight;
	p->half_size = half;
	p->use_camera_wb = 1;
	p->use_auto_wb = 0;
	p->user_flip = 0;
	p->no_interpolation = no_interpolation;
}

int32_t ghd_raw_process(uint64_t h, uint64_t flags, int32_t team) {
	omp_team(team);
	libraw_set_progress_handler(LR(h), raw_progress, (void *)(uintptr_t)flags);
	int32_t r = libraw_dcraw_process(LR(h));
	libraw_set_progress_handler(LR(h), NULL, NULL);
	return r;
}

static uint16_t (*image_at(uint64_t h, uint64_t at, size_t n))[4] {
	const libraw_image_sizes_t *s = &LR(h)->sizes;
	uint64_t size = (uint64_t)s->iwidth * s->iheight;
	if (!LR(h)->image || n % 4 || at > size || n / 4 > size - at) abort();
	return LR(h)->image + at;
}

// n / 4 pixels of the processed image from pixel at on, all four values.
void ghd_raw_image(uint64_t h, uint64_t at, uint16_t *dst, size_t n) { memcpy(dst, image_at(h, at, n), n * 2); }

// The same with an alpha of 65535.
void ghd_raw_image_opaque(uint64_t h, uint64_t at, uint16_t *dst, size_t n) {
	const uint16_t(*src)[4] = (const uint16_t(*)[4])image_at(h, at, n);
	for (size_t i = 0; i < n / 4; i++) {
		uint64_t px;
		memcpy(&px, src[i], 8);
		px |= 0xFFFF000000000000u;
		memcpy(dst + i * 4, &px, 8);
	}
}

// ---- FFmpeg. macOS has its own decoders: imageio.c.

#ifdef _WIN32
typedef struct {
	AVFormatContext *fmt;
	AVCodecContext *dec;
	AVFrame *frame;
	AVPacket *pkt;
} Av;

#define AV(h) ((Av *)(uintptr_t)(h))

typedef struct {
	int32_t video, is_default, width, height;
} AvStreamInfo;

typedef struct {
	int64_t id;
	int32_t tiles; // 0: not a tile grid
	int32_t streams, width, height, x, y; // x, y: offset of the image in the grid
} AvGroupInfo;

typedef struct {
	int32_t stream, x, y;
} AvTile;

typedef struct {
	int32_t width, height, primaries, transfer;
	int32_t icc; // bytes of the color profile
} AvFrameInfo;

_Static_assert(sizeof(AvStreamInfo) == 16 && sizeof(AvGroupInfo) == 32 && sizeof(AvTile) == 12 && sizeof(AvFrameInfo) == 20,
	"structs of native.blood");

void ghd_av_close(uint64_t h) {
	Av *a = AV(h);
	av_packet_free(&a->pkt);
	av_frame_free(&a->frame);
	avcodec_free_context(&a->dec);
	avformat_close_input(&a->fmt);
	free(a);
}

// 0 when the file does not open.
uint64_t ghd_av_open(const uint8_t *path, size_t n) {
	av_log_set_level(AV_LOG_QUIET);
	char *s = path_copy(path, n);
	Av *a = calloc(1, sizeof(Av));
	if (!s || !a || avformat_open_input(&a->fmt, s, NULL, NULL) < 0) {
		free(s);
		free(a);
		return 0;
	}
	free(s);
	a->frame = av_frame_alloc();
	a->pkt = av_packet_alloc();
	if (!a->frame || !a->pkt) {
		ghd_av_close(HANDLE64(a));
		return 0;
	}
	return HANDLE64(a);
}

int32_t ghd_av_stream_count(uint64_t h) { return (int32_t)AV(h)->fmt->nb_streams; }

void ghd_av_stream(uint64_t h, int32_t i, AvStreamInfo *o) {
	const AVStream *s = AV(h)->fmt->streams[i];
	o->video = s->codecpar->codec_type == AVMEDIA_TYPE_VIDEO;
	o->is_default = (s->disposition & AV_DISPOSITION_DEFAULT) != 0;
	o->width = s->codecpar->width;
	o->height = s->codecpar->height;
}

int32_t ghd_av_group_count(uint64_t h) { return (int32_t)AV(h)->fmt->nb_stream_groups; }

void ghd_av_group(uint64_t h, int32_t i, AvGroupInfo *o) {
	const AVStreamGroup *g = AV(h)->fmt->stream_groups[i];
	memset(o, 0, sizeof(*o));
	o->id = g->id;
	o->streams = (int32_t)g->nb_streams;
	if (g->type != AV_STREAM_GROUP_PARAMS_TILE_GRID) return;
	const AVStreamGroupTileGrid *t = g->params.tile_grid;
	o->tiles = (int32_t)t->nb_tiles;
	o->width = t->width, o->height = t->height;
	o->x = t->horizontal_offset, o->y = t->vertical_offset;
}

int32_t ghd_av_group_stream(uint64_t h, int32_t group, int32_t i) {
	return AV(h)->fmt->stream_groups[group]->streams[i]->index;
}

void ghd_av_tile(uint64_t h, int32_t group, int32_t i, AvTile *o) {
	const AVStreamGroup *g = AV(h)->fmt->stream_groups[group];
	const AVStreamGroupTileGrid *t = g->params.tile_grid;
	o->stream = g->streams[t->offsets[i].idx]->index;
	o->x = t->offsets[i].horizontal;
	o->y = t->offsets[i].vertical;
}

void ghd_av_keep(uint64_t h, int32_t i, int32_t on) {
	AV(h)->fmt->streams[i]->discard = on ? AVDISCARD_DEFAULT : AVDISCARD_ALL;
}

// Opens the decoder of a stream. Returns 0 when there is none.
int32_t ghd_av_decoder(uint64_t h, int32_t stream, int32_t threads, int32_t fast) {
	Av *a = AV(h);
	const AVCodecParameters *par = a->fmt->streams[stream]->codecpar;
	const AVCodec *codec = avcodec_find_decoder(par->codec_id);
	if (!codec) return 0;
	avcodec_free_context(&a->dec);
	a->dec = avcodec_alloc_context3(codec);
	if (!a->dec) return 0;
	if (avcodec_parameters_to_context(a->dec, par) >= 0) {
		a->dec->thread_count = threads;
		if (threads > 1) a->dec->thread_type = FF_THREAD_FRAME;
		if (fast) a->dec->skip_loop_filter = AVDISCARD_ALL;
		if (avcodec_open2(a->dec, codec, NULL) >= 0) return 1;
	}
	avcodec_free_context(&a->dec);
	return 0;
}

// Reads the next packet and returns its stream, -1 at the end. Then send or drop it.
int32_t ghd_av_read(uint64_t h) { return av_read_frame(AV(h)->fmt, AV(h)->pkt) >= 0 ? AV(h)->pkt->stream_index : -1; }
void ghd_av_send(uint64_t h) {
	avcodec_send_packet(AV(h)->dec, AV(h)->pkt);
	av_packet_unref(AV(h)->pkt);
}
void ghd_av_drop(uint64_t h) { av_packet_unref(AV(h)->pkt); }
void ghd_av_flush(uint64_t h) { avcodec_send_packet(AV(h)->dec, NULL); }

static const AVFrameSideData *frame_icc(const AVFrame *f) {
	for (int i = 0; i < f->nb_side_data; i++) {
		if (f->side_data[i]->type == AV_FRAME_DATA_ICC_PROFILE) return f->side_data[i];
	}
	return NULL;
}

// Takes the next frame of the decoder. Returns 0 when there is none now.
int32_t ghd_av_receive(uint64_t h, AvFrameInfo *o) {
	const AVFrame *f = AV(h)->frame;
	if (avcodec_receive_frame(AV(h)->dec, AV(h)->frame) != 0) return 0;
	const AVFrameSideData *icc = frame_icc(f);
	o->width = f->width, o->height = f->height;
	o->primaries = f->color_primaries, o->transfer = f->color_trc;
	o->icc = icc ? (int32_t)icc->size : 0;
	return 1;
}

void ghd_av_icc(uint64_t h, uint8_t *dst, size_t n) {
	const AVFrameSideData *icc = frame_icc(AV(h)->frame);
	if (!icc || icc->size != n) abort();
	memcpy(dst, icc->data, n);
}

void ghd_av_frame_done(uint64_t h) { av_frame_unref(AV(h)->frame); }

// Converts (part of) the frame to RGBA64LE. The source region starts at the frame's top-left and
// is src_w x src_h; it is scaled to dst_w x dst_h. stride: values from row to row in dst.
int32_t ghd_av_convert(uint64_t h, int32_t src_w, int32_t src_h, uint16_t *dst, size_t n, int32_t dst_w, int32_t dst_h, int32_t stride) {
	const AVFrame *f = AV(h)->frame;
	if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0 || src_w > f->width || src_h > f->height) return 0;
	if (stride < dst_w * 4 || (uint64_t)stride * (uint64_t)(dst_h - 1) + (uint64_t)dst_w * 4 > n) abort();
	int flags = SWS_ACCURATE_RND | SWS_FULL_CHR_H_INT;
	flags |= dst_w < src_w || dst_h < src_h ? SWS_AREA : SWS_BICUBIC;
	struct SwsContext *sws = sws_getContext(src_w, src_h, f->format, dst_w, dst_h, AV_PIX_FMT_RGBA64LE, flags, NULL, NULL, NULL);
	if (!sws) return 0;
	int cs = f->colorspace;
	if (cs == AVCOL_SPC_UNSPECIFIED || cs == AVCOL_SPC_RGB) cs = SWS_CS_DEFAULT;
	sws_setColorspaceDetails(sws, sws_getCoefficients(cs), f->color_range == AVCOL_RANGE_JPEG ? 1 : 0,
		sws_getCoefficients(SWS_CS_DEFAULT), 1, 0, 1 << 16, 1 << 16);
	uint8_t *planes[4] = {(uint8_t *)dst, NULL, NULL, NULL};
	int strides[4] = {stride * 2, 0, 0, 0};
	// One call for the whole frame. Slices of rows lose the last rows: the vertical filter holds
	// them back until another call follows.
	int rows = sws_scale(sws, (const uint8_t *const *)f->data, f->linesize, 0, src_h, planes, strides);
	sws_freeContext(sws);
	return rows > 0;
}
#endif
