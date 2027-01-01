// Flat C functions over the ONNX Runtime C API, for ort.blood. The library is opened at
// run time, so the app starts without it.
//
// onnxruntime_c_api.h is the unchanged header of ONNX Runtime 1.22.0 (MIT, see
// ONNXRUNTIME_LICENSE). A newer library keeps the table of this version.
//
// A handle is used by one thread at a time. A function that fails returns 0 or NULL, and
// ghest_ort_error gives the reason.

#include "onnxruntime_c_api.h"

#include <stdio.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

// The SAM decoder has six inputs.
#define MAX_INPUTS 8

typedef struct {
	const OrtApi *api;
	OrtEnv *env;
	OrtSessionOptions *opts;
	OrtAllocator *alloc; // of the library, not released
	const char *version;
	char err[512];
} Runtime;

typedef struct {
	Runtime *rt;
	OrtSession *session;
	size_t input_count, output_count;
	char *inputs[MAX_INPUTS];
	char **outputs;
} Session;

typedef struct {
	Session *s;
	size_t input_count, output_count;
	OrtValue *inputs[MAX_INPUTS];
	OrtValue **outputs;
} Run;

static void *lib_open(const char *path)
{
#ifdef _WIN32
	int n = MultiByteToWideChar(CP_UTF8, 0, path, -1, NULL, 0);
	wchar_t *wide = n > 0 ? malloc((size_t)n * sizeof *wide) : NULL;
	if (!wide) return NULL;
	MultiByteToWideChar(CP_UTF8, 0, path, -1, wide, n);
	void *lib = (void *)LoadLibraryW(wide);
	free(wide);
	return lib;
#else
	return dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif
}

static void lib_close(void *lib)
{
#ifdef _WIN32
	FreeLibrary((HMODULE)lib);
#else
	dlclose(lib);
#endif
}

typedef const OrtApiBase *(ORT_API_CALL *GetBase)(void);

static GetBase lib_base(void *lib)
{
#ifdef _WIN32
	return (GetBase)(void *)GetProcAddress((HMODULE)lib, "OrtGetApiBase");
#else
	return (GetBase)dlsym(lib, "OrtGetApiBase");
#endif
}

static int refuse(Runtime *rt, const char *what, const char *why)
{
	snprintf(rt->err, sizeof rt->err, "onnxruntime %s: %s", what, why);
	return 0;
}

// 1 when st is no error. Else keeps the message and frees the status.
static int check(Runtime *rt, OrtStatus *st, const char *what)
{
	if (!st) return 1;
	refuse(rt, what, rt->api->GetErrorMessage(st));
	rt->api->ReleaseStatus(st);
	return 0;
}

void *ghest_ort_new(void)
{
	return calloc(1, sizeof(Runtime));
}

const char *ghest_ort_error(const Runtime *rt)
{
	return rt->err;
}

const char *ghest_ort_version(const Runtime *rt)
{
	return rt->version ? rt->version : "";
}

static void runtime_clear(Runtime *rt)
{
	if (rt->opts) rt->api->ReleaseSessionOptions(rt->opts);
	if (rt->env) rt->api->ReleaseEnv(rt->env);
	rt->api = NULL;
	rt->env = NULL;
	rt->opts = NULL;
	rt->alloc = NULL;
	rt->version = NULL;
}

// Opens the library file at path (UTF-8) and sets up the runtime from it. No reason is
// kept for a file that is not there or that is not the library.
int32_t ghest_ort_open(Runtime *rt, const char *path)
{
	rt->err[0] = 0;
	void *lib = lib_open(path);
	if (!lib) return 0;
	GetBase get_base = lib_base(lib);
	const OrtApiBase *base = get_base ? get_base() : NULL;
	rt->api = base ? base->GetApi(ORT_API_VERSION) : NULL;
	if (!rt->api) {
		lib_close(lib);
		return 0;
	}
	rt->version = base->GetVersionString();
	// Errors only: the warnings of old model files (initializers listed as inputs) cost
	// about 90 ms each to log on Windows, which made the first face model load take 16 s.
	if (check(rt, rt->api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "ghest", &rt->env), "environment") &&
	    check(rt, rt->api->CreateSessionOptions(&rt->opts), "options") &&
	    check(rt, rt->api->SetSessionGraphOptimizationLevel(rt->opts, ORT_ENABLE_ALL), "options") &&
	    check(rt, rt->api->GetAllocatorWithDefaultOptions(&rt->alloc), "allocator"))
		return 1;
	runtime_clear(rt);
	lib_close(lib);
	return 0;
}

// All sessions must be closed before. The library stays loaded to the end of the process.
void ghest_ort_free(Runtime *rt)
{
	runtime_clear(rt);
	free(rt);
}

void ghest_ort_session_free(Session *s)
{
	const OrtApi *a = s->rt->api;
	for (size_t i = 0; i < MAX_INPUTS; i++)
		if (s->inputs[i]) check(s->rt, a->AllocatorFree(s->rt->alloc, s->inputs[i]), "free");
	for (size_t i = 0; s->outputs && i < s->output_count; i++)
		if (s->outputs[i]) check(s->rt, a->AllocatorFree(s->rt->alloc, s->outputs[i]), "free");
	free(s->outputs);
	if (s->session) a->ReleaseSession(s->session);
	free(s);
}

static int session_open(Session *s, const uint8_t *model, size_t size)
{
	Runtime *rt = s->rt;
	const OrtApi *a = rt->api;
	if (!check(rt, a->CreateSessionFromArray(rt->env, model, size, rt->opts, &s->session), "load")) return 0;
	if (!check(rt, a->SessionGetInputCount(s->session, &s->input_count), "inputs")) return 0;
	if (s->input_count < 1 || s->input_count > MAX_INPUTS) return refuse(rt, "inputs", "count");
	for (size_t i = 0; i < s->input_count; i++)
		if (!check(rt, a->SessionGetInputName(s->session, i, rt->alloc, &s->inputs[i]), "inputs")) return 0;
	if (!check(rt, a->SessionGetOutputCount(s->session, &s->output_count), "outputs")) return 0;
	if (s->output_count < 1) return refuse(rt, "outputs", "count");
	s->outputs = calloc(s->output_count, sizeof *s->outputs);
	if (!s->outputs) return refuse(rt, "outputs", "memory");
	for (size_t i = 0; i < s->output_count; i++)
		if (!check(rt, a->SessionGetOutputName(s->session, i, rt->alloc, &s->outputs[i]), "outputs")) return 0;
	return 1;
}

// Opens a model from the bytes of its ONNX file. The bytes are not kept.
Session *ghest_ort_session(Runtime *rt, const uint8_t *model, size_t size)
{
	rt->err[0] = 0;
	Session *s = calloc(1, sizeof *s);
	if (!s) {
		refuse(rt, "load", "memory");
		return NULL;
	}
	s->rt = rt;
	if (session_open(s, model, size)) return s;
	ghest_ort_session_free(s);
	return NULL;
}

// Name of output i of the model, NULL after the last one.
const char *ghest_ort_output_name(const Session *s, size_t i)
{
	return i < s->output_count ? s->outputs[i] : NULL;
}

// One run of a model: add the inputs in model order, start it, read the outputs.
Run *ghest_ort_run(Session *s)
{
	s->rt->err[0] = 0;
	Run *r = calloc(1, sizeof *r);
	if (!r) refuse(s->rt, "run", "memory");
	else r->s = s;
	return r;
}

void ghest_ort_run_free(Run *r)
{
	const OrtApi *a = r->s->rt->api;
	for (size_t i = 0; i < r->input_count; i++) a->ReleaseValue(r->inputs[i]);
	for (size_t i = 0; r->outputs && i < r->output_count; i++)
		if (r->outputs[i]) a->ReleaseValue(r->outputs[i]);
	free(r->outputs);
	free(r);
}

// Adds the next input: a float tensor. The values are copied.
int32_t ghest_ort_run_input(Run *r, const float *data, size_t count, const int64_t *shape, size_t dims)
{
	Runtime *rt = r->s->rt;
	const OrtApi *a = rt->api;
	if (r->input_count >= r->s->input_count) return refuse(rt, "input", "the model has fewer inputs");
	size_t want = 1;
	for (size_t i = 0; i < dims; i++) {
		if (shape[i] < 1 || (uint64_t)shape[i] > SIZE_MAX / want) return refuse(rt, "input", "shape");
		want *= (size_t)shape[i];
	}
	if (want != count) return refuse(rt, "input", "the shape does not match the values");
	OrtValue *v = NULL;
	if (!check(rt, a->CreateTensorAsOrtValue(rt->alloc, shape, dims, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &v), "input")) return 0;
	r->inputs[r->input_count++] = v;
	void *to = NULL;
	if (!check(rt, a->GetTensorMutableData(v, &to), "input")) return 0;
	memcpy(to, data, count * sizeof *data);
	return 1;
}

// Runs the model for its first outputs, at most the given number of them.
int32_t ghest_ort_run_start(Run *r, size_t outputs)
{
	Session *s = r->s;
	if (r->input_count != s->input_count) return refuse(s->rt, "run", "the model has more inputs");
	if (r->outputs) return refuse(s->rt, "run", "started before");
	r->output_count = outputs < s->output_count ? outputs : s->output_count;
	r->outputs = calloc(r->output_count ? r->output_count : 1, sizeof *r->outputs);
	if (!r->outputs) return refuse(s->rt, "run", "memory");
	return check(s->rt, s->rt->api->Run(s->session, NULL, (const char *const *)s->inputs, (const OrtValue *const *)r->inputs, r->input_count, (const char *const *)s->outputs, r->output_count, r->outputs), "run");
}

// The number of values of output i. -1 when it is not a float tensor of 1 to 4 axes.
int64_t ghest_ort_run_size(Run *r, size_t i)
{
	Runtime *rt = r->s->rt;
	const OrtApi *a = rt->api;
	OrtTensorTypeAndShapeInfo *info = NULL;
	enum ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
	size_t dims = 0, count = 0;
	if (!r->outputs || i >= r->output_count || !r->outputs[i]) {
		refuse(rt, "output", "missing");
		return -1;
	}
	if (!check(rt, a->GetTensorTypeAndShape(r->outputs[i], &info), "output")) return -1;
	int fine = check(rt, a->GetTensorElementType(info, &type), "output") &&
	           (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || refuse(rt, "output", "not a float tensor")) &&
	           check(rt, a->GetDimensionsCount(info, &dims), "output") &&
	           ((dims >= 1 && dims <= 4) || refuse(rt, "output", "shape")) &&
	           check(rt, a->GetTensorShapeElementCount(info, &count), "output");
	a->ReleaseTensorTypeAndShapeInfo(info);
	return fine ? (int64_t)count : -1;
}

// Copies the values of output i to out. count is the size from ghest_ort_run_size.
int32_t ghest_ort_run_read(Run *r, size_t i, float *out, size_t count)
{
	void *from = NULL;
	int64_t size = ghest_ort_run_size(r, i);
	if (size < 0) return 0;
	if ((size_t)size != count) return refuse(r->s->rt, "output", "size");
	if (!check(r->s->rt, r->s->rt->api->GetTensorMutableData(r->outputs[i], &from), "output")) return 0;
	memcpy(out, from, count * sizeof *out);
	return 1;
}
