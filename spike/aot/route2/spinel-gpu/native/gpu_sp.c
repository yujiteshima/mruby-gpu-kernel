/* gpu_sp.c -- a spike: mruby-gpu-runtime's Vulkan core behind a flat C API
 * that Spinel's ffi_func can bind.
 *
 * Three parts:
 *   1. what shim/mruby.h declares (allocation, raise as longjmp, strings);
 *   2. the profiler's hooks as no-ops (gpu_profile.c builds mruby objects and
 *      is left out);
 *   3. the flat API: scalars, strings and opaque pointers only. A function
 *      that can fail returns -1 or NULL, and gsp_last_error() says why.
 */
#include "gpu_internal.h"
#include <mruby/error.h>
#include <mruby/string.h>
#include <stdio.h>
#include <string.h>

/* ---- 1. the mruby stand-in ---- */

static mrb_state g_mrb;

struct RClass mrb_shim_standard_error = { "StandardError" };
struct RClass mrb_shim_argument_error = { "ArgumentError" };
struct RClass mrb_shim_type_error     = { "TypeError" };
struct RClass mrb_shim_runtime_error  = { "RuntimeError" };

static struct RClass gpu_module = { "GPU" };
static struct RClass gpu_classes[] = {
  { "GPU::Error" }, { "GPU::DeviceError" }, { "GPU::OutOfMemoryError" },
  { "GPU::UnsupportedError" }, { "GPU::CompileError" }, { "GPU::ShapeError" },
};

struct RClass *mrb_module_get(mrb_state *mrb, const char *name) {
  (void)mrb; (void)name;
  return &gpu_module;
}

struct RClass *mrb_class_get_under(mrb_state *mrb, struct RClass *outer, const char *name) {
  (void)mrb; (void)outer;
  for (size_t i = 0; i < sizeof(gpu_classes) / sizeof(gpu_classes[0]); i++) {
    if (strcmp(gpu_classes[i].name + 5, name) == 0) return &gpu_classes[i];
  }
  return &gpu_classes[0];
}

const char *mrb_obj_classname(mrb_state *mrb, mrb_value obj) {
  (void)mrb; (void)obj;
  return "Object";
}

void *mrb_malloc(mrb_state *mrb, size_t size) {
  void *p = malloc(size ? size : 1);
  if (!p) mrb_raise(mrb, &gpu_classes[2], "out of host memory");
  return p;
}
void *mrb_malloc_simple(mrb_state *mrb, size_t size) { (void)mrb; return malloc(size ? size : 1); }
void *mrb_calloc(mrb_state *mrb, size_t n, size_t size) { (void)mrb; return calloc(n ? n : 1, size ? size : 1); }
void *mrb_realloc(mrb_state *mrb, void *p, size_t size) { (void)mrb; return realloc(p, size ? size : 1); }
void  mrb_free(mrb_state *mrb, void *p) { (void)mrb; free(p); }

void mrb_raise(mrb_state *mrb, struct RClass *c, const char *msg) {
  snprintf(mrb->err_class, sizeof(mrb->err_class), "%s", c ? c->name : "StandardError");
  if (msg != mrb->err_message) snprintf(mrb->err_message, sizeof(mrb->err_message), "%s", msg);
  if (mrb->jmp) longjmp(*mrb->jmp, 1);
  fprintf(stderr, "gpu_sp: %s raised outside an entry point: %s\n", mrb->err_class, mrb->err_message);
  abort();
}

/* mruby's own format: %s is a C string, %d an int, %i an mrb_int. */
void mrb_raisef(mrb_state *mrb, struct RClass *c, const char *fmt, ...) {
  char buf[sizeof(mrb->err_message)];
  size_t n = 0;
  va_list ap;
  va_start(ap, fmt);
  for (const char *p = fmt; *p && n + 1 < sizeof(buf); p++) {
    if (*p != '%') { buf[n++] = *p; continue; }
    p++;
    int w = 0;
    switch (*p) {
      case 's': w = snprintf(buf + n, sizeof(buf) - n, "%s", va_arg(ap, const char *)); break;
      case 'd': w = snprintf(buf + n, sizeof(buf) - n, "%d", va_arg(ap, int)); break;
      case 'i': w = snprintf(buf + n, sizeof(buf) - n, "%lld", (long long)va_arg(ap, mrb_int)); break;
      case 'f': w = snprintf(buf + n, sizeof(buf) - n, "%g", va_arg(ap, double)); break;
      case 'c': w = snprintf(buf + n, sizeof(buf) - n, "%c", va_arg(ap, int)); break;
      case '%': buf[n++] = '%'; break;
      default:  w = snprintf(buf + n, sizeof(buf) - n, "%%%c", *p); break;
    }
    if (w > 0) n += (size_t)w < sizeof(buf) - n ? (size_t)w : sizeof(buf) - n - 1;
  }
  va_end(ap);
  buf[n] = '\0';
  mrb_raise(mrb, c, buf);
}

/* Strings and exceptions are small heap blocks. Nothing collects them: a
 * spike leaks the few it makes. */
typedef struct { char *s; } ShimStr;
typedef struct { struct RClass *c; char *msg; } ShimExc;

mrb_value mrb_str_new_cstr(mrb_state *mrb, const char *s) {
  ShimStr *str = mrb_malloc(mrb, sizeof(*str));
  str->s = strdup(s ? s : "");
  return (mrb_value){ str, MRB_TT_STRING };
}

mrb_value mrb_str_cat_cstr(mrb_state *mrb, mrb_value v, const char *s) {
  (void)mrb;
  ShimStr *str = v.p;
  size_t a = strlen(str->s), b = strlen(s);
  str->s = realloc(str->s, a + b + 1);
  memcpy(str->s + a, s, b + 1);
  return v;
}

char *mrb_str_to_cstr(mrb_state *mrb, mrb_value v) {
  (void)mrb;
  return ((ShimStr *)v.p)->s;
}

mrb_value mrb_exc_new_str(mrb_state *mrb, struct RClass *c, mrb_value str) {
  ShimExc *e = mrb_malloc(mrb, sizeof(*e));
  e->c = c;
  e->msg = ((ShimStr *)str.p)->s;
  return (mrb_value){ e, MRB_TT_FALSE };
}

void mrb_exc_raise(mrb_state *mrb, mrb_value exc) {
  ShimExc *e = exc.p;
  mrb_raise(mrb, e->c, e->msg);
}

struct RData *mrb_data_object_alloc(mrb_state *mrb, struct RClass *klass, void *ptr,
                                    const mrb_data_type *type) {
  struct RData *d = mrb_malloc(mrb, sizeof(*d));
  d->type = type; d->data = ptr; d->c = klass;
  return d;
}

mrb_value mrb_obj_value(void *p) { return (mrb_value){ p, MRB_TT_CDATA }; }

/* ---- 2. the profiler, switched off ---- */

int gpu_profiling = 0;
uint64_t gpu_profile_now(void) { return 0; }
void gpu_profile_batch_begin(VkCommandBuffer cmd) { (void)cmd; }
int  gpu_profile_batch_full(void) { return 0; }
void gpu_profile_dispatch(VkCommandBuffer cmd, uint32_t index, const char *label,
                          uint32_t gx, uint32_t gy, uint32_t gz, uint64_t record_start) {
  (void)cmd; (void)index; (void)label; (void)gx; (void)gy; (void)gz; (void)record_start;
}
void gpu_profile_batch_done(GpuFlushReason why, uint64_t start, uint64_t end, int ok) {
  (void)why; (void)start; (void)end; (void)ok;
}
void gpu_profile_transfer(VkDeviceSize bytes, uint64_t start, uint64_t end) {
  (void)bytes; (void)start; (void)end;
}
void gpu_profile_shutdown(void) {}

/* ---- 3. the flat API ---- */

#define GSP_ENTER(failure) \
  jmp_buf gsp_jb; jmp_buf *gsp_prev = g_mrb.jmp; g_mrb.jmp = &gsp_jb; \
  if (setjmp(gsp_jb)) { g_mrb.jmp = gsp_prev; return failure; }
#define GSP_LEAVE() (g_mrb.jmp = gsp_prev)

const char *gsp_last_error(void)       { return g_mrb.err_message; }
const char *gsp_last_error_class(void) { return g_mrb.err_class; }

long gsp_init(void) {
  GSP_ENTER(-1);
  gpu_rt_context_get(&g_mrb);
  GSP_LEAVE();
  return 0;
}

void gsp_shutdown(void) { gpu_shutdown(&g_mrb); }

static gpu_rt_device_info device_info(void) {
  gpu_rt_device_info info;
  gpu_rt_context_info(&g_mrb, gpu_rt_context_get(&g_mrb), &info);
  return info;
}

const char *gsp_device_name(void) {
  GSP_ENTER("");
  gpu_rt_device_info info = device_info();
  GSP_LEAVE();
  return info.name;
}

const char *gsp_backend(void) {
  GSP_ENTER("");
  gpu_rt_device_info info = device_info();
  GSP_LEAVE();
  return info.backend;
}

/* major * 1000000 + minor * 1000 + patch */
long gsp_api_version(void) {
  GSP_ENTER(-1);
  gpu_rt_device_info info = device_info();
  GSP_LEAVE();
  return (long)info.api_major * 1000000 + (long)info.api_minor * 1000 + (long)info.api_patch;
}

/* A float32 buffer of `count` elements, one dimension. */
static long g_alive;
long gsp_buffers_alive(void) { return g_alive; }

void *gsp_buffer_new(long count) {
  GSP_ENTER(NULL);
  if (count < 0) mrb_raise(&g_mrb, E_ARGUMENT_ERROR, "negative size");
  gpu_rt_buffer_desc desc = { .size = (size_t)count * sizeof(float), .usage = GPU_RT_BUFFER_STORAGE };
  gpu_rt_buffer *buf = gpu_rt_buffer_create(&g_mrb, gpu_rt_context_get(&g_mrb), &desc);
  GSP_LEAVE();
  g_alive++;
  return buf;
}

void gsp_buffer_free(void *buf) {
  if (buf) { gpu_rt_buffer_release(&g_mrb, buf); g_alive--; }
}

long gsp_buffer_count(void *buf) { return (long)gpu_rt_buffer_count(&g_mrb, buf); }

/* Spinel's Array<Float> is doubles; the buffer is float32. */
long gsp_buffer_write(void *buf, const double *src, long n) {
  GSP_ENTER(-1);
  if ((size_t)n > gpu_rt_buffer_count(&g_mrb, buf)) mrb_raise(&g_mrb, E_ARGUMENT_ERROR, "too many elements");
  float *p = gpu_rt_buffer_map(&g_mrb, buf);
  for (long i = 0; i < n; i++) p[i] = (float)src[i];
  gpu_rt_buffer_unmap(&g_mrb, buf);
  GSP_LEAVE();
  return 0;
}

long gsp_buffer_read(void *buf, double *dst, long n) {
  GSP_ENTER(-1);
  if ((size_t)n > gpu_rt_buffer_count(&g_mrb, buf)) mrb_raise(&g_mrb, E_ARGUMENT_ERROR, "too many elements");
  const float *p = gpu_rt_buffer_map(&g_mrb, buf);   /* runs the batch first */
  for (long i = 0; i < n; i++) dst[i] = (double)p[i];
  gpu_rt_buffer_unmap(&g_mrb, buf);
  GSP_LEAVE();
  return 0;
}

long gsp_buffer_seq(void *buf, double start, double step) {
  GSP_ENTER(-1);
  size_t n = gpu_rt_buffer_count(&g_mrb, buf);
  float *p = gpu_rt_buffer_map(&g_mrb, buf);
  for (size_t i = 0; i < n; i++) p[i] = (float)(start + step * (double)i);
  gpu_rt_buffer_unmap(&g_mrb, buf);
  GSP_LEAVE();
  return 0;
}

/* A compute pipeline from a SPIR-V file: `storage_buffers` bindings and
 * `push_bytes` of push constants. */
void *gsp_pipeline_from_file(const char *path, long storage_buffers, long push_bytes,
                             const char *label) {
  GSP_ENTER(NULL);
  FILE *f = fopen(path, "rb");
  if (!f) mrb_raisef(&g_mrb, &gpu_classes[4], "cannot read %s", path);
  fseek(f, 0, SEEK_END);
  long size = ftell(f);
  fseek(f, 0, SEEK_SET);
  void *code = malloc(size > 0 ? (size_t)size : 1);
  size_t got = code ? fread(code, 1, (size_t)size, f) : 0;
  fclose(f);
  if (!code || got != (size_t)size) {
    free(code);
    mrb_raisef(&g_mrb, &gpu_classes[4], "cannot read %s", path);
  }
  gpu_rt_layout layout = { .storage_buffers = (uint32_t)storage_buffers,
                           .push_constant_size = (uint32_t)push_bytes };
  gpu_rt_error err;
  gpu_rt_pipeline *pipe = gpu_rt_pipeline_create(&g_mrb, gpu_rt_context_get(&g_mrb),
                                                 code, (size_t)size, &layout, label, &err);
  free(code);
  if (!pipe) {
    mrb_raisef(&g_mrb, gpu_rt_error_class(&g_mrb, err.kind), "%s: %s: %s (VkResult %d)",
               label ? label : "pipeline", err.operation, err.reason, (int)err.vk_result);
  }
  GSP_LEAVE();
  return pipe;
}

void gsp_pipeline_free(void *pipe) { gpu_rt_pipeline_release(&g_mrb, pipe); }

/* Record one dispatch over `nbuf` storage buffers (b0, b1, b2 in binding
 * order) with { uint n; } as push constants, one thread per element in
 * workgroups of 256. */
long gsp_dispatch(void *pipe, void *b0, void *b1, void *b2, long nbuf, long n, const char *label) {
  GSP_ENTER(-1);
  gpu_rt_buffer *bufs[3] = { b0, b1, b2 };
  uint32_t count = (uint32_t)n;
  gpu_rt_dispatch_desc d = {
    .pipeline = pipe,
    .buffers = bufs, .buffer_count = (uint32_t)nbuf,
    .push_constants = &count, .push_constant_size = sizeof(count),
    .groups = { (count + 255) / 256 },
    .label = label,
  };
  gpu_rt_dispatch(&g_mrb, &d);
  GSP_LEAVE();
  return 0;
}

/* ---- 4. what the ahead-of-time spike adds ---- */

/* The table the build step generates (spike/aot/lib/aot.rb, emit_c) defines
 * these two in the program's own native/precompiled.c. A program without one
 * gets these: no kernels. */
__attribute__((weak)) long gpu_aot_count(void) { return 0; }
__attribute__((weak)) const uint32_t *gpu_aot_find(const char *glsl, size_t *size) {
  (void)glsl; (void)size;
  return NULL;
}

long gsp_aot_count(void) { return gpu_aot_count(); }

/* A compute pipeline for a GLSL source whose SPIR-V the build step made.
 * NULL with the class "NotPrecompiled" when the source is not in the table:
 * the caller compiles it then. */
void *gsp_pipeline_precompiled(const char *glsl, long storage_buffers, long push_bytes,
                               const char *label) {
  size_t size = 0;
  /* GPU_AOT_IGNORE=1 leaves the table unused, to time the run-time compile
   * with the same binary. */
  const char *ignore = getenv("GPU_AOT_IGNORE");
  const uint32_t *code = ignore && *ignore ? NULL : gpu_aot_find(glsl, &size);
  if (!code) {
    snprintf(g_mrb.err_class, sizeof(g_mrb.err_class), "NotPrecompiled");
    snprintf(g_mrb.err_message, sizeof(g_mrb.err_message), "not compiled at build time");
    return NULL;
  }
  GSP_ENTER(NULL);
  gpu_rt_layout layout = { .storage_buffers = (uint32_t)storage_buffers,
                           .push_constant_size = (uint32_t)push_bytes };
  gpu_rt_error err;
  gpu_rt_pipeline *pipe = gpu_rt_pipeline_create(&g_mrb, gpu_rt_context_get(&g_mrb),
                                                 code, size, &layout, label, &err);
  if (!pipe) {
    mrb_raisef(&g_mrb, gpu_rt_error_class(&g_mrb, err.kind), "%s: %s: %s (VkResult %d)",
               label ? label : "pipeline", err.operation, err.reason, (int)err.vk_result);
  }
  GSP_LEAVE();
  return pipe;
}

/* One dispatch of a fused kernel, said in steps because the FFI passes no
 * array of pointers: begin, each buffer in binding order (the result last),
 * each word of push constants in order (a float as its bits), dispatch. */
#define GSP_FUSE_BUFFERS 17
#define GSP_FUSE_WORDS 80
static gpu_rt_buffer *fuse_bufs[GSP_FUSE_BUFFERS];
static uint32_t fuse_words[GSP_FUSE_WORDS];
static int fuse_nbuf, fuse_nwords, fuse_overflow;

void gsp_fuse_begin(void) { fuse_nbuf = fuse_nwords = fuse_overflow = 0; }

void gsp_fuse_buffer(void *buf) {
  if (fuse_nbuf < GSP_FUSE_BUFFERS) fuse_bufs[fuse_nbuf++] = buf; else fuse_overflow = 1;
}

void gsp_fuse_word(long word) {
  if (fuse_nwords < GSP_FUSE_WORDS) fuse_words[fuse_nwords++] = (uint32_t)word; else fuse_overflow = 1;
}

void gsp_fuse_float(double value) {
  float f = (float)value;
  uint32_t bits;
  memcpy(&bits, &f, sizeof(bits));
  gsp_fuse_word((long)bits);
}

long gsp_fuse_dispatch(void *pipe, long count, const char *label) {
  GSP_ENTER(-1);
  if (fuse_overflow) mrb_raise(&g_mrb, E_ARGUMENT_ERROR, "too many arrays or push constants");
  gpu_rt_dispatch_desc d = {
    .pipeline = pipe,
    .buffers = fuse_bufs, .buffer_count = (uint32_t)fuse_nbuf,
    .push_constants = fuse_words, .push_constant_size = (uint32_t)fuse_nwords * sizeof(uint32_t),
    .groups = { ((uint32_t)count + 255) / 256 },
    .label = label,
  };
  gpu_rt_dispatch(&g_mrb, &d);
  GSP_LEAVE();
  return 0;
}

/* The buffer's float32 bytes, to a file. */
long gsp_buffer_save(void *buf, const char *path) {
  GSP_ENTER(-1);
  size_t n = gpu_rt_buffer_count(&g_mrb, buf);
  const float *p = gpu_rt_buffer_map(&g_mrb, buf);   /* runs the batch first */
  FILE *f = fopen(path, "wb");
  size_t wrote = f ? fwrite(p, sizeof(float), n, f) : 0;
  if (f) fclose(f);
  gpu_rt_buffer_unmap(&g_mrb, buf);
  if (wrote != n) mrb_raisef(&g_mrb, E_RUNTIME_ERROR, "cannot write %s", path);
  GSP_LEAVE();
  return 0;
}

long gsp_sync(void) {
  GSP_ENTER(-1);
  gpu_rt_sync(&g_mrb, gpu_rt_context_get(&g_mrb));
  GSP_LEAVE();
  return 0;
}

long gsp_pending(void) {
  GSP_ENTER(-1);
  long n = (long)gpu_rt_pending(&g_mrb, gpu_rt_context_get(&g_mrb));
  GSP_LEAVE();
  return n;
}
