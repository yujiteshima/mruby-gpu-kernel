/* gpu_kernel_core.c -- the core of mruby-gpu-kernel. See gpu_kernel_core.h.
 *
 * A kernel is one or two input buffers plus one output buffer (the result
 * array, or the per-workgroup partials of a reduction), so its layout is two
 * or three storage buffers and the push constants. A kernel of GPU.fuse has
 * one storage buffer for each array and one for the result, and its push
 * constants carry the element count, the result's shape, the strides of each
 * array that is broadcast, and the scalars (gpu_kernel_fuse.h).
 *
 * The pipelines, the buffers and the dispatches are the runtime's core
 * (gpu_core.h). A dispatch joins the runtime's deferred batch, as the
 * operators of mruby-gpu-narray do: nothing is submitted until a result is
 * read.
 *
 * GLSL is compiled by running glslangValidator rather than by linking
 * glslang, so the link dependency stays libvulkan only, and the compiler is
 * the one that builds mruby-gpu-narray's own shaders. A kernel whose GLSL is
 * in the table of kernels compiled when the program was built
 * (gpu_kernel_aot.h) is not compiled here: its pipeline is made from the
 * table's SPIR-V.
 *
 * With GPU_KERNEL_AOT_ONLY=1 the table is the only source of kernels: all of
 * the run-time compile is left out of this file, and the object refers to
 * nothing that starts a process or makes a file (gpu_kn_aot_only()).
 */

/* This file computes floats on the host (the sum of a reduction's partials,
 * a Float's literal), and both forms must get the same bits on every
 * machine: no contraction into fused multiply-adds, which compilers may do
 * by default where the target has them. */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#include "gpu_kernel_core.h"
#include "gpu_kernel_aot.h"
#include "gpu_kernel_fuse.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(GPU_KERNEL_AOT_ONLY) || !GPU_KERNEL_AOT_ONLY
#include <errno.h>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;
#endif

/* The fuse rule has its own names for the limits, and the core's header has
 * the runtime's: they must agree. */
typedef char kn_fuse_args_agree[GPU_KN_FUSE_MAX_ARGS == GPU_KERNEL_FUSE_MAX_ARGS ? 1 : -1];
typedef char kn_fuse_dims_agree[GPU_KN_FUSE_MAX_DIMS == GPU_KERNEL_FUSE_MAX_DIMS ? 1 : -1];
typedef char kn_core_dims_agree[GPU_KN_FUSE_MAX_DIMS == GPU_CORE_MAX_DIMS ? 1 : -1];
typedef char kn_fuse_words_agree[GPU_KN_FUSE_MAX_WORDS == GPU_KERNEL_FUSE_MAX_WORDS ? 1 : -1];

struct gpu_kernel {
  gpu_core_pipeline *pipeline;
  int inputs;        /* input arrays: >= 1, or storage buffers for GPU::RawKernel */
  int outputs;       /* output arrays: >= 1 (1 for reduce, 0 for GPU::RawKernel) */
  int reduce;        /* GPU_KN_REDUCE_NONE for element-wise, else how partials combine */
  int has_axis;      /* 1 for an axis reduction (dispatched via gpu_kn_call_ex) */
  int64_t axis;      /* axis (negative counts from the last dimension) when has_axis == 1 */
  int words;         /* 32-bit words of push constants: 1, 7 with shape, 3/9 for axis reduce, or fuse/raw */
  int fused;         /* compiled for GPU.fuse: dispatched by gpu_kn_fuse_call* */
  int raw;           /* compiled for GPU::RawKernel: dispatched by gpu_kn_raw_call() */
  int shape;         /* the block reads index(d): the push constants carry the shape */
  int ndim;          /* the arrays' dimensions when the block reads neighbours, 0 for any */
  int precompiled;   /* its SPIR-V came from the table, not from glslangValidator */
  long in_dtype_inline[2];  /* inline storage when inputs <= 2 */
  long *in_dtypes;          /* heap storage when inputs > 2 (not for GPU.fuse / GPU::RawKernel) */
  long out_dtype_inline;    /* inline storage when outputs <= 1 */
  long *out_dtypes;         /* heap storage when outputs > 1 */
};

static long kn_in_dtype(const gpu_kernel *k, int i) {
  return k->in_dtypes ? k->in_dtypes[i] : k->in_dtype_inline[i];
}

static long kn_out_dtype(const gpu_kernel *k, int i) {
  return k->out_dtypes ? k->out_dtypes[i] : k->out_dtype_inline;
}

/* Push constants of a kernel whose block reads index(d): n, then s0, s1, e1,
 * s2, e2, e3 (GPU::Kernel.coordinates in mrblib/gpu_kernel.rb).
 * Axis reductions carry (m, len, inner), plus the same 6 shape words when
 * the block reads index(d). */
#define KN_SHAPE_WORDS 7
#define KN_AXIS_WORDS 3
#define KN_AXIS_SHAPE_WORDS 9

/* UInt8 and UInt16 are packed into 32-bit words, and one thread writes one
 * whole word: this many elements. */
static uint32_t elements_per_thread(long dtype) {
  return dtype == GPU_CORE_DTYPE_UINT8 ? 4 : dtype == GPU_CORE_DTYPE_UINT16 ? 2 : 1;
}

static int buf_is_complex(const gpu_core_buffer *buf) {
  return buf && (gpu_core_buffer_tag(buf) & GPU_KN_TAG_COMPLEX) != 0;
}

long gpu_kn_buffer_dtype(const gpu_core_buffer *buf) {
  if (!buf) return GPU_CORE_DTYPE_FLOAT32;
  return buf_is_complex(buf) ? GPU_KN_DTYPE_COMPLEX64 : gpu_core_buffer_dtype(buf);
}

static size_t kn_dtype_size(long dtype) {
  return dtype == GPU_KN_DTYPE_COMPLEX64 ? 2 * sizeof(float) : gpu_core_dtype_size(dtype);
}

/* Logical shape and element count of `buf`. A complex array of shape S is a
 * float32 buffer of shape S + [2] with GPU_KN_TAG_COMPLEX set; callers see S
 * and half the physical float32 count. */
static long buf_logical_shape(const gpu_core_buffer *buf, uint32_t *out_ndim,
                              uint32_t out_shape[GPU_CORE_MAX_DIMS], size_t *out_count) {
  const long pndim = gpu_core_buffer_ndim(buf);
  if (buf_is_complex(buf)) {
    if (gpu_core_buffer_dtype(buf) != GPU_CORE_DTYPE_FLOAT32 ||
        pndim < 2 || pndim > GPU_CORE_MAX_DIMS ||
        gpu_core_buffer_dim(buf, pndim - 1) != 2) {
      return gpu_core_fail(GPU_CORE_SHAPE, "malformed complex buffer");
    }
    const uint32_t ndim = (uint32_t)(pndim - 1);
    if (out_shape) {
      for (uint32_t d = 0; d < GPU_CORE_MAX_DIMS; d++) {
        out_shape[d] = d < ndim ? (uint32_t)gpu_core_buffer_dim(buf, (long)d) : 0;
      }
    }
    if (out_ndim) *out_ndim = ndim;
    if (out_count) *out_count = gpu_core_buffer_count(buf) / 2;
    return 0;
  }
  const uint32_t ndim = (uint32_t)pndim;
  if (out_shape) {
    for (uint32_t d = 0; d < GPU_CORE_MAX_DIMS; d++) {
      out_shape[d] = d < ndim ? (uint32_t)gpu_core_buffer_dim(buf, (long)d) : 0;
    }
  }
  if (out_ndim) *out_ndim = ndim;
  if (out_count) *out_count = gpu_core_buffer_count(buf);
  return 0;
}

static gpu_core_buffer *create_output_buffer(long dtype, uint32_t ndim,
                                             const uint32_t shape[GPU_CORE_MAX_DIMS]) {
  if (dtype == GPU_KN_DTYPE_COMPLEX64) {
    if (ndim < 1 || ndim >= GPU_CORE_MAX_DIMS) {
      gpu_core_fail(GPU_CORE_SHAPE,
        "a complex array has 1 to %d dimensions, got %u",
        GPU_CORE_MAX_DIMS - 1, (unsigned)ndim);
      return NULL;
    }
    uint32_t cs[GPU_CORE_MAX_DIMS] = { 0, 0, 0, 0 };
    for (uint32_t d = 0; d < ndim; d++) cs[d] = shape[d];
    cs[ndim] = 2;
    gpu_core_buffer *buf = gpu_core_buffer_create(0, GPU_CORE_BUFFER_STORAGE,
                                                  GPU_CORE_DTYPE_FLOAT32,
                                                  ndim + 1, cs[0], cs[1], cs[2], cs[3]);
    if (buf) gpu_core_buffer_set_tag(buf, gpu_core_buffer_tag(buf) | GPU_KN_TAG_COMPLEX);
    return buf;
  }
  return gpu_core_buffer_create(0, GPU_CORE_BUFFER_STORAGE, dtype,
                                ndim, shape[0], shape[1], shape[2], shape[3]);
}

static uint32_t max_elements_per_thread(const gpu_kernel *k) {
  uint32_t per = 1;
  for (int i = 0; i < k->outputs; i++) {
    uint32_t p = elements_per_thread(kn_out_dtype(k, i));
    if (p > per) per = p;
  }
  return per;
}

int64_t gpu_kn_max_storage_buffers(void) {
  if (gpu_core_start() != 0) return -1;
  return gpu_core_max_storage_buffers();
}

/* ---- Versions ---- */

long gpu_kn_api_version(void) {
  return GPU_KN_API_VERSION;
}

long gpu_kn_check_core(void) {
  const long have = gpu_core_api_version();
  const long major = have >> 16, minor = have & 0xffff;
  const int ok = major == GPU_CORE_API_VERSION_MAJOR &&
                 (major == 0 ? minor == GPU_CORE_API_VERSION_MINOR
                             : minor >= GPU_CORE_API_VERSION_MINOR);
  if (ok) return 0;
  const int runtime_is_older = GPU_CORE_API_VERSION_MAJOR > major ||
    (GPU_CORE_API_VERSION_MAJOR == major && GPU_CORE_API_VERSION_MINOR > minor);
  return gpu_core_fail(GPU_CORE_RUNTIME,
    "mruby-gpu-kernel was built with the core API %d.%d of mruby-gpu-runtime "
    "(its copy of gpu_core.h), but the runtime provides %ld.%ld. %s",
    GPU_CORE_API_VERSION_MAJOR, GPU_CORE_API_VERSION_MINOR, major, minor,
    runtime_is_older ? "Update mruby-gpu-runtime."
                     : "Update mruby-gpu-kernel, or build with an older mruby-gpu-runtime.");
}

/* ---- The messages of a failed compile ----
 *
 * The output of glslangValidator, which a compile error carries, can be
 * longer than the last-error record holds. The whole message is kept here,
 * and the record has its beginning (gpu_kn_compile_message()). */

static char *compile_message = NULL;

/* A growing C string. A failure to grow keeps what fits: a message is
 * still reported, if shorter. */
typedef struct {
  char *text;
  size_t length, room;
} kn_text;

static void text_add_len(kn_text *t, const char *s, size_t n) {
  if (n == 0) return;
  if (t->length + n + 1 > t->room) {
    size_t room = t->room ? t->room : 256;
    while (room < t->length + n + 1) {
      if (room > SIZE_MAX / 2) { room = t->length + n + 1; break; }
      room *= 2;
    }
    char *grown = (char *)realloc(t->text, room);
    if (!grown) {
      if (t->room == 0) return;
      n = t->room - t->length - 1;
      if (n == 0) return;
    } else {
      t->text = grown;
      t->room = room;
    }
  }
  memcpy(t->text + t->length, s, n);
  t->length += n;
  t->text[t->length] = '\0';
}

static void text_add(kn_text *t, const char *s) {
  text_add_len(t, s, strlen(s));
}

/* Record a failure of a compile whose message is `text`, and keep the whole
 * of it. Takes the text over. */
static void compile_fail_text(long kind, kn_text *text) {
  free(compile_message);
  compile_message = text->text;   /* NULL when nothing could be kept */
  gpu_core_fail(kind, "%s", compile_message ? compile_message : "");
}

static void compile_failf(long kind, const char *format, ...) GPU_CORE_PRINTF(2, 3);
static void compile_failf(long kind, const char *format, ...) {
  char message[GPU_CORE_MESSAGE_SIZE];
  va_list ap;
  va_start(ap, format);
  if (vsnprintf(message, sizeof(message), format, ap) < 0) message[0] = '\0';
  va_end(ap);
  kn_text text = { NULL, 0, 0 };
  text_add(&text, message);
  compile_fail_text(kind, &text);
}

/* A failure the runtime's core recorded: its message is the whole one. */
static void compile_keep_record(void) {
  kn_text text = { NULL, 0, 0 };
  text_add(&text, gpu_core_last_error_message());
  free(compile_message);
  compile_message = text.text;
}

const char *gpu_kn_compile_message(void) {
  return compile_message ? compile_message : "";
}

/* ---- GLSL to SPIR-V ---- */

#if !defined(GPU_KERNEL_AOT_ONLY) || !GPU_KERNEL_AOT_ONLY

static uint8_t *read_file(const char *path, size_t *size) {
  FILE *f = fopen(path, "rb");
  if (!f) return NULL;
  fseek(f, 0, SEEK_END);
  long len = ftell(f);
  fseek(f, 0, SEEK_SET);
  if (len < 0) { fclose(f); return NULL; }
  uint8_t *buf = (uint8_t *)malloc((size_t)len + 1);
  if (buf) {
    size_t got = fread(buf, 1, (size_t)len, f);
    buf[got] = '\0';
    if (size) *size = got;
  }
  fclose(f);
  return buf;
}

static char *make_temp_path(const char *tmpdir, unsigned long id, const char *ext) {
  int need = snprintf(NULL, 0, "%s/mruby-gpu-kernel-%ld-%lu.%s",
                      tmpdir, (long)getpid(), id, ext);
  if (need < 0) return NULL;
  char *path = (char *)malloc((size_t)need + 1);
  if (!path) return NULL;
  snprintf(path, (size_t)need + 1, "%s/mruby-gpu-kernel-%ld-%lu.%s",
           tmpdir, (long)getpid(), id, ext);
  return path;
}

static int is_exec_error(int err) {
  return err == ENOENT || err == EACCES || err == EPERM || err == ENOEXEC ||
         err == ENOTDIR || err == ELOOP || err == ENAMETOOLONG || err == EISDIR;
}

static void add_cannot_run_message(kn_text *msg, const char *src, size_t src_len,
                                   const char *glslang, const char *detail) {
  char what[160];
  text_add(msg, "this kernel (");
  text_add(msg, gpu_kernel_aot_describe(src, src_len, what, sizeof(what)));
  text_add(msg, ") was not compiled when the program was built, and the GLSL "
                "compiler could not be run now (");
  text_add(msg, glslang);
  text_add(msg, "): install glslang (glslangValidator on PATH), name the compiler "
                "with GLSLANG=, or compile the kernel when the program is built "
                "(GPU_KERNEL_PRECOMPILE; see the README)");
  if (detail && *detail) {
    text_add(msg, "\n");
    text_add(msg, detail);
  }
}

/* Run glslangValidator directly (no shell) with stdout and stderr merged into
 * `log`. Returns:
 *   0: exited with status 0
 *   1: could not be run (*err is the exec/spawn errno, or 0 for status 126/127)
 *   2: ran and failed (non-zero exit status or terminated by a signal)
 *   3: pipe/spawn/wait error (*err is errno) */
static int run_glslang(const char *glslang, char *comp_path, char *spv_path,
                       kn_text *log, int *err, int *status) {
  int pipefd[2];
  if (pipe(pipefd) != 0) {
    *err = errno;
    return 3;
  }
  int flags = fcntl(pipefd[0], F_GETFD);
  if (flags < 0 || fcntl(pipefd[0], F_SETFD, flags | FD_CLOEXEC) != 0) {
    *err = errno;
    close(pipefd[0]);
    close(pipefd[1]);
    return 3;
  }

  posix_spawn_file_actions_t actions;
  int rc = posix_spawn_file_actions_init(&actions);
  if (rc != 0) {
    *err = rc;
    close(pipefd[0]);
    close(pipefd[1]);
    return 3;
  }
  rc = posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDOUT_FILENO);
  if (rc == 0) rc = posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDERR_FILENO);
  if (rc == 0 && pipefd[1] != STDOUT_FILENO && pipefd[1] != STDERR_FILENO) {
    rc = posix_spawn_file_actions_addclose(&actions, pipefd[1]);
  }
  if (rc != 0) {
    *err = rc;
    posix_spawn_file_actions_destroy(&actions);
    close(pipefd[0]);
    close(pipefd[1]);
    return 3;
  }

  char *argv[] = { (char *)glslang, (char *)"-V", comp_path, (char *)"-o", spv_path, NULL };
  pid_t pid;
  rc = posix_spawnp(&pid, glslang, &actions, NULL, argv, environ);
  posix_spawn_file_actions_destroy(&actions);
  close(pipefd[1]);
  if (rc != 0) {
    close(pipefd[0]);
    *err = rc;
    return is_exec_error(rc) ? 1 : 3;
  }

  char buf[4096];
  for (;;) {
    ssize_t got = read(pipefd[0], buf, sizeof(buf));
    if (got > 0) {
      text_add_len(log, buf, (size_t)got);
    } else if (got == 0) {
      break;
    } else if (errno != EINTR) {
      break;
    }
  }
  close(pipefd[0]);

  pid_t wp;
  do {
    wp = waitpid(pid, status, 0);
  } while (wp == -1 && errno == EINTR);
  if (wp == -1) {
    *err = errno;
    return 3;
  }
  if (WIFEXITED(*status) && WEXITSTATUS(*status) == 0) return 0;
  if (WIFEXITED(*status) && (WEXITSTATUS(*status) == 126 || WEXITSTATUS(*status) == 127)) {
    *err = 0;
    return 1;
  }
  return 2;
}

/* GLSL source -> SPIR-V, by glslangValidator: the words, which the caller
 * frees, or NULL with GPU_CORE_COMPILE recorded, whose message is
 * glslangValidator's own output, so that a bad block reads like a Ruby
 * error rather than a silent failure. */
static uint8_t *glsl_to_spirv(const char *src, size_t src_len, size_t *size) {
  const char *tmpdir = getenv("TMPDIR");
  if (!tmpdir || !*tmpdir) tmpdir = "/tmp";

  static unsigned long seq = 0;
  unsigned long id = seq++;
  char *comp_path = make_temp_path(tmpdir, id, "comp");
  char *spv_path = make_temp_path(tmpdir, id, "spv");
  if (!comp_path || !spv_path) {
    free(comp_path);
    free(spv_path);
    compile_failf(GPU_CORE_NO_MEMORY, "out of host memory for temporary compiler paths");
    return NULL;
  }

  FILE *f = fopen(comp_path, "wb");
  if (!f) {
    kn_text text = { NULL, 0, 0 };
    text_add(&text, "cannot write ");
    text_add(&text, comp_path);
    free(comp_path);
    free(spv_path);
    compile_fail_text(GPU_CORE_COMPILE, &text);
    return NULL;
  }
  fwrite(src, 1, src_len, f);
  fclose(f);

  const char *glslang = getenv("GLSLANG");
  if (!glslang || !*glslang) glslang = "glslangValidator";

  kn_text log = { NULL, 0, 0 };
  int err = 0;
  int status = 0;
  int rc = run_glslang(glslang, comp_path, spv_path, &log, &err, &status);

  if (rc != 0) {
    kn_text msg = { NULL, 0, 0 };
    if (rc == 1) {
      /* Without this the message would be only "No such file or directory". */
      add_cannot_run_message(&msg, src, src_len, glslang,
                             err ? strerror(err) : log.text);
    } else if (rc == 3) {
      text_add(&msg, "failed to run ");
      text_add(&msg, glslang);
      text_add(&msg, ": ");
      text_add(&msg, strerror(err));
      if (log.text && *log.text) {
        text_add(&msg, "\n");
        text_add(&msg, log.text);
      }
    } else if (WIFSIGNALED(status)) {
      if (log.text && *log.text) {
        text_add(&msg, log.text);
        text_add(&msg, "\n");
      }
      char sigmsg[64];
      snprintf(sigmsg, sizeof(sigmsg), "glslangValidator terminated by signal %d",
               WTERMSIG(status));
      text_add(&msg, sigmsg);
    } else if (log.text && *log.text) {
      msg = log;
      log.text = NULL;
      log.length = log.room = 0;
    } else {
      text_add(&msg, "glslangValidator failed (is it on PATH? override with GLSLANG=)");
    }
    free(log.text);
    remove(comp_path);
    remove(spv_path);
    free(comp_path);
    free(spv_path);
    compile_fail_text(GPU_CORE_COMPILE, &msg);
    return NULL;
  }

  free(log.text);
  uint8_t *spv = read_file(spv_path, size);
  remove(comp_path);
  remove(spv_path);
  free(comp_path);
  free(spv_path);
  if (!spv) {
    compile_failf(GPU_CORE_COMPILE,
      "glslangValidator reported success but its SPIR-V output could not be read");
  }
  return spv;
}

#else

/* Record why a kernel that did not come from the table is not made: a build
 * with GPU_KERNEL_AOT_ONLY=1 has nothing to compile it with, in any mode. What
 * the message says to do depends on why the table did not give it. */
#define KN_NO_COMPILE_NOW \
  "and this build cannot compile it now: it was made with GPU_KERNEL_AOT_ONLY=1, without the " \
  "run-time GLSL compile (glslangValidator). "

static void fail_without_compiler(const char *src, size_t src_len, gpu_kernel_aot_mode mode,
                                  int damaged) {
  const unsigned long kernels = (unsigned long)gpu_kernel_aot_table_size;
  char what[160];
  gpu_kernel_aot_describe(src, src_len, what, sizeof(what));
  if (mode == GPU_KERNEL_AOT_OFF) {
    compile_failf(GPU_CORE_COMPILE,
      "this kernel (%s) was not looked up among the %lu compiled when the program was built, "
      "because GPU_KERNEL_AOT=off does not use them, " KN_NO_COMPILE_NOW
      "Set the mode to auto, warn or strict", what, kernels);
  } else if (damaged) {
    compile_failf(GPU_CORE_COMPILE,
      "this kernel (%s) was compiled when the program was built, but the table that holds it is "
      "damaged, " KN_NO_COMPILE_NOW
      "Make the table again, and build the program with it", what);
  } else {
    compile_failf(GPU_CORE_COMPILE,
      "this kernel (%s) is not among the %lu compiled when the program was built, "
      KN_NO_COMPILE_NOW "Precompile the kernel into the table (GPU_KERNEL_PRECOMPILE or "
      "GPU_KERNEL_TABLE; see the README)", what, kernels);
  }
}

#endif

/* ---- Kernels ---- */

/* The kind a pipeline that failed is reported as, so that the binding
 * raises the class that the runtime names for it: GPU::CompileError like
 * any other bad block, unless the failure is about memory, the device or a
 * missing feature. */
static long pipeline_failure_kind(long kind) {
  switch (kind) {
    case GPU_CORE_DEVICE:
    case GPU_CORE_OUT_OF_MEMORY:
    case GPU_CORE_UNSUPPORTED:
    case GPU_CORE_COMPILE:
    case GPU_CORE_SHAPE:
      return kind;
    default:
      return GPU_CORE_ERROR;
  }
}

enum { KN_KIND_NORMAL = 0, KN_KIND_FUSED, KN_KIND_RAW };

/* ---- Dynamic dtype staging lists for gpu_kn_compile_ex / _fused_ex ---- */

static long *stage_in_dtypes = NULL;
static size_t stage_in_count = 0, stage_in_cap = 0;
static long *stage_out_dtypes = NULL;
static size_t stage_out_count = 0, stage_out_cap = 0;

void gpu_kn_dtypes_reset(void) {
  stage_in_count = 0;
  stage_out_count = 0;
}

static long push_dtype(long **list, size_t *count, size_t *cap, int64_t dtype, const char *what) {
  if (dtype < 0 || dtype >= GPU_KN_DTYPE_COUNT) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "%s: unknown dtype code %lld", what, (long long)dtype);
  }
  if (*count == *cap) {
    if (*cap > SIZE_MAX / 2 / sizeof(**list)) {
      return gpu_core_fail(GPU_CORE_NO_MEMORY, "out of host memory for kernel dtypes");
    }
    size_t next = *cap ? *cap * 2 : 16;
    long *grown = (long *)realloc(*list, next * sizeof(**list));
    if (!grown) {
      return gpu_core_fail(GPU_CORE_NO_MEMORY, "out of host memory for kernel dtypes");
    }
    *list = grown;
    *cap = next;
  }
  (*list)[(*count)++] = (long)dtype;
  return 0;
}

long gpu_kn_dtypes_add_in(int64_t dtype) {
  return push_dtype(&stage_in_dtypes, &stage_in_count, &stage_in_cap, dtype, "gpu_kn_dtypes_add_in");
}

long gpu_kn_dtypes_add_out(int64_t dtype) {
  return push_dtype(&stage_out_dtypes, &stage_out_count, &stage_out_cap, dtype, "gpu_kn_dtypes_add_out");
}

/* GLSL source -> a kernel whose layout is `inputs` + `outputs` storage buffers
 * (with `outputs` == 0 for a raw kernel) and `words` 32-bit words of push
 * constants.
 *
 * The SPIR-V is the table's when the source is in the table of kernels that
 * were compiled when the program was built; otherwise the source is
 * compiled here, by glslangValidator. What a miss does besides is
 * GPU_KERNEL_AOT's to say (gpu_kn_aot_mode()): nothing, a line on stderr, or
 * an error in place of the compile. In a build with GPU_KERNEL_AOT_ONLY=1 a
 * miss is that error in every mode. */
static gpu_kernel *compile_kernel_full(const char *src, size_t src_len, int inputs, int outputs,
                                       int reduce, int words, int kind, const long *in_dtypes,
                                       const long *out_dtypes, int shape) {
  if (kind != KN_KIND_RAW) {
    if (outputs < 1) {
      compile_failf(GPU_CORE_ARGUMENT, "a kernel must have at least 1 output, got %d", outputs);
      return NULL;
    }
    if (reduce != GPU_KN_REDUCE_NONE && outputs != 1) {
      compile_failf(GPU_CORE_ARGUMENT,
        "reduce: supports a single output expression, got %d", outputs);
      return NULL;
    }
    if (in_dtypes) {
      for (int i = 0; i < inputs; i++) {
        if (in_dtypes[i] < 0 || in_dtypes[i] >= GPU_KN_DTYPE_COUNT) {
          compile_failf(GPU_CORE_ARGUMENT, "unknown input dtype code %ld for input %d",
                        in_dtypes[i], i + 1);
          return NULL;
        }
      }
    }
    if (out_dtypes) {
      for (int i = 0; i < outputs; i++) {
        if (out_dtypes[i] < 0 || out_dtypes[i] >= GPU_KN_DTYPE_COUNT) {
          compile_failf(GPU_CORE_ARGUMENT, "unknown output dtype code %ld for output %d",
                        out_dtypes[i], i + 1);
          return NULL;
        }
      }
    }
  }
  if (gpu_core_start() != 0) {
    compile_keep_record();
    return NULL;
  }

  const uint64_t total_bufs = (uint64_t)inputs + (uint64_t)outputs;
  const int64_t max_storage = gpu_core_max_storage_buffers();
  if (total_bufs > (uint64_t)max_storage || total_bufs > UINT32_MAX) {
    if (kind == KN_KIND_RAW) {
      compile_failf(GPU_CORE_ARGUMENT,
        "a raw kernel takes 1 to %lld storage buffers on this device, got %d",
        (long long)max_storage, inputs);
    } else {
      compile_failf(GPU_CORE_ARGUMENT,
        "%s: %d %s and %d output(s) are %llu storage buffers, "
        "and this device binds %lld in one shader",
        kind == KN_KIND_FUSED ? "GPU.fuse" : "GPU.kernel",
        inputs,
        kind == KN_KIND_FUSED ? "array(s)" : "input(s)",
        outputs,
        (unsigned long long)total_bufs,
        (long long)max_storage);
    }
    return NULL;
  }
  const int64_t max_push = gpu_core_max_push_constant_size();
  const uint64_t push_bytes = (uint64_t)words * sizeof(uint32_t);
  if (push_bytes > (uint64_t)max_push || push_bytes > UINT32_MAX) {
    compile_failf(GPU_CORE_ARGUMENT,
      "%s: this kernel needs %llu bytes of push constants, and this device has %lld",
      kind == KN_KIND_RAW ? "GPU::RawKernel"
      : kind == KN_KIND_FUSED ? "GPU.fuse" : "GPU.kernel",
      (unsigned long long)push_bytes, (long long)max_push);
    return NULL;
  }

  size_t spv_size = 0;
  int damaged = 0;
  const uint8_t *spv = (const uint8_t *)gpu_kernel_aot_find(src, src_len, &spv_size, &damaged);
  uint8_t *compiled = NULL;
  if (!spv) {
    gpu_kernel_aot_mode mode = gpu_kernel_aot_get_mode();
    char what[160];
    if (damaged) {
      /* Said in every mode: the table is not what the build step wrote. The
       * kernel is then one that is not in the table. */
      fprintf(stderr, "mruby-gpu-kernel: the table has this kernel (%s), but what it holds for "
                      "it is not SPIR-V; the table is damaged, and the kernel is not taken "
                      "from it\n",
              gpu_kernel_aot_describe(src, src_len, what, sizeof(what)));
    }
#if !defined(GPU_KERNEL_AOT_ONLY) || !GPU_KERNEL_AOT_ONLY
    if (mode == GPU_KERNEL_AOT_STRICT) {
      compile_failf(GPU_CORE_COMPILE,
        "this kernel (%s) is not among the %lu compiled when the program was built, "
        "and GPU_KERNEL_AOT=strict does not compile it now",
        gpu_kernel_aot_describe(src, src_len, what, sizeof(what)),
        (unsigned long)gpu_kernel_aot_table_size);
      return NULL;
    }
    if (mode == GPU_KERNEL_AOT_WARN) {
      fprintf(stderr, "mruby-gpu-kernel: compiling a kernel now (%s): it is not among the %lu "
                      "compiled when the program was built\n",
              gpu_kernel_aot_describe(src, src_len, what, sizeof(what)),
              (unsigned long)gpu_kernel_aot_table_size);
    }
    spv = compiled = glsl_to_spirv(src, src_len, &spv_size);
    if (!spv) return NULL;
#else
    if (mode == GPU_KERNEL_AOT_WARN && !damaged) {   /* a damaged one has its line, above */
      fprintf(stderr, "mruby-gpu-kernel: refusing a kernel (%s): it is not among the %lu "
                      "compiled when the program was built, and GPU_KERNEL_AOT_ONLY=1 left the "
                      "run-time compile out of this build\n",
              gpu_kernel_aot_describe(src, src_len, what, sizeof(what)),
              (unsigned long)gpu_kernel_aot_table_size);
    }
    fail_without_compiler(src, src_len, mode, damaged);
    return NULL;
#endif
  }

  const uint32_t storage_buffers = (uint32_t)total_bufs;
  const char *label = (kind == KN_KIND_RAW) ? "raw"
                    : (kind == KN_KIND_FUSED) ? "fuse" : "kernel";
  gpu_core_pipeline *pipeline = gpu_core_pipeline_create(spv, spv_size, storage_buffers,
                                                         (uint32_t)push_bytes, 0,
                                                         label);
  int precompiled = compiled == NULL;
  free(compiled);
  if (!pipeline) {
    /* A layout the device does not take, and a host with no memory for the
     * handle, are reported as the runtime reports them. Otherwise the
     * message says that the GLSL itself compiled. The operation and the
     * reason are static strings, so they outlive the record. */
    const long err_kind = gpu_core_last_error_kind();
    if (err_kind == GPU_CORE_ARGUMENT || err_kind == GPU_CORE_NO_MEMORY) {
      compile_keep_record();
      return NULL;
    }
    const char *operation = gpu_core_last_error_operation();
    const char *reason = gpu_core_last_error_reason();
    char msg[320];
    snprintf(msg, sizeof(msg),
      "%s but the compute pipeline could not be created: "
      "%s failed: %s (VkResult %d)",
      precompiled ? "the SPIR-V was made when the program was built" : "SPIR-V compiled",
      operation ? operation : "(null)", reason ? reason : "(null)",
      (int)gpu_core_last_error_vk_result());
    compile_failf(pipeline_failure_kind(err_kind), "%s", msg);
    return NULL;
  }

  gpu_kernel *k = (gpu_kernel *)calloc(1, sizeof(*k));
  if (!k) {
    gpu_core_pipeline_release(pipeline);
    compile_failf(GPU_CORE_NO_MEMORY, "out of host memory for a kernel");
    return NULL;
  }
  k->pipeline = pipeline;
  k->inputs = inputs;
  k->outputs = outputs;
  k->reduce = reduce;
  k->words = words;
  k->fused = (kind == KN_KIND_FUSED);
  k->raw = (kind == KN_KIND_RAW);
  k->shape = shape;
  k->precompiled = precompiled;

  if (in_dtypes && kind == KN_KIND_NORMAL) {
    if (inputs <= 2) {
      for (int i = 0; i < inputs; i++) k->in_dtype_inline[i] = in_dtypes[i];
    } else {
      k->in_dtypes = (long *)malloc((size_t)inputs * sizeof(long));
      if (!k->in_dtypes) {
        gpu_kn_release(k);
        compile_failf(GPU_CORE_NO_MEMORY, "out of host memory for a kernel");
        return NULL;
      }
      memcpy(k->in_dtypes, in_dtypes, (size_t)inputs * sizeof(long));
    }
  }
  if (out_dtypes && kind != KN_KIND_RAW) {
    if (outputs == 1) {
      k->out_dtype_inline = out_dtypes[0];
    } else {
      k->out_dtypes = (long *)malloc((size_t)outputs * sizeof(long));
      if (!k->out_dtypes) {
        gpu_kn_release(k);
        compile_failf(GPU_CORE_NO_MEMORY, "out of host memory for a kernel");
        return NULL;
      }
      memcpy(k->out_dtypes, out_dtypes, (size_t)outputs * sizeof(long));
    }
  }
  return k;
}

gpu_kernel *gpu_kn_compile(const char *glsl, size_t glsl_size, int64_t inputs, int64_t reduce,
                           int64_t in_dtypes, int64_t out_dtype, int64_t shape) {
  if (inputs != 1 && inputs != 2) {
    compile_failf(GPU_CORE_ARGUMENT, "a kernel takes 1 or 2 inputs, got %lld", (long long)inputs);
    return NULL;
  }
  if (reduce < GPU_KN_REDUCE_NONE || reduce > GPU_KN_REDUCE_MAX) {
    compile_failf(GPU_CORE_ARGUMENT, "unknown reduction code %lld", (long long)reduce);
    return NULL;
  }
  if (!glsl) {
    compile_failf(GPU_CORE_ARGUMENT, "gpu_kn_compile: no GLSL");
    return NULL;
  }
  if (in_dtypes < 0 || in_dtypes > 15 || out_dtype < 0 || out_dtype >= GPU_CORE_DTYPE_COUNT) {
    compile_failf(GPU_CORE_ARGUMENT, "unknown dtype codes %lld and %lld",
                  (long long)in_dtypes, (long long)out_dtype);
    return NULL;
  }
  long in_d[2] = { (long)(in_dtypes & 3), (long)((in_dtypes >> 2) & 3) };
  long out_d[1] = { (long)out_dtype };
  return compile_kernel_full(glsl, glsl_size, (int)inputs, 1, (int)reduce,
                             shape ? KN_SHAPE_WORDS : 1, KN_KIND_NORMAL, in_d, out_d,
                             shape ? 1 : 0);
}

static gpu_kernel *compile_staged_normal(const char *func, const char *glsl, size_t glsl_size,
                                         int64_t reduce, int has_axis, int64_t axis,
                                         int64_t shape) {
  const size_t n_in = stage_in_count;
  const size_t n_out = stage_out_count;
  long stack_in[16], stack_out[16];
  long *in_d = stack_in, *out_d = stack_out;
  long *heap_in = NULL, *heap_out = NULL;
  gpu_kernel *k = NULL;

  if (n_in > 16 && n_in <= INT32_MAX) {
    heap_in = (long *)malloc(n_in * sizeof(long));
    if (!heap_in) {
      gpu_kn_dtypes_reset();
      compile_failf(GPU_CORE_NO_MEMORY, "out of host memory for kernel dtypes");
      return NULL;
    }
    in_d = heap_in;
  }
  if (n_out > 16 && n_out <= INT32_MAX) {
    heap_out = (long *)malloc(n_out * sizeof(long));
    if (!heap_out) {
      free(heap_in);
      gpu_kn_dtypes_reset();
      compile_failf(GPU_CORE_NO_MEMORY, "out of host memory for kernel dtypes");
      return NULL;
    }
    out_d = heap_out;
  }
  if (n_in > 0 && n_in <= INT32_MAX) memcpy(in_d, stage_in_dtypes, n_in * sizeof(long));
  if (n_out > 0 && n_out <= INT32_MAX) memcpy(out_d, stage_out_dtypes, n_out * sizeof(long));
  gpu_kn_dtypes_reset();

  if (!glsl) {
    compile_failf(GPU_CORE_ARGUMENT, "%s: no GLSL", func);
    goto out;
  }
  if (n_in < 1 || n_in > INT32_MAX) {
    compile_failf(GPU_CORE_ARGUMENT, "a kernel takes at least 1 input, got %zu", n_in);
    goto out;
  }
  if (n_out < 1 || n_out > INT32_MAX) {
    compile_failf(GPU_CORE_ARGUMENT, "a kernel must have at least 1 output, got %zu", n_out);
    goto out;
  }
  if (has_axis) {
    if (reduce < GPU_KN_REDUCE_SUM || reduce > GPU_KN_REDUCE_MAX) {
      compile_failf(GPU_CORE_ARGUMENT, "axis: requires reduce: :sum, :min or :max");
      goto out;
    }
    if (n_out != 1) {
      compile_failf(GPU_CORE_ARGUMENT, "reduce: supports a single output expression, got %zu", n_out);
      goto out;
    }
    if (out_d[0] != GPU_CORE_DTYPE_FLOAT32) {
      compile_failf(GPU_CORE_ARGUMENT,
        "axis reduction output must be float32 (got dtype code %ld)", out_d[0]);
      goto out;
    }
  } else if (reduce < GPU_KN_REDUCE_NONE || reduce > GPU_KN_REDUCE_MAX) {
    compile_failf(GPU_CORE_ARGUMENT, "unknown reduction code %lld", (long long)reduce);
    goto out;
  }
  const int words = has_axis ? (shape ? KN_AXIS_SHAPE_WORDS : KN_AXIS_WORDS)
                             : (shape ? KN_SHAPE_WORDS : 1);
  k = compile_kernel_full(glsl, glsl_size, (int)n_in, (int)n_out, (int)reduce,
                          words, KN_KIND_NORMAL, in_d, out_d, shape ? 1 : 0);
  if (k && has_axis) {
    k->has_axis = 1;
    k->axis = axis;
  }
out:
  free(heap_in);
  free(heap_out);
  return k;
}

gpu_kernel *gpu_kn_compile_ex(const char *glsl, size_t glsl_size, int64_t reduce, int64_t shape) {
  return compile_staged_normal("gpu_kn_compile_ex", glsl, glsl_size, reduce, 0, 0, shape);
}

gpu_kernel *gpu_kn_compile_axis_ex(const char *glsl, size_t glsl_size, int64_t reduce,
                                   int64_t axis, int64_t shape) {
  return compile_staged_normal("gpu_kn_compile_axis_ex", glsl, glsl_size, reduce, 1, axis, shape);
}

gpu_kernel *gpu_kn_compile_fused(const char *glsl, size_t glsl_size, int64_t arrays,
                                 int64_t words, int64_t out_dtype) {
  if (arrays < 1 || arrays > GPU_KN_FUSE_MAX_ARGS || words < 1 || words > GPU_KN_FUSE_MAX_WORDS) {
    compile_failf(GPU_CORE_ARGUMENT,
      "a fused kernel takes 1 to %d arrays and 1 to %d words of push constants, got %lld and %lld",
      GPU_KN_FUSE_MAX_ARGS, GPU_KN_FUSE_MAX_WORDS, (long long)arrays, (long long)words);
    return NULL;
  }
  if (!glsl) {
    compile_failf(GPU_CORE_ARGUMENT, "gpu_kn_compile_fused: no GLSL");
    return NULL;
  }
  long out_d[1] = { (long)out_dtype };
  return compile_kernel_full(glsl, glsl_size, (int)arrays, 1, GPU_KN_REDUCE_NONE, (int)words,
                             KN_KIND_FUSED, NULL, out_d, 0);
}

gpu_kernel *gpu_kn_compile_fused_ex(const char *glsl, size_t glsl_size, int64_t arrays,
                                    int64_t words) {
  const size_t n_out = stage_out_count;
  long stack_out[16];
  long *out_d = stack_out;
  long *heap_out = NULL;
  gpu_kernel *k = NULL;

  if (n_out > 16 && n_out <= INT32_MAX) {
    heap_out = (long *)malloc(n_out * sizeof(long));
    if (!heap_out) {
      gpu_kn_dtypes_reset();
      compile_failf(GPU_CORE_NO_MEMORY, "out of host memory for kernel dtypes");
      return NULL;
    }
    out_d = heap_out;
  }
  if (n_out > 0 && n_out <= INT32_MAX) memcpy(out_d, stage_out_dtypes, n_out * sizeof(long));
  gpu_kn_dtypes_reset();

  if (arrays < 1 || arrays > GPU_KN_FUSE_MAX_ARGS || words < 1 || words > GPU_KN_FUSE_MAX_WORDS) {
    compile_failf(GPU_CORE_ARGUMENT,
      "a fused kernel takes 1 to %d arrays and 1 to %d words of push constants, got %lld and %lld",
      GPU_KN_FUSE_MAX_ARGS, GPU_KN_FUSE_MAX_WORDS, (long long)arrays, (long long)words);
    goto out;
  }
  if (!glsl) {
    compile_failf(GPU_CORE_ARGUMENT, "gpu_kn_compile_fused_ex: no GLSL");
    goto out;
  }
  if (n_out < 1 || n_out > INT32_MAX) {
    compile_failf(GPU_CORE_ARGUMENT, "a fused kernel must have at least 1 output, got %zu", n_out);
    goto out;
  }
  k = compile_kernel_full(glsl, glsl_size, (int)arrays, (int)n_out, GPU_KN_REDUCE_NONE, (int)words,
                          KN_KIND_FUSED, NULL, out_d, 0);
out:
  free(heap_out);
  return k;
}

gpu_kernel *gpu_kn_compile_raw(const char *glsl, size_t glsl_size, int64_t buffers,
                               int64_t push_constant_size) {
  if (!glsl) {
    compile_failf(GPU_CORE_ARGUMENT, "gpu_kn_compile_raw: no GLSL");
    return NULL;
  }
  if (buffers < 1) {
    compile_failf(GPU_CORE_ARGUMENT,
      "a raw kernel takes at least 1 storage buffer, got %lld", (long long)buffers);
    return NULL;
  }
  if (push_constant_size < 0 || push_constant_size % 4 != 0) {
    compile_failf(GPU_CORE_ARGUMENT,
      "push_constants must be a non-negative multiple of 4 bytes, got %lld",
      (long long)push_constant_size);
    return NULL;
  }
  if (gpu_core_start() != 0) {
    compile_keep_record();
    return NULL;
  }
  const int64_t max_storage = gpu_core_max_storage_buffers();
  if (buffers > max_storage || buffers > INT32_MAX) {
    compile_failf(GPU_CORE_ARGUMENT,
      "a raw kernel takes 1 to %lld storage buffers on this device, got %lld",
      (long long)max_storage, (long long)buffers);
    return NULL;
  }
  const int64_t max_push = gpu_core_max_push_constant_size();
  if (push_constant_size > max_push || push_constant_size > INT32_MAX) {
    compile_failf(GPU_CORE_ARGUMENT,
      "a raw kernel takes at most %lld bytes of push constants on this device, got %lld",
      (long long)max_push, (long long)push_constant_size);
    return NULL;
  }
  return compile_kernel_full(glsl, glsl_size, (int)buffers, 0, GPU_KN_REDUCE_NONE,
                             (int)(push_constant_size / 4), KN_KIND_RAW, NULL, NULL, 0);
}

void gpu_kn_release(gpu_kernel *k) {
  if (!k) return;
  /* Safe at any time: the runtime keeps the pipeline until the dispatches
   * that are still only recorded have run. */
  gpu_core_pipeline_release(k->pipeline);
  free(k->in_dtypes);
  free(k->out_dtypes);
  free(k);
}

long gpu_kn_inputs(const gpu_kernel *k)      { return k ? k->inputs : 0; }
long gpu_kn_outputs(const gpu_kernel *k)     { return k ? k->outputs : 0; }
long gpu_kn_reduce(const gpu_kernel *k)      { return k ? k->reduce : 0; }
long gpu_kn_has_axis(const gpu_kernel *k)    { return k ? k->has_axis : 0; }
int64_t gpu_kn_axis(const gpu_kernel *k)     { return k && k->has_axis ? k->axis : 0; }
long gpu_kn_ndim(const gpu_kernel *k)        { return k ? k->ndim : 0; }
long gpu_kn_fused(const gpu_kernel *k)       { return k ? k->fused : 0; }
long gpu_kn_raw(const gpu_kernel *k)         { return k ? k->raw : 0; }
long gpu_kn_out_dtype(const gpu_kernel *k)   { return gpu_kn_out_dtype_at(k, 0); }
long gpu_kn_out_dtype_at(const gpu_kernel *k, long i) {
  return k && !k->raw && i >= 0 && i < k->outputs ? kn_out_dtype(k, (int)i) : 0;
}
long gpu_kn_words(const gpu_kernel *k)       { return k ? k->words : 0; }
long gpu_kn_push_constant_size(const gpu_kernel *k) {
  return k ? (long)((size_t)k->words * sizeof(uint32_t)) : 0;
}
long gpu_kn_precompiled(const gpu_kernel *k) { return k ? k->precompiled : 0; }

long gpu_kn_in_dtype(const gpu_kernel *k, long i) {
  return k && !k->fused && !k->raw && i >= 0 && i < k->inputs ? kn_in_dtype(k, (int)i) : 0;
}

long gpu_kn_set_ndim(gpu_kernel *k, int64_t ndim) {
  if (!k || k->fused || k->raw || ndim < 0 || ndim > GPU_CORE_MAX_DIMS) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "gpu_kn_set_ndim: takes a kernel of GPU.kernel and 0 to %d dimensions, got %lld",
      GPU_CORE_MAX_DIMS, (long long)ndim);
  }
  k->ndim = (int)ndim;
  return 0;
}

/* ---- GPU::Kernel#call ---- */

long gpu_kn_check_call(const gpu_kernel *k, int64_t argc) {
  if (!k) return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_check_call: no kernel");
  if (k->fused) {
    return gpu_core_fail(GPU_CORE_TYPE,
      "this kernel was compiled for GPU.fuse; call the object GPU.fuse returned");
  }
  if (k->raw) {
    return gpu_core_fail(GPU_CORE_TYPE,
      "this kernel was compiled for GPU::RawKernel; call that object");
  }
  if (argc != k->inputs) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "this kernel takes %d array(s) (its block has that many parameters), got %lld",
      k->inputs, (long long)argc);
  }
  return 0;
}

/* The arrays of a call, as the kernel takes them: `b` for a kernel of two
 * inputs only. */
static long check_inputs(const char *function, const gpu_kernel *k, const gpu_core_buffer *a,
                         const gpu_core_buffer *b) {
  if (!k) return gpu_core_fail(GPU_CORE_ARGUMENT, "%s: no kernel", function);
  if (k->inputs > 2) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "%s: this kernel takes %d arrays (use gpu_kn_call_ex)", function, k->inputs);
  }
  if (!a || (k->inputs == 2 && !b)) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "%s: this kernel takes %d array(s)", function,
                         k->inputs);
  }
  return 0;
}

/* A buffer's logical shape, as "[2, 3]". */
#define KN_SHAPE_TEXT 64
static const char *shape_text(char out[KN_SHAPE_TEXT], const gpu_core_buffer *buf) {
  uint32_t ndim = 0;
  uint32_t shape[GPU_CORE_MAX_DIMS];
  if (buf_logical_shape(buf, &ndim, shape, NULL) != 0) {
    ndim = (uint32_t)gpu_core_buffer_ndim(buf);
    for (uint32_t d = 0; d < GPU_CORE_MAX_DIMS; d++) {
      shape[d] = d < ndim ? (uint32_t)gpu_core_buffer_dim(buf, (long)d) : 0;
    }
  }
  size_t used = 0;
  out[used++] = '[';
  for (uint32_t d = 0; d < ndim && d < GPU_CORE_MAX_DIMS; d++) {
    used += (size_t)snprintf(out + used, KN_SHAPE_TEXT - used, d ? ", %u" : "%u",
                             (unsigned)shape[d]);
  }
  snprintf(out + used, KN_SHAPE_TEXT - used, "]");
  return out;
}

static long check_arrays_list(const gpu_kernel *k, gpu_core_buffer *const *bufs, int argc) {
  if (!k) return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_call_check_arrays: no kernel");
  if (argc != k->inputs) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "gpu_kn_call_check_arrays: this kernel takes %d array(s), got %d", k->inputs, argc);
  }
  for (int i = 0; i < argc; i++) {
    if (!bufs[i]) {
      return gpu_core_fail(GPU_CORE_ARGUMENT,
        "gpu_kn_call_check_arrays: missing buffer for argument %d", i + 1);
    }
  }
  /* All input arrays must share one logical shape: [2, 3] with [3, 2] is an
   * error although the element counts agree. Broadcasting is GPU.fuse's. */
  const gpu_core_buffer *a = bufs[0];
  uint32_t an = 0;
  uint32_t as[GPU_CORE_MAX_DIMS];
  if (buf_logical_shape(a, &an, as, NULL) != 0) return -1;
  for (int i = 1; i < argc; i++) {
    const gpu_core_buffer *b = bufs[i];
    uint32_t bn = 0;
    uint32_t bs[GPU_CORE_MAX_DIMS];
    if (buf_logical_shape(b, &bn, bs, NULL) != 0) return -1;
    int same = an == bn;
    for (uint32_t d = 0; d < an && same; d++) same = as[d] == bs[d];
    if (!same) {
      char sa[KN_SHAPE_TEXT], sb[KN_SHAPE_TEXT];
      return gpu_core_fail(GPU_CORE_SHAPE,
        "shape mismatch: %s vs %s (map2 and GPU.kernel need one shape; GPU.fuse broadcasts)",
        shape_text(sa, a), shape_text(sb, b));
    }
  }
  if (k->ndim != 0 && an != (uint32_t)k->ndim) {
    char sa[KN_SHAPE_TEXT];
    return gpu_core_fail(GPU_CORE_SHAPE,
      "this kernel's block names a neighbour in %d dimension%s (one offset for each), "
      "and an array of shape %s has %u",
      k->ndim, k->ndim == 1 ? "" : "s", shape_text(sa, a), (unsigned)an);
  }
  /* A kernel reads its inputs as the dtypes it was compiled for. For other
   * arrays the binding asks GPU::Kernel#variant for the block compiled
   * again. */
  for (int i = 0; i < argc; i++) {
    if (gpu_kn_buffer_dtype(bufs[i]) != kn_in_dtype(k, i)) return 1;
  }
  return 0;
}

long gpu_kn_check_arrays(const gpu_kernel *k, const gpu_core_buffer *a, const gpu_core_buffer *b) {
  if (check_inputs("gpu_kn_check_arrays", k, a, b) != 0) return -1;
  gpu_core_buffer *bufs[2] = { (gpu_core_buffer *)a, k->inputs == 2 ? (gpu_core_buffer *)b : NULL };
  return check_arrays_list(k, bufs, k->inputs);
}

long gpu_kn_check_variant(const gpu_kernel *k, int64_t inputs, const gpu_core_buffer *a,
                          const gpu_core_buffer *b) {
  if (!k || !a || (inputs == 2 && !b) || inputs < 1 || inputs > 2 || k->fused || k->raw ||
      k->has_axis || k->inputs != inputs || k->outputs != 1 ||
      gpu_kn_buffer_dtype(a) != kn_in_dtype(k, 0) ||
      (inputs == 2 && gpu_kn_buffer_dtype(b) != kn_in_dtype(k, 1))) {
    return gpu_core_fail(GPU_CORE_RUNTIME, "GPU::Kernel#variant returned a kernel for other arrays");
  }
  return 0;
}

/* Fill the 6 shape push-constant words (s0, s1, e1, s2, e2, e3) from `buf`'s
 * logical shape, padded on the right with 1 to GPU_CORE_MAX_DIMS dimensions. */
static void fill_shape_words(const gpu_core_buffer *buf, uint32_t out_words[6]) {
  uint32_t ndim = 0;
  uint32_t s[GPU_CORE_MAX_DIMS];
  if (buf_logical_shape(buf, &ndim, s, NULL) != 0) {
    ndim = (uint32_t)gpu_core_buffer_ndim(buf);
    for (uint32_t d = 0; d < GPU_CORE_MAX_DIMS; d++) {
      s[d] = d < ndim ? (uint32_t)gpu_core_buffer_dim(buf, (long)d) : 0;
    }
  }
  uint32_t e[GPU_CORE_MAX_DIMS];
  for (uint32_t d = 0; d < GPU_CORE_MAX_DIMS; d++) {
    e[d] = d < ndim ? s[d] : 1;
  }
  out_words[5] = e[3];                 /* e3 */
  out_words[4] = e[2];                 /* e2 */
  out_words[3] = e[3];                 /* s2 */
  out_words[2] = e[1];                 /* e1 */
  out_words[1] = e[2] * e[3];          /* s1 */
  out_words[0] = e[1] * e[2] * e[3];   /* s0 */
}

static long check_input_bytes(const gpu_kernel *k, gpu_core_buffer *const *in, uint32_t n) {
  for (int i = 0; i < k->inputs; i++) {
    size_t need = (size_t)n * kn_dtype_size(kn_in_dtype(k, i));
    if (gpu_core_buffer_size(in[i]) < need) {
      return gpu_core_fail(GPU_CORE_SHAPE, "argument %d holds %lld bytes and the kernel reads %lld",
                           i + 1, (long long)gpu_core_buffer_size(in[i]), (long long)need);
    }
  }
  return 0;
}

/* What the shader relies on, whatever was checked before: every input
 * holds the n elements it reads, as the dtype the kernel reads it as. An
 * array of one shape and a narrower dtype is shorter in bytes, and reading
 * it as the wider one would run past its end. Then the push constants, and
 * the device. */
static long prepare_call_n(const gpu_kernel *k, gpu_core_buffer *const *in, uint32_t n,
                           uint32_t pc[KN_SHAPE_WORDS]) {
  if (check_input_bytes(k, in, n) != 0) return -1;
  if (gpu_core_start() != 0) return -1;

  memset(pc, 0, KN_SHAPE_WORDS * sizeof(uint32_t));
  pc[0] = n;
  if (k->shape) fill_shape_words(in[0], &pc[1]);
  return 0;
}

/* ---- Result buffer list for multi-output calls ---- */

static gpu_core_buffer **result_bufs = NULL;
static size_t result_count = 0;
static size_t result_cap = 0;

void gpu_kn_outputs_reset(void) {
  for (size_t i = 0; i < result_count; i++) {
    if (result_bufs[i]) {
      gpu_core_buffer_release(result_bufs[i]);
      result_bufs[i] = NULL;
    }
  }
  result_count = 0;
}

static long reserve_outputs(size_t count) {
  if (count <= result_cap) return 0;
  if (count > SIZE_MAX / sizeof(*result_bufs)) {
    return gpu_core_fail(GPU_CORE_NO_MEMORY, "out of host memory for kernel outputs");
  }
  gpu_core_buffer **grown = (gpu_core_buffer **)realloc(result_bufs, count * sizeof(*result_bufs));
  if (!grown) {
    return gpu_core_fail(GPU_CORE_NO_MEMORY, "out of host memory for kernel outputs");
  }
  result_bufs = grown;
  result_cap = count;
  return 0;
}

gpu_core_buffer *gpu_kn_take_output(long i) {
  if (i < 0 || (size_t)i >= result_count) return NULL;
  gpu_core_buffer *buf = result_bufs[i];
  result_bufs[i] = NULL;
  return buf;
}

/* Dispatch a kernel with `inputs` input buffers and `k->outputs` newly created
 * output buffers of shape `(ndim, shape)`, storing created output handles in
 * result_bufs[] only after dispatch succeeds. Returns k->outputs or -1. */
static long dispatch_multi_outputs(gpu_kernel *k, gpu_core_buffer *const *in, uint32_t ndim,
                                   const uint32_t shape[GPU_CORE_MAX_DIMS], size_t count,
                                   const uint32_t *pc, uint32_t pc_size, const char *label) {
  const int n_in = k->inputs;
  const int n_out = k->outputs;
  const size_t total = (size_t)n_in + (size_t)n_out;
  if (reserve_outputs((size_t)n_out) != 0) return -1;

  gpu_core_buffer *stack_out[16];
  gpu_core_buffer **out_bufs = stack_out;
  gpu_core_buffer **heap_out = NULL;
  gpu_core_buffer *stack_all[16];
  gpu_core_buffer **all_bufs = stack_all;
  gpu_core_buffer **heap_all = NULL;
  int created = 0;
  long rc = -1;

  if (n_out > 16) {
    heap_out = (gpu_core_buffer **)calloc((size_t)n_out, sizeof(*heap_out));
    if (!heap_out) {
      gpu_core_fail(GPU_CORE_NO_MEMORY, "out of host memory for kernel outputs");
      goto fail;
    }
    out_bufs = heap_out;
  }
  if (total > 16) {
    heap_all = (gpu_core_buffer **)malloc(total * sizeof(*heap_all));
    if (!heap_all) {
      gpu_core_fail(GPU_CORE_NO_MEMORY, "out of host memory for kernel buffers");
      goto fail;
    }
    all_bufs = heap_all;
  }

  for (int i = 0; i < n_out; i++) {
    out_bufs[i] = create_output_buffer(kn_out_dtype(k, i), ndim, shape);
    if (!out_bufs[i]) goto fail;
    created++;
  }

  for (int i = 0; i < n_in; i++) all_bufs[i] = in[i];
  for (int i = 0; i < n_out; i++) all_bufs[n_in + i] = out_bufs[i];

  const uint32_t per = max_elements_per_thread(k);
  const uint64_t words = ((uint64_t)count + per - 1) / per;
  gpu_core_dispatch_desc dispatch;
  memset(&dispatch, 0, sizeof(dispatch));
  dispatch.pipeline = k->pipeline;
  dispatch.buffers = all_bufs;
  dispatch.buffer_count = (uint32_t)total;
  dispatch.push_constants = pc;
  dispatch.push_constant_size = pc_size;
  dispatch.groups[0] = (uint32_t)((words + 255) / 256);
  dispatch.label = label;
  if (gpu_core_dispatch(&dispatch) != 0) goto fail;

  memcpy(result_bufs, out_bufs, (size_t)n_out * sizeof(*result_bufs));
  result_count = (size_t)n_out;
  rc = (long)n_out;
  goto done;

fail:
  for (int i = 0; i < created; i++) gpu_core_buffer_release(out_bufs[i]);
done:
  free(heap_out);
  free(heap_all);
  return rc;
}

gpu_core_buffer *gpu_kn_call(gpu_kernel *k, gpu_core_buffer *a, gpu_core_buffer *b) {
  if (check_inputs("gpu_kn_call", k, a, b) != 0) return NULL;
  if (k->outputs != 1) {
    gpu_core_fail(GPU_CORE_ARGUMENT,
      "gpu_kn_call: this kernel has %d outputs (use gpu_kn_call_ex)", k->outputs);
    return NULL;
  }
  if (k->fused || k->raw || k->reduce != GPU_KN_REDUCE_NONE) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_call: this kernel is %s",
                  k->fused ? "GPU.fuse's (gpu_kn_fuse_call)"
                  : k->raw ? "GPU::RawKernel's (gpu_kn_raw_call)"
                           : "a reduction (gpu_kn_call_reduce)");
    return NULL;
  }
  gpu_kn_outputs_reset();
  gpu_core_buffer *in[2] = { a, k->inputs == 2 ? b : NULL };
  uint32_t ndim = 0;
  uint32_t shape[GPU_CORE_MAX_DIMS];
  size_t count = 0;
  if (buf_logical_shape(a, &ndim, shape, &count) != 0) return NULL;
  const uint32_t n = (uint32_t)count;
  uint32_t pc[KN_SHAPE_WORDS];
  if (prepare_call_n(k, in, n, pc) != 0) return NULL;

  if (dispatch_multi_outputs(k, in, ndim, shape, n, pc,
                             (uint32_t)k->words * sizeof(uint32_t), "kernel") < 0) {
    return NULL;
  }
  return gpu_kn_take_output(0);
}

static long run_reduce(gpu_kernel *k, gpu_core_buffer *const *in, double *out) {
  size_t count = 0;
  if (buf_logical_shape(in[0], NULL, NULL, &count) != 0) return -1;
  const uint32_t n = (uint32_t)count;
  uint32_t pc[KN_SHAPE_WORDS];
  if (prepare_call_n(k, in, n, pc) != 0) return -1;

  /* One float32 partial per workgroup, combined here in double precision
   * (the same arrangement as mruby-gpu-narray's #sum). */
  if (n == 0) {
    if (k->reduce == GPU_KN_REDUCE_SUM) {
      *out = 0.0;
      return 0;
    }
    return gpu_core_fail(GPU_CORE_ARGUMENT, "min/max of an empty array");
  }
  const uint32_t groups = (uint32_t)(((uint64_t)n + 255) / 256);
  gpu_core_buffer *partial = gpu_core_buffer_create((size_t)groups * sizeof(float),
                                                    GPU_CORE_BUFFER_STORAGE,
                                                    GPU_CORE_DTYPE_FLOAT32, 0, 0, 0, 0, 0);
  if (!partial) return -1;

  const size_t total = (size_t)k->inputs + 1;
  gpu_core_buffer *stack_bufs[16];
  gpu_core_buffer **bufs = stack_bufs;
  gpu_core_buffer **heap_bufs = NULL;
  if (total > 16) {
    heap_bufs = (gpu_core_buffer **)malloc(total * sizeof(*heap_bufs));
    if (!heap_bufs) {
      gpu_core_buffer_release(partial);
      return gpu_core_fail(GPU_CORE_NO_MEMORY, "out of host memory for kernel buffers");
    }
    bufs = heap_bufs;
  }
  for (int i = 0; i < k->inputs; i++) bufs[i] = in[i];
  bufs[k->inputs] = partial;

  gpu_core_dispatch_desc dispatch;
  memset(&dispatch, 0, sizeof(dispatch));
  dispatch.pipeline = k->pipeline;
  dispatch.buffers = bufs;
  dispatch.buffer_count = (uint32_t)total;
  dispatch.push_constants = pc;
  dispatch.push_constant_size = (uint32_t)k->words * sizeof(uint32_t);
  dispatch.groups[0] = groups;
  dispatch.label = "kernel";
  long rc = gpu_core_dispatch(&dispatch);
  free(heap_bufs);
  if (rc != 0) {
    gpu_core_buffer_release(partial);
    return -1;
  }

  /* Mapping runs the batch: the partials are its last dispatch. */
  const float *pm = (const float *)gpu_core_buffer_map(partial);
  if (!pm) {
    gpu_core_buffer_release(partial);
    return -1;
  }
  double acc = (k->reduce == GPU_KN_REDUCE_SUM) ? 0.0 : (double)pm[0];
  for (uint32_t i = 0; i < groups; i++) {
    double v = (double)pm[i];
    switch (k->reduce) {
      case GPU_KN_REDUCE_SUM: acc += v; break;
      case GPU_KN_REDUCE_MIN: if (v < acc) acc = v; break;
      case GPU_KN_REDUCE_MAX: if (v > acc) acc = v; break;
    }
  }
  gpu_core_buffer_unmap(partial);
  gpu_core_buffer_release(partial);
  *out = acc;
  return 0;
}

long gpu_kn_call_reduce(gpu_kernel *k, gpu_core_buffer *a, gpu_core_buffer *b, double *out) {
  if (check_inputs("gpu_kn_call_reduce", k, a, b) != 0) return -1;
  if (!out) return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_call_reduce: no place for the result");
  if (k->fused || k->raw || k->reduce == GPU_KN_REDUCE_NONE || k->has_axis) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_call_reduce: this kernel is %s",
                         k->fused ? "GPU.fuse's (gpu_kn_fuse_call)"
                         : k->raw ? "GPU::RawKernel's (gpu_kn_raw_call)"
                         : k->has_axis ? "an axis reduction (gpu_kn_call_ex)"
                                       : "element-wise (gpu_kn_call)");
  }
  gpu_core_buffer *in[2] = { a, k->inputs == 2 ? b : NULL };
  return run_reduce(k, in, out);
}

/* ---- Arbitrary inputs staged for GPU::Kernel#call ---- */

static gpu_core_buffer **call_bufs = NULL;
static size_t call_argc = 0;
static size_t call_cap = 0;

void gpu_kn_call_args_reset(void) {
  if (call_bufs && call_argc > 0) memset(call_bufs, 0, call_argc * sizeof(*call_bufs));
  call_argc = 0;
}

long gpu_kn_call_args_add(gpu_core_buffer *buf) {
  if (!buf) return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_call_args_add: no buffer");
  if (call_argc == call_cap) {
    if (call_cap > SIZE_MAX / 2 / sizeof(*call_bufs)) {
      return gpu_core_fail(GPU_CORE_NO_MEMORY, "out of host memory for kernel arguments");
    }
    size_t cap = call_cap ? call_cap * 2 : 16;
    gpu_core_buffer **grown = (gpu_core_buffer **)realloc(call_bufs, cap * sizeof(*call_bufs));
    if (!grown) {
      return gpu_core_fail(GPU_CORE_NO_MEMORY, "out of host memory for kernel arguments");
    }
    call_bufs = grown;
    call_cap = cap;
  }
  call_bufs[call_argc++] = buf;
  return 0;
}

long gpu_kn_call_check_arrays(const gpu_kernel *k) {
  if (call_argc > INT32_MAX) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_call_check_arrays: too many arguments");
  }
  return check_arrays_list(k, call_bufs, (int)call_argc);
}

long gpu_kn_call_check_variant(const gpu_kernel *k, int64_t inputs, int64_t outputs) {
  if (!k || k->fused || k->raw || inputs < 1 || outputs < 1 ||
      k->inputs != inputs || k->outputs != outputs || call_argc != (size_t)inputs) {
    return gpu_core_fail(GPU_CORE_RUNTIME, "GPU::Kernel#variant returned a kernel for other arrays");
  }
  for (int i = 0; i < (int)inputs; i++) {
    if (!call_bufs[i] || gpu_kn_buffer_dtype(call_bufs[i]) != kn_in_dtype(k, i)) {
      return gpu_core_fail(GPU_CORE_RUNTIME, "GPU::Kernel#variant returned a kernel for other arrays");
    }
  }
  return 0;
}

long gpu_kn_call_check_axis(const gpu_kernel *k) {
  if (!k) return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_call_check_axis: no kernel");
  if (!k->has_axis) return 0;
  if (call_argc < 1 || !call_bufs[0]) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_call_check_axis: no input buffer");
  }
  uint32_t ndim_u = 0;
  if (buf_logical_shape(call_bufs[0], &ndim_u, NULL, NULL) != 0) return -1;
  const long ndim = (long)ndim_u;
  const int64_t axis_k = k->axis < 0 ? k->axis + ndim : k->axis;
  if (axis_k < 0 || axis_k >= ndim) {
    return gpu_core_fail(GPU_CORE_INDEX,
      "axis %lld is out of bounds for an array of %ld dimension%s",
      (long long)k->axis, ndim, ndim == 1 ? "" : "s");
  }
  return ndim == 1 ? 1 : 0;
}

static long dispatch_axis(gpu_kernel *k, gpu_core_buffer *const *in) {
  uint32_t ndim_u = 0;
  uint32_t in_shape[GPU_CORE_MAX_DIMS];
  size_t count = 0;
  if (buf_logical_shape(in[0], &ndim_u, in_shape, &count) != 0) return -1;
  const long ndim = (long)ndim_u;
  const int64_t axis_k = k->axis < 0 ? k->axis + ndim : k->axis;
  if (axis_k < 0 || axis_k >= ndim) {
    return gpu_core_fail(GPU_CORE_INDEX,
      "axis %lld is out of bounds for an array of %ld dimension%s",
      (long long)k->axis, ndim, ndim == 1 ? "" : "s");
  }
  const uint32_t n = (uint32_t)count;
  if (check_input_bytes(k, in, n) != 0) return -1;

  uint32_t outer = 1, len = 1, inner = 1;
  uint32_t rshape[GPU_CORE_MAX_DIMS] = { 0, 0, 0, 0 };
  uint32_t rndim = 0;
  for (long d = 0; d < ndim; d++) {
    const uint32_t ext = in_shape[d];
    if (d < axis_k) outer *= ext;
    else if (d == axis_k) len = ext;
    else inner *= ext;
    if (d != axis_k) rshape[rndim++] = ext;
  }
  if (rndim == 0) rshape[rndim++] = 1;
  if (len == 0 && (k->reduce == GPU_KN_REDUCE_MIN || k->reduce == GPU_KN_REDUCE_MAX)) {
    char sa[KN_SHAPE_TEXT];
    return gpu_core_fail(GPU_CORE_SHAPE,
      "%s needs an element along axis %lld, and shape %s has none",
      k->reduce == GPU_KN_REDUCE_MIN ? "min" : "max", (long long)axis_k, shape_text(sa, in[0]));
  }
  if (gpu_core_start() != 0) return -1;

  const uint32_t m = outer * inner;
  if (m == 0) {
    if (reserve_outputs(1) != 0) return -1;
    gpu_core_buffer *out_buf = gpu_core_buffer_create(0, GPU_CORE_BUFFER_STORAGE,
                                                      GPU_CORE_DTYPE_FLOAT32, rndim,
                                                      rshape[0], rshape[1], rshape[2], rshape[3]);
    if (!out_buf) return -1;
    result_bufs[0] = out_buf;
    result_count = 1;
    return 1;
  }

  uint32_t pc[KN_AXIS_SHAPE_WORDS];
  memset(pc, 0, sizeof(pc));
  pc[0] = m;
  pc[1] = len;
  pc[2] = inner;
  if (k->shape) fill_shape_words(in[0], &pc[KN_AXIS_WORDS]);

  return dispatch_multi_outputs(k, in, rndim, rshape, m, pc,
                                (uint32_t)k->words * sizeof(uint32_t), "kernel");
}

long gpu_kn_call_ex(gpu_kernel *k) {
  gpu_core_buffer *stack_in[16];
  gpu_core_buffer **in = stack_in;
  gpu_core_buffer **heap_in = NULL;
  const size_t argc = call_argc;

  if (argc > 16) {
    heap_in = (gpu_core_buffer **)malloc(argc * sizeof(*heap_in));
    if (!heap_in) {
      gpu_kn_call_args_reset();
      gpu_kn_outputs_reset();
      return gpu_core_fail(GPU_CORE_NO_MEMORY, "out of host memory for kernel arguments");
    }
    in = heap_in;
  }
  if (argc > 0) memcpy(in, call_bufs, argc * sizeof(*in));
  gpu_kn_call_args_reset();
  gpu_kn_outputs_reset();

  long rc = -1;
  if (!k) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_call_ex: no kernel");
    goto out;
  }
  if (k->fused || k->raw || (k->reduce != GPU_KN_REDUCE_NONE && !k->has_axis)) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_call_ex: this kernel is %s",
                  k->fused ? "GPU.fuse's (gpu_kn_fuse_call)"
                  : k->raw ? "GPU::RawKernel's (gpu_kn_raw_call)"
                           : "a reduction (gpu_kn_call_reduce_ex)");
    goto out;
  }
  if (argc != (size_t)k->inputs) {
    gpu_core_fail(GPU_CORE_ARGUMENT,
      "gpu_kn_call_ex: this kernel takes %d array(s), got %zu", k->inputs, argc);
    goto out;
  }
  if (k->has_axis) {
    rc = dispatch_axis(k, in);
    goto out;
  }
  uint32_t ndim = 0;
  uint32_t shape[GPU_CORE_MAX_DIMS];
  size_t count = 0;
  if (buf_logical_shape(in[0], &ndim, shape, &count) != 0) goto out;
  const uint32_t n = (uint32_t)count;
  uint32_t pc[KN_SHAPE_WORDS];
  if (prepare_call_n(k, in, n, pc) != 0) goto out;

  rc = dispatch_multi_outputs(k, in, ndim, shape, n, pc,
                              (uint32_t)k->words * sizeof(uint32_t), "kernel");
out:
  free(heap_in);
  return rc;
}

long gpu_kn_call_reduce_ex(gpu_kernel *k, double *out) {
  gpu_core_buffer *stack_in[16];
  gpu_core_buffer **in = stack_in;
  gpu_core_buffer **heap_in = NULL;
  const size_t argc = call_argc;

  if (argc > 16) {
    heap_in = (gpu_core_buffer **)malloc(argc * sizeof(*heap_in));
    if (!heap_in) {
      gpu_kn_call_args_reset();
      return gpu_core_fail(GPU_CORE_NO_MEMORY, "out of host memory for kernel arguments");
    }
    in = heap_in;
  }
  if (argc > 0) memcpy(in, call_bufs, argc * sizeof(*in));
  gpu_kn_call_args_reset();

  long rc = -1;
  if (!k) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_call_reduce_ex: no kernel");
    goto done;
  }
  if (!out) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_call_reduce_ex: no place for the result");
    goto done;
  }
  if (k->fused || k->raw || k->reduce == GPU_KN_REDUCE_NONE || k->has_axis) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_call_reduce_ex: this kernel is %s",
                  k->fused ? "GPU.fuse's (gpu_kn_fuse_call)"
                  : k->raw ? "GPU::RawKernel's (gpu_kn_raw_call)"
                  : k->has_axis ? "an axis reduction (gpu_kn_call_ex)"
                                : "element-wise (gpu_kn_call_ex)");
    goto done;
  }
  if (argc != (size_t)k->inputs) {
    gpu_core_fail(GPU_CORE_ARGUMENT,
      "gpu_kn_call_reduce_ex: this kernel takes %d array(s), got %zu", k->inputs, argc);
    goto done;
  }
  rc = run_reduce(k, in, out);
done:
  free(heap_in);
  return rc;
}

/* ---- GPU.fuse ----
 *
 * The arguments of the call that is being made, and its plan. One of each
 * for the process: a binding makes them again after any Ruby that runs
 * between the plan and the call (gpu_kernel_core.h), and a call uses its
 * plan once. */

static gpu_kernel_fuse_arg fuse_args[GPU_KN_FUSE_MAX_ARGS];
static int fuse_argc = 0;
static gpu_core_buffer *fuse_bufs[GPU_KN_FUSE_MAX_ARGS];   /* the arrays, in the list's order */
static int fuse_arrays = 0;    /* arguments of the list that are arrays */
static int fuse_buffers = 0;   /* of those, the ones that have a buffer */
static gpu_kernel_fuse_plan fuse_plan_now;
static int fuse_planned = 0;   /* the plan is the list's */

long gpu_kn_fuse_check_arity(int64_t arity, int64_t argc) {
  if (arity > GPU_KN_FUSE_MAX_ARGS) {
    return gpu_core_fail(GPU_CORE_ARGUMENT, "GPU.fuse takes at most %d arguments, got a block with %lld",
                         GPU_KN_FUSE_MAX_ARGS, (long long)arity);
  }
  if (argc != arity) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "this fused expression takes %lld argument(s) (its block has that many parameters), got %lld",
      (long long)arity, (long long)argc);
  }
  return 0;
}

void gpu_kn_args_reset(void) {
  fuse_argc = 0;
  fuse_arrays = 0;
  fuse_buffers = 0;
  fuse_planned = 0;
  fuse_plan_now.sig[0] = '\0';
  /* No pointer to an array outlives the list: the array may be gone. */
  memset(fuse_bufs, 0, sizeof(fuse_bufs));
}

/* The next argument of the list, cleared, or NULL with the failure
 * recorded. */
static gpu_kernel_fuse_arg *next_arg(void) {
  if (fuse_argc >= GPU_KN_FUSE_MAX_ARGS) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "GPU.fuse takes at most %d arguments", GPU_KN_FUSE_MAX_ARGS);
    return NULL;
  }
  fuse_planned = 0;
  gpu_kernel_fuse_arg *a = &fuse_args[fuse_argc++];
  memset(a, 0, sizeof(*a));
  return a;
}

long gpu_kn_args_add_array(gpu_core_buffer *buf) {
  if (!buf) return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_args_add_array: no buffer");
  uint32_t ndim = 0;
  uint32_t shape[GPU_CORE_MAX_DIMS];
  size_t count = 0;
  if (buf_logical_shape(buf, &ndim, shape, &count) != 0) return -1;
  gpu_kernel_fuse_arg *a = next_arg();
  if (!a) return -1;
  a->kind = GPU_KERNEL_FUSE_ARRAY;
  a->dtype = (int)gpu_kn_buffer_dtype(buf);
  a->ndim = ndim;
  for (long d = 0; d < GPU_CORE_MAX_DIMS; d++) a->shape[d] = shape[d];
  a->count = count;
  /* The buffers are in the order of the arrays, which is the order of the
   * kernel's bindings. */
  fuse_bufs[fuse_arrays++] = buf;
  fuse_buffers++;
  return 0;
}

long gpu_kn_args_add_int(int64_t value) {
  gpu_kernel_fuse_arg *a = next_arg();
  if (!a) return -1;
  a->kind = GPU_KERNEL_FUSE_INTEGER;
  a->integer = (long long)value;
  return 0;
}

long gpu_kn_args_add_float(double value) {
  gpu_kernel_fuse_arg *a = next_arg();
  if (!a) return -1;
  a->kind = GPU_KERNEL_FUSE_FLOAT;
  a->number = (float)value;
  return 0;
}

long gpu_kn_args_add_shape(int64_t dtype, int64_t ndim, int64_t d0, int64_t d1, int64_t d2,
                           int64_t d3) {
  const int64_t extent[GPU_CORE_MAX_DIMS] = { d0, d1, d2, d3 };
  if (dtype < 0 || dtype >= GPU_KN_DTYPE_COUNT || ndim < 1 || ndim > GPU_CORE_MAX_DIMS ||
      (dtype == GPU_KN_DTYPE_COMPLEX64 && ndim >= GPU_CORE_MAX_DIMS)) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "gpu_kn_args_add_shape: dtype %lld and %lld dimensions describe no array",
      (long long)dtype, (long long)ndim);
  }
  uint64_t count = 1;
  for (int64_t d = 0; d < ndim; d++) {
    if (extent[d] < 0 || (uint64_t)extent[d] > UINT32_MAX ||
        count * (uint64_t)extent[d] > UINT32_MAX) {
      return gpu_core_fail(GPU_CORE_ARGUMENT,
        "gpu_kn_args_add_shape: extent %lld of dimension %lld describes no array",
        (long long)extent[d], (long long)d);
    }
    count *= (uint64_t)extent[d];
  }
  gpu_kernel_fuse_arg *a = next_arg();
  if (!a) return -1;
  a->kind = GPU_KERNEL_FUSE_ARRAY;
  a->dtype = (int)dtype;
  a->ndim = (uint32_t)ndim;
  for (int64_t d = 0; d < ndim; d++) a->shape[d] = (uint32_t)extent[d];
  a->count = (size_t)count;
  fuse_arrays++;
  return 0;
}

long gpu_kn_fuse_plan(long coords) {
  char message[GPU_CORE_MESSAGE_SIZE];
  fuse_planned = 0;
  switch (gpu_kernel_fuse_plan_make(fuse_args, fuse_argc, coords != 0, &fuse_plan_now, message,
                                    sizeof(message))) {
    case GPU_KERNEL_FUSE_OK:
      fuse_planned = 1;
      return 0;
    case GPU_KERNEL_FUSE_SHAPE: return gpu_core_fail(GPU_CORE_SHAPE, "%s", message);
    case GPU_KERNEL_FUSE_RANGE: return gpu_core_fail(GPU_CORE_RANGE, "%s", message);
    default:                    return gpu_core_fail(GPU_CORE_ARGUMENT, "%s", message);
  }
}

const char *gpu_kn_fuse_signature(void) {
  return fuse_planned ? fuse_plan_now.sig : "";
}

long gpu_kn_fuse_check_device_ex(int64_t outputs) {
  if (!fuse_planned) return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_fuse_check_device: no plan");
  if (outputs < 1 || outputs > INT32_MAX) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "GPU.fuse: expected at least 1 output, got %lld", (long long)outputs);
  }
  if (gpu_core_start() != 0) return -1;
  const gpu_kernel_fuse_plan *plan = &fuse_plan_now;
  const int64_t max_storage_buffers = gpu_core_max_storage_buffers();
  const uint32_t max_push_constant_size = (uint32_t)gpu_core_max_push_constant_size();
  const uint64_t total = (uint64_t)plan->arrays + (uint64_t)outputs;
  if (total > (uint64_t)max_storage_buffers) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "GPU.fuse: %d array(s) and %lld output(s) are %llu storage buffers, "
      "and this device binds %lld in one shader",
      plan->arrays, (long long)outputs, (unsigned long long)total, (long long)max_storage_buffers);
  }
  if ((uint32_t)plan->nwords * sizeof(uint32_t) > max_push_constant_size) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "GPU.fuse: this call needs %d bytes of push constants (shapes, strides and scalars), "
      "and this device has %d; pass fewer scalars or broadcast fewer arrays",
      plan->nwords * (int)sizeof(uint32_t), (int)max_push_constant_size);
  }
  return 0;
}

long gpu_kn_fuse_check_device(void) {
  return gpu_kn_fuse_check_device_ex(1);
}

long gpu_kn_fuse_call_ex(gpu_kernel *k) {
  if (!fuse_planned) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_fuse_call: no plan");
    return -1;
  }
  /* A plan serves one call. Take it and its arrays, and empty the list,
   * before anything else: gpu_core_buffer_create() below may run the
   * runtime's collect hook, which can run Ruby (finalizers, in Spinel), and
   * that Ruby can make a list and a plan of its own. A binding that calls
   * again without making the list again gets "no plan", and not the arrays
   * of an earlier call, which may be gone. The runtime reads the buffers
   * and the push constants while it records the dispatch. */
  const gpu_kernel_fuse_plan plan = fuse_plan_now;
  gpu_core_buffer *bufs[GPU_KN_FUSE_MAX_ARGS];
  memcpy(bufs, fuse_bufs, sizeof(bufs));
  const int described = fuse_buffers != fuse_arrays;
  gpu_kn_args_reset();
  gpu_kn_outputs_reset();

  if (!k || !k->fused || k->inputs != plan.arrays || k->outputs < 1 || k->words != plan.nwords) {
    gpu_core_fail(GPU_CORE_RUNTIME,
      "GPU.fuse: the kernel for %s does not fit the call (%d arrays, %d words)",
      plan.sig, plan.arrays, plan.nwords);
    return -1;
  }
  if (described) {
    gpu_core_fail(GPU_CORE_ARGUMENT,
      "gpu_kn_fuse_call: the arguments describe arrays that have no buffer (gpu_kn_args_add_shape)");
    return -1;
  }

  return dispatch_multi_outputs(k, bufs, plan.ndim, plan.shape, plan.count, plan.words,
                                (uint32_t)plan.nwords * sizeof(uint32_t), "fuse");
}

gpu_core_buffer *gpu_kn_fuse_call(gpu_kernel *k) {
  if (!fuse_planned) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_fuse_call: no plan");
    return NULL;
  }
  if (!k || k->outputs != 1) {
    /* Still consume the plan so a caller never reuses stale args. */
    const gpu_kernel_fuse_plan plan = fuse_plan_now;
    gpu_kn_args_reset();
    gpu_kn_outputs_reset();
    gpu_core_fail(GPU_CORE_RUNTIME,
      "GPU.fuse: the kernel for %s does not fit the call (%d arrays, %d words)",
      plan.sig, plan.arrays, plan.nwords);
    return NULL;
  }
  if (gpu_kn_fuse_call_ex(k) < 0) return NULL;
  return gpu_kn_take_output(0);
}

/* ---- Float literals ---- */

/* 1 when the decimal `m` * 10 ** `k`, negative when `negative` is not 0,
 * reads back as f both ways a compiler may read it: straight into a
 * float32, and into a double that is then rounded to a float32, as glslang
 * does. The two differ for a decimal that lies very near the middle between
 * two float32 values. The text has no decimal point, so the locale does not
 * matter. */
static int kn_reads_back(int negative, long long m, int k, float f) {
  char text[48];   /* room for any long long and int: gcc cannot see that m and k are small */
  snprintf(text, sizeof(text), "%s%llde%d", negative ? "-" : "", m, k);
  const float back = strtof(text, NULL);
  const float twice = (float)strtod(text, NULL);
  return memcmp(&back, &f, sizeof(f)) == 0 && memcmp(&twice, &f, sizeof(f)) == 0;
}

long gpu_kn_float_literal(double value, char *out) {
  if (!out) return 0;
  if (isnan(value)) return snprintf(out, GPU_KN_FLOAT_LITERAL_SIZE, "uintBitsToFloat(0x7FC00000u)");
  const float f = (float)value;
  if (isinf(f)) {
    return snprintf(out, GPU_KN_FLOAT_LITERAL_SIZE,
                    f > 0 ? "uintBitsToFloat(0x7F800000u)" : "uintBitsToFloat(0xFF800000u)");
  }
  /* A float32 that is a whole number below 1e15 is printed whole, all its
   * digits, as mruby prints such a Float: the text is exactly f. It is f's
   * value, not the Float's: 16777217.0, whose float32 is 16777216, is
   * "16777216.0", so that one float32 has one text. -0.0 stays "-0.0". */
  const double whole = (double)f;
  if (whole == trunc(whole) && fabs(whole) < 1e15) {
    return snprintf(out, GPU_KN_FLOAT_LITERAL_SIZE, "%.0f.0", whole);
  }

  /* Any other float32 is the shortest decimal that reads back as it, both
   * ways (kn_reads_back): one to nine digits. A decimal that strtof alone
   * reads back can fail through a double (0x15ae43fd, whose shortest
   * decimal is 7.038531e-26, is one); nine digits always read back both
   * ways. Of each length, the nearest decimal is tried first, and then its
   * other neighbour, on the other side of f. At a power of two the float32
   * values below f are closer together than those above, so the decimals
   * that read back as f reach further above it than below it, and the
   * nearest one can miss where the other one reads back: 2**87 is
   * 1.5474251e+26, and the nearest decimal of 8 digits, 1.5474250e+26,
   * misses. The decimals that read back as f are an interval around it,
   * so if the nearest misses, at most one neighbour can read back: both
   * are tried, and which side of f the nearest is on needs no test. */
  int negative = 0, x = 0;
  long long m = 0;           /* the digits, p + 1 of them: m * 10 ** (x - p) */
  long long low = 1;         /* 10 ** p, the least m of p + 1 digits */
  for (int p = 0; p < 9; p++, low *= 10) {
    char e[GPU_KN_FLOAT_LITERAL_SIZE];
    snprintf(e, sizeof(e), "%.*e", p, (double)f);
    /* e is [-]d[.ddd]e(+|-)x: its digits and its exponent, whatever the
     * locale's decimal point is. */
    const char *s = e;
    negative = *s == '-';
    if (negative) s++;
    m = 0;
    for (; *s && *s != 'e' && *s != 'E'; s++) {
      if (*s >= '0' && *s <= '9') m = m * 10 + (*s - '0');
    }
    x = *s ? atoi(s + 1) : 0;
    if (p == 8 || kn_reads_back(negative, m, x - p, f)) break;
    /* The neighbour above: past 9.99...9 it is 1.00...0 of the next power
     * of ten. */
    if (m + 1 == low * 10) {
      if (kn_reads_back(negative, low, x + 1 - p, f)) { m = low; x++; break; }
    } else if (kn_reads_back(negative, m + 1, x - p, f)) {
      m++;
      break;
    }
    /* The neighbour below: under 1.00...0 it is 9.99...9 of the power of
     * ten below. */
    if (m == low) {
      if (kn_reads_back(negative, low * 10 - 1, x - 1 - p, f)) { m = low * 10 - 1; x--; break; }
    } else if (kn_reads_back(negative, m - 1, x - p, f)) {
      m--;
      break;
    }
  }

  char digits[24];   /* room for any long long; m has at most 9 digits */
  int count = snprintf(digits, sizeof(digits), "%lld", m);
  while (count > 1 && digits[count - 1] == '0') count--;
  digits[count] = '\0';

  /* In Float#to_s's notation: fixed from 1e-4 to 1e15, else d.ddde-05. */
  char *o = out;
  char *const end = out + GPU_KN_FLOAT_LITERAL_SIZE - 1;
#define KN_PUT(c) do { if (o < end) *o++ = (c); } while (0)
  if (negative) KN_PUT('-');
  if (x >= -4 && x < 15) {
    if (x >= 0) {
      for (int i = 0; i <= x; i++) KN_PUT(i < count ? digits[i] : '0');
      KN_PUT('.');
      if (count > x + 1) {
        for (int i = x + 1; i < count; i++) KN_PUT(digits[i]);
      } else {
        KN_PUT('0');
      }
    } else {
      KN_PUT('0');
      KN_PUT('.');
      for (int i = 0; i < -x - 1; i++) KN_PUT('0');
      for (int i = 0; i < count; i++) KN_PUT(digits[i]);
    }
  } else {
    KN_PUT(digits[0]);
    KN_PUT('.');
    if (count > 1) {
      for (int i = 1; i < count; i++) KN_PUT(digits[i]);
    } else {
      KN_PUT('0');
    }
    char exponent[16];   /* room for any int: gcc cannot see that x is small */
    snprintf(exponent, sizeof(exponent), "e%c%02d", x < 0 ? '-' : '+', x < 0 ? -x : x);
    for (const char *c = exponent; *c; c++) KN_PUT(*c);
  }
#undef KN_PUT
  *o = '\0';
  return (long)(o - out);
}

const char *gpu_kn_float_text(double value) {
  static char text[GPU_KN_FLOAT_LITERAL_SIZE];
  gpu_kn_float_literal(value, text);
  return text;
}

/* ---- The table ---- */

int64_t gpu_kn_aot_count(void) {
  return (int64_t)gpu_kernel_aot_table_size;
}

long gpu_kn_aot_only(void) {
#if !defined(GPU_KERNEL_AOT_ONLY) || !GPU_KERNEL_AOT_ONLY
  return 0;
#else
  return 1;
#endif
}

long gpu_kn_aot_has(const char *glsl, size_t glsl_size) {
  return glsl && gpu_kernel_aot_peek(glsl, glsl_size, NULL, NULL) != NULL;
}

int64_t gpu_kn_aot_hits(void)   { return (int64_t)gpu_kernel_aot_hits(); }
int64_t gpu_kn_aot_misses(void) { return (int64_t)gpu_kernel_aot_misses(); }

long gpu_kn_aot_mode(void) {
  return (long)gpu_kernel_aot_get_mode();
}

const char *gpu_kn_aot_mode_name(long mode) {
  return gpu_kernel_aot_mode_name((gpu_kernel_aot_mode)mode);
}

long gpu_kn_aot_set_mode(const char *name) {
  gpu_kernel_aot_mode mode;
  if (gpu_kernel_aot_mode_parse(name, &mode) != 0) return -1;
  gpu_kernel_aot_set_mode(mode);
  return 0;
}

const char *gpu_kn_aot_bad_setting(void) {
  return gpu_kernel_aot_bad_setting();
}

/* ---- Raw GLSL kernels ----
 *
 * The buffers of the call that is being made. One list for the process,
 * emptied at the start of gpu_kn_raw_call() so no buffer pointer outlives
 * the call. Unlike GPU.fuse, the list grows as needed up to the device's
 * storage-buffer limit. */

static gpu_core_buffer **raw_bufs = NULL;
static size_t raw_argc = 0;
static size_t raw_cap = 0;

void gpu_kn_raw_args_reset(void) {
  if (raw_bufs && raw_argc > 0) memset(raw_bufs, 0, raw_argc * sizeof(*raw_bufs));
  raw_argc = 0;
}

long gpu_kn_raw_args_add_buffer(gpu_core_buffer *buf) {
  if (!buf) return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_raw_args_add_buffer: no buffer");
  if (raw_argc == raw_cap) {
    if (raw_cap > SIZE_MAX / 2 / sizeof(*raw_bufs)) {
      return gpu_core_fail(GPU_CORE_NO_MEMORY, "out of host memory for raw kernel arguments");
    }
    size_t cap = raw_cap ? raw_cap * 2 : 16;
    gpu_core_buffer **grown = (gpu_core_buffer **)realloc(raw_bufs, cap * sizeof(*raw_bufs));
    if (!grown) {
      return gpu_core_fail(GPU_CORE_NO_MEMORY, "out of host memory for raw kernel arguments");
    }
    raw_bufs = grown;
    raw_cap = cap;
  }
  raw_bufs[raw_argc++] = buf;
  return 0;
}

long gpu_kn_raw_check_call(const gpu_kernel *k, int64_t argc) {
  if (!k) return gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_raw_check_call: no kernel");
  if (!k->raw) {
    return gpu_core_fail(GPU_CORE_TYPE, "this kernel was not compiled as a GPU::RawKernel");
  }
  if (argc != k->inputs) {
    return gpu_core_fail(GPU_CORE_ARGUMENT,
      "this raw kernel takes %d buffer(s), got %lld", k->inputs, (long long)argc);
  }
  return 0;
}

long gpu_kn_raw_call(gpu_kernel *k, int64_t gx, int64_t gy, int64_t gz,
                     const void *push_data, size_t push_size) {
  gpu_core_buffer *stack_bufs[16];
  gpu_core_buffer **bufs = NULL;
  gpu_core_buffer **heap_bufs = NULL;
  const size_t argc = raw_argc;

  if (argc > 0) {
    if (argc <= 16) {
      bufs = stack_bufs;
    } else {
      heap_bufs = (gpu_core_buffer **)malloc(argc * sizeof(*heap_bufs));
      if (!heap_bufs) {
        gpu_kn_raw_args_reset();
        return gpu_core_fail(GPU_CORE_NO_MEMORY, "out of host memory for raw kernel arguments");
      }
      bufs = heap_bufs;
    }
    memcpy(bufs, raw_bufs, argc * sizeof(*bufs));
  }
  gpu_kn_raw_args_reset();

  long rc = -1;
  if (!k) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_raw_call: no kernel");
    goto out;
  }
  if (!k->raw) {
    gpu_core_fail(GPU_CORE_TYPE, "this kernel was not compiled as a GPU::RawKernel");
    goto out;
  }
  if (argc != (size_t)k->inputs) {
    gpu_core_fail(GPU_CORE_ARGUMENT,
      "this raw kernel takes %d buffer(s), got %zu", k->inputs, argc);
    goto out;
  }
  const size_t expect_push = (size_t)k->words * sizeof(uint32_t);
  if (push_size != expect_push) {
    if (expect_push == 0) {
      gpu_core_fail(GPU_CORE_ARGUMENT,
        "this raw kernel takes no push constants, got %zu bytes", push_size);
    } else {
      gpu_core_fail(GPU_CORE_ARGUMENT,
        "this raw kernel expects %zu bytes of push constants, got %zu",
        expect_push, push_size);
    }
    goto out;
  }
  if (push_size > 0 && !push_data) {
    gpu_core_fail(GPU_CORE_ARGUMENT, "gpu_kn_raw_call: push constants missing");
    goto out;
  }
  if (gx < 0 || gy < 0 || gz < 0 ||
      (uint64_t)gx > UINT32_MAX || (uint64_t)gy > UINT32_MAX || (uint64_t)gz > UINT32_MAX) {
    gpu_core_fail(GPU_CORE_ARGUMENT,
      "workgroup counts must be in 0..%u, got [%lld, %lld, %lld]",
      UINT32_MAX, (long long)gx, (long long)gy, (long long)gz);
    goto out;
  }
  if (gpu_core_start() != 0) goto out;
  const int64_t max_groups = gpu_core_max_workgroups();
  if (gx > max_groups) {
    gpu_core_fail(GPU_CORE_ARGUMENT,
      "workgroup count x (%lld) exceeds device limit (%lld)",
      (long long)gx, (long long)max_groups);
    goto out;
  }
  if (gx == 0 || gy == 0 || gz == 0) {
    rc = 0;
    goto out;
  }
  gpu_core_dispatch_desc dispatch;
  memset(&dispatch, 0, sizeof(dispatch));
  dispatch.pipeline = k->pipeline;
  dispatch.buffers = bufs;
  dispatch.buffer_count = (uint32_t)argc;
  dispatch.push_constants = push_size > 0 ? push_data : NULL;
  dispatch.push_constant_size = (uint32_t)push_size;
  dispatch.groups[0] = (uint32_t)gx;
  dispatch.groups[1] = (uint32_t)gy;
  dispatch.groups[2] = (uint32_t)gz;
  dispatch.label = "raw";
  rc = gpu_core_dispatch(&dispatch);

out:
  free(heap_bufs);
  return rc;
}
