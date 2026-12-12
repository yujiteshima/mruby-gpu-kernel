/* A stand-in for <mruby.h>, just large enough to compile the Vulkan core of
 * mruby-gpu-runtime (gpu_vulkan.c, gpu_buffer.c, gpu_api.c) without mruby.
 * The idea is the one Spinel uses for mruby-bigint (lib/mruby_shim.h).
 *
 * A raise becomes a longjmp to the entry point that the host called, which
 * returns an error code; the message and the class name stay in the state. */
#ifndef MRUBY_H
#define MRUBY_H

#include <setjmp.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

typedef int64_t mrb_int;
typedef uint8_t mrb_bool;
typedef double  mrb_float;
#ifndef TRUE
#define TRUE 1
#define FALSE 0
#endif

struct RClass { const char *name; };

typedef struct mrb_state {
  jmp_buf *jmp;            /* where a raise goes; NULL = nobody is listening */
  char err_class[64];
  char err_message[1024];
} mrb_state;

enum mrb_vtype { MRB_TT_FALSE = 0, MRB_TT_CDATA, MRB_TT_STRING };
typedef struct mrb_value { void *p; enum mrb_vtype tt; } mrb_value;
#define mrb_type(v) ((v).tt)

void *mrb_malloc(mrb_state *mrb, size_t size);
void *mrb_malloc_simple(mrb_state *mrb, size_t size);
void *mrb_calloc(mrb_state *mrb, size_t n, size_t size);
void *mrb_realloc(mrb_state *mrb, void *p, size_t size);
void  mrb_free(mrb_state *mrb, void *p);

#if defined(__GNUC__)
#define MRB_SHIM_NORETURN __attribute__((noreturn))
#else
#define MRB_SHIM_NORETURN
#endif
MRB_SHIM_NORETURN void mrb_raise(mrb_state *mrb, struct RClass *c, const char *msg);
MRB_SHIM_NORETURN void mrb_raisef(mrb_state *mrb, struct RClass *c, const char *fmt, ...);

extern struct RClass mrb_shim_standard_error, mrb_shim_argument_error,
                     mrb_shim_type_error, mrb_shim_runtime_error;
#define E_STANDARD_ERROR (&mrb_shim_standard_error)
#define E_ARGUMENT_ERROR (&mrb_shim_argument_error)
#define E_TYPE_ERROR     (&mrb_shim_type_error)
#define E_RUNTIME_ERROR  (&mrb_shim_runtime_error)

struct RClass *mrb_module_get(mrb_state *mrb, const char *name);
struct RClass *mrb_class_get_under(mrb_state *mrb, struct RClass *outer, const char *name);
const char *mrb_obj_classname(mrb_state *mrb, mrb_value obj);

#endif
