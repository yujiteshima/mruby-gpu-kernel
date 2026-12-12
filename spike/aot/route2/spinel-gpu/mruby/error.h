#ifndef MRUBY_ERROR_H
#define MRUBY_ERROR_H
#include <mruby.h>
mrb_value mrb_exc_new_str(mrb_state *mrb, struct RClass *c, mrb_value str);
MRB_SHIM_NORETURN void mrb_exc_raise(mrb_state *mrb, mrb_value exc);
#endif
