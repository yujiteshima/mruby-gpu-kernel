#ifndef MRUBY_STRING_H
#define MRUBY_STRING_H
#include <mruby.h>
mrb_value mrb_str_new_cstr(mrb_state *mrb, const char *s);
mrb_value mrb_str_cat_cstr(mrb_state *mrb, mrb_value str, const char *s);
char *mrb_str_to_cstr(mrb_state *mrb, mrb_value str);
#endif
