#ifndef MRUBY_DATA_H
#define MRUBY_DATA_H
#include <mruby.h>
typedef struct mrb_data_type {
  const char *struct_name;
  void (*dfree)(mrb_state *mrb, void *);
} mrb_data_type;
struct RData { const mrb_data_type *type; void *data; struct RClass *c; };
struct RData *mrb_data_object_alloc(mrb_state *mrb, struct RClass *klass, void *ptr,
                                    const mrb_data_type *type);
mrb_value mrb_obj_value(void *p);
#define DATA_TYPE(v) (((struct RData *)(v).p)->type)
#define DATA_PTR(v)  (((struct RData *)(v).p)->data)
#endif
