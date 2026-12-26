/*
 * Copyright 2026 LunarG, Inc.
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "mtl_argument_table.h"

#include <Metal/MTL4ArgumentTable.h>
#include <Metal/MTLDevice.h>

#include <objc/message.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>

typedef void (*kk_arg_set_addr_imp)(id, SEL, uint64_t, NSUInteger);

static pthread_once_t g_kk_arg_imp_once = PTHREAD_ONCE_INIT;
static _Atomic(int) g_kk_arg_imp_mode = 1;
static pthread_mutex_t g_kk_arg_imp_lock = PTHREAD_MUTEX_INITIALIZER;
static _Atomic(Class) g_kk_arg_cls = NULL;
static SEL g_kk_arg_sel_set_addr = NULL;
static kk_arg_set_addr_imp g_kk_arg_fn_set_addr = NULL;

static void
kk_arg_imp_cache_env_init(void)
{
   const char *env = getenv("MADEIRA_KK_IMP_CACHE");
   int mode = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
   atomic_store_explicit(&g_kk_arg_imp_mode, mode, memory_order_relaxed);
}

static inline bool
kk_arg_imp_cache_enabled(void)
{
   pthread_once(&g_kk_arg_imp_once, kk_arg_imp_cache_env_init);
   return atomic_load_explicit(&g_kk_arg_imp_mode, memory_order_relaxed) != 0;
}

static inline kk_arg_set_addr_imp
kk_get_arg_set_addr_imp(id<MTL4ArgumentTable> table)
{
   if (__builtin_expect(!table || !kk_arg_imp_cache_enabled(), 0))
      return NULL;
   Class cls = object_getClass(table);
   if (__builtin_expect(!cls, 0))
      return NULL;
   Class cached = atomic_load_explicit(&g_kk_arg_cls, memory_order_acquire);
   if (__builtin_expect(cls == cached, 1))
      return g_kk_arg_fn_set_addr;
   if (__builtin_expect(cached == NULL, 0)) {
      pthread_mutex_lock(&g_kk_arg_imp_lock);
      if (atomic_load_explicit(&g_kk_arg_cls, memory_order_relaxed) == NULL) {
         SEL sel = @selector(setAddress:atIndex:);
         if (class_respondsToSelector(cls, sel)) {
            IMP imp = class_getMethodImplementation(cls, sel);
            if (imp && imp != _objc_msgForward) {
               g_kk_arg_sel_set_addr = sel;
               g_kk_arg_fn_set_addr = (kk_arg_set_addr_imp)imp;
               atomic_store_explicit(&g_kk_arg_cls, cls, memory_order_release);
            }
         }
      }
      pthread_mutex_unlock(&g_kk_arg_imp_lock);
      if (cls == atomic_load_explicit(&g_kk_arg_cls, memory_order_acquire))
         return g_kk_arg_fn_set_addr;
   }
   /* Proxy / capture / validation wrapper class mismatch: fall back safely. */
   return NULL;
}

mtl_argument_table_descriptor *
mtl_new_argument_table_descriptor()
{
   @autoreleasepool {
      return [MTL4ArgumentTableDescriptor new];
   }
}

void
mtl_set_max_buffer_binding_count(mtl_argument_table_descriptor *descriptor,
                                 uint32_t count)
{
   MTL4ArgumentTableDescriptor *desc = (MTL4ArgumentTableDescriptor *)descriptor;
   desc.maxBufferBindCount = count;
}

/* MTLArgumentTable */
mtl_argument_table *
mtl_new_argument_table(mtl_device *device,
                       mtl_argument_table_descriptor *descriptor)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;
      MTL4ArgumentTableDescriptor *desc = (MTL4ArgumentTableDescriptor *)descriptor;
      return [dev newArgumentTableWithDescriptor:desc error:NULL];
   }
}

void
mtl_set_address(mtl_argument_table *table, uint64_t address, uint32_t binding)
{
   id<MTL4ArgumentTable> t = (id<MTL4ArgumentTable>)table;
   kk_arg_set_addr_imp fn = kk_get_arg_set_addr_imp(t);
   if (__builtin_expect(fn != NULL, 1)) {
      fn(t, g_kk_arg_sel_set_addr, address, binding);
      return;
   }
   [t setAddress:address atIndex:binding];
}
