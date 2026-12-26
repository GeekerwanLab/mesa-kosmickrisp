/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_bo.h"

#include "kk_device.h"
#include "kk_physical_device.h"

#include "kosmickrisp/bridge/mtl_bridge.h"

#include "util/u_memory.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

static pthread_once_t g_bo_pool_once = PTHREAD_ONCE_INIT;
static int g_bo_pool_enabled = 1;

static void
kk_bo_pool_env_init(void)
{
   const char *env = getenv("MADEIRA_KK_BO_POOL");
   g_bo_pool_enabled = (env && strcmp(env, "0") == 0) ? 0 : 1;
}

static bool
kk_bo_pool_enabled(void)
{
   pthread_once(&g_bo_pool_once, kk_bo_pool_env_init);
   return g_bo_pool_enabled != 0;
}

static void
kk_bo_slab_destroy(struct kk_device *dev, struct kk_bo_slab *slab)
{
   if (slab->heap)
      kk_device_remove_heap_from_residency_set(dev, slab->heap);
   if (slab->shared_buf)
      mtl_release(slab->shared_buf);
   if (slab->heap)
      mtl_release(slab->heap);
   FREE(slab);
}

void
kk_bo_pool_init(struct kk_device *dev)
{
   simple_mtx_init(&dev->bo_pool.lock, mtx_plain);
   list_inithead(&dev->bo_pool.cmd_slabs);
   list_inithead(&dev->bo_pool.tiny_slabs);
   dev->bo_pool.idle_cmd_slabs = 0u;
   dev->bo_pool.idle_tiny_slabs = 0u;
   dev->bo_pool.initialized = true;
}

void
kk_bo_pool_finish(struct kk_device *dev)
{
   if (!dev->bo_pool.initialized)
      return;

   list_for_each_entry_safe(struct kk_bo_slab, slab, &dev->bo_pool.cmd_slabs,
                            link) {
      list_del(&slab->link);
      kk_bo_slab_destroy(dev, slab);
   }
   list_for_each_entry_safe(struct kk_bo_slab, slab, &dev->bo_pool.tiny_slabs,
                            link) {
      list_del(&slab->link);
      kk_bo_slab_destroy(dev, slab);
   }
   dev->bo_pool.idle_cmd_slabs = 0u;
   dev->bo_pool.idle_tiny_slabs = 0u;
   dev->bo_pool.initialized = false;
   simple_mtx_destroy(&dev->bo_pool.lock);
}

static bool
kk_bo_slab_take_slot_locked(struct kk_bo_slab *slab, uint32_t *slot_out)
{
   for (unsigned w = 0u; w < 4u; w++) {
      if (slab->free_bits[w] != 0u) {
         unsigned bit = (unsigned)__builtin_ctzll(slab->free_bits[w]);
         slab->free_bits[w] &= ~(1ull << bit);
         slab->live_count++;
         *slot_out = w * 64u + bit;
         return true;
      }
   }
   return false;
}

static VkResult
kk_bo_slab_alloc_cmd(struct kk_device *dev, struct vk_object_base *log_obj,
                     struct kk_bo **bo_out)
{
   uint64_t check_size = KK_BO_SLAB_SLOT_CMD;
   uint64_t check_align = 0u;
   mtl_heap_buffer_size_and_align_with_length(dev->mtl_handle, &check_size,
                                              &check_align);
   if (check_size > KK_BO_SLAB_SLOT_CMD || check_align > KK_BO_SLAB_SLOT_CMD)
      return kk_alloc_bo(dev, log_obj, KK_BO_SLAB_SLOT_CMD, 0u, bo_out);

   struct kk_bo *bo = CALLOC_STRUCT(kk_bo);
   if (!bo)
      return vk_errorf(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY, "%m");

   struct kk_bo_slab *slab = NULL;
   uint32_t slot = 0u;
   simple_mtx_lock(&dev->bo_pool.lock);
   list_for_each_entry(struct kk_bo_slab, cur, &dev->bo_pool.cmd_slabs, link) {
      if (kk_bo_slab_take_slot_locked(cur, &slot)) {
         if (cur->live_count == 1u && dev->bo_pool.idle_cmd_slabs > 0u)
            dev->bo_pool.idle_cmd_slabs--;
         slab = cur;
         break;
      }
   }
   simple_mtx_unlock(&dev->bo_pool.lock);

   if (!slab) {
      slab = CALLOC_STRUCT(kk_bo_slab);
      if (!slab) {
         FREE(bo);
         return vk_errorf(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY, "%m");
      }
      slab->heap =
         mtl_new_heap(dev->mtl_handle, KK_BO_SLAB_SIZE_CMD,
                      KK_MTL_RESOURCE_OPTIONS);
      if (!slab->heap) {
         FREE(slab);
         FREE(bo);
         return vk_errorf(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY, "%m");
      }
      slab->slot_size = KK_BO_SLAB_SLOT_CMD;
      slab->slot_count = KK_BO_SLAB_CMD_SLOTS;
      slab->free_bits[0] = ((1ull << KK_BO_SLAB_CMD_SLOTS) - 1ull) & ~1ull;
      slab->live_count = 1u;
      slot = 0u;
      kk_device_add_heap_to_residency_set(dev, slab->heap);

      simple_mtx_lock(&dev->bo_pool.lock);
      list_add(&slab->link, &dev->bo_pool.cmd_slabs);
      simple_mtx_unlock(&dev->bo_pool.lock);
   }

   mtl_buffer *buf = mtl_new_buffer_with_length(
      slab->heap, KK_BO_SLAB_SLOT_CMD, (uint64_t)slot * KK_BO_SLAB_SLOT_CMD);
   if (!buf) {
      struct kk_bo_slab *destroy_slab = NULL;
      simple_mtx_lock(&dev->bo_pool.lock);
      slab->free_bits[slot / 64u] |= (1ull << (slot % 64u));
      slab->live_count--;
      if (slab->live_count == 0u) {
         if (dev->bo_pool.idle_cmd_slabs >= KK_BO_SLAB_MAX_IDLE) {
            list_del(&slab->link);
            destroy_slab = slab;
         } else {
            dev->bo_pool.idle_cmd_slabs++;
         }
      }
      simple_mtx_unlock(&dev->bo_pool.lock);
      if (destroy_slab)
         kk_bo_slab_destroy(dev, destroy_slab);
      FREE(bo);
      return vk_errorf(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY, "%m");
   }

   bo->mtl_handle = NULL;
   bo->map = buf;
   bo->size_B = KK_BO_SLAB_SLOT_CMD;
   bo->gpu = mtl_buffer_get_gpu_address(buf);
   bo->cpu = mtl_get_contents(buf);
   bo->slab = slab;
   bo->slab_slot = slot;
   *bo_out = bo;
   return VK_SUCCESS;
}

static VkResult
kk_bo_slab_alloc_tiny(struct kk_device *dev, struct vk_object_base *log_obj,
                      struct kk_bo **bo_out)
{
   struct kk_bo *bo = CALLOC_STRUCT(kk_bo);
   if (!bo)
      return vk_errorf(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY, "%m");

   struct kk_bo_slab *slab = NULL;
   uint32_t slot = 0u;
   simple_mtx_lock(&dev->bo_pool.lock);
   list_for_each_entry(struct kk_bo_slab, cur, &dev->bo_pool.tiny_slabs, link) {
      if (kk_bo_slab_take_slot_locked(cur, &slot)) {
         if (cur->live_count == 1u && dev->bo_pool.idle_tiny_slabs > 0u)
            dev->bo_pool.idle_tiny_slabs--;
         slab = cur;
         break;
      }
   }
   simple_mtx_unlock(&dev->bo_pool.lock);

   if (!slab) {
      slab = CALLOC_STRUCT(kk_bo_slab);
      if (!slab) {
         FREE(bo);
         return vk_errorf(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY, "%m");
      }
      slab->heap =
         mtl_new_heap(dev->mtl_handle, KK_BO_SLAB_SIZE_TINY,
                      KK_MTL_RESOURCE_OPTIONS);
      if (!slab->heap) {
         FREE(slab);
         FREE(bo);
         return vk_errorf(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY, "%m");
      }
      slab->shared_buf =
         mtl_new_buffer_with_length(slab->heap, KK_BO_SLAB_SIZE_TINY, 0u);
      if (!slab->shared_buf) {
         mtl_release(slab->heap);
         FREE(slab);
         FREE(bo);
         return vk_errorf(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY, "%m");
      }
      slab->gpu_base = mtl_buffer_get_gpu_address(slab->shared_buf);
      slab->cpu_base = mtl_get_contents(slab->shared_buf);
      if (!slab->cpu_base || !slab->gpu_base) {
         mtl_release(slab->shared_buf);
         mtl_release(slab->heap);
         FREE(slab);
         FREE(bo);
         return vk_errorf(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY, "%m");
      }
      slab->slot_size = KK_BO_SLAB_SLOT_TINY;
      slab->slot_count = KK_BO_SLAB_TINY_SLOTS;
      slab->free_bits[0] = ~1ull;
      slab->free_bits[1] = ~0ull;
      slab->free_bits[2] = ~0ull;
      slab->free_bits[3] = ~0ull;
      slab->live_count = 1u;
      slot = 0u;
      kk_device_add_heap_to_residency_set(dev, slab->heap);

      simple_mtx_lock(&dev->bo_pool.lock);
      list_add(&slab->link, &dev->bo_pool.tiny_slabs);
      simple_mtx_unlock(&dev->bo_pool.lock);
   }

   bo->mtl_handle = NULL;
   bo->map = mtl_retain(slab->shared_buf);
   bo->size_B = KK_BO_SLAB_SLOT_TINY;
   bo->gpu = slab->gpu_base + (uint64_t)slot * KK_BO_SLAB_SLOT_TINY;
   bo->cpu = (uint8_t *)slab->cpu_base + (uint64_t)slot * KK_BO_SLAB_SLOT_TINY;
   memset(bo->cpu, 0, KK_BO_SLAB_SLOT_TINY);
   bo->slab = slab;
   bo->slab_slot = slot;
   *bo_out = bo;
   return VK_SUCCESS;
}

VkResult
kk_alloc_small_bo(struct kk_device *dev, struct vk_object_base *log_obj,
                  uint64_t size_B, uint64_t align_B, struct kk_bo **bo_out)
{
   if (kk_bo_pool_enabled() && dev->bo_pool.initialized) {
      if (size_B == KK_BO_SLAB_SLOT_CMD && align_B <= 16384u)
         return kk_bo_slab_alloc_cmd(dev, log_obj, bo_out);
      if (size_B > 0u && size_B <= KK_BO_SLAB_SLOT_TINY &&
          align_B <= KK_BO_SLAB_SLOT_TINY)
         return kk_bo_slab_alloc_tiny(dev, log_obj, bo_out);
   }

   return kk_alloc_bo(dev, log_obj, size_B, align_B, bo_out);
}

#if DETECT_OS_APPLE
#include <TargetConditionals.h>
#include <mach/mach_init.h>
#if TARGET_OS_IPHONE
/* The iOS SDK refuses <mach/mach_vm.h>. On a 64-bit task the vm_* calls in
 * <mach/vm_map.h> are the same kernel routines with the same 64-bit types. */
#include <mach/vm_map.h>
typedef vm_address_t kk_vm_address_t;
#define kk_vm_remap vm_remap
#define kk_vm_map vm_map
#define kk_vm_deallocate vm_deallocate
#else
#include <mach/mach_vm.h>
typedef mach_vm_address_t kk_vm_address_t;
#define kk_vm_remap mach_vm_remap
#define kk_vm_map mach_vm_map
#define kk_vm_deallocate mach_vm_deallocate
#endif
#endif /* DETECT_OS_APPLE */

VkResult
kk_alloc_bo(struct kk_device *dev, struct vk_object_base *log_obj,
            uint64_t size_B, uint64_t align_B, struct kk_bo **bo_out)
{
   VkResult result = VK_SUCCESS;

   // TODO_KOSMICKRISP: Probably requires handling the buffer maximum 256MB
   uint64_t minimum_alignment = 0u;
   mtl_heap_buffer_size_and_align_with_length(dev->mtl_handle, &size_B,
                                              &minimum_alignment);
   minimum_alignment = MAX2(minimum_alignment, align_B);

#if DETECT_ARCH_X86_64
   /* KK_WORKAROUND_8 */
   struct kk_physical_device *pdev = kk_device_physical(dev);
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(8))) {
      minimum_alignment = MAX2(minimum_alignment, 16384);
   }
#endif

   size_B = align64(size_B, minimum_alignment);
   mtl_heap *handle =
      mtl_new_heap(dev->mtl_handle, size_B, KK_MTL_RESOURCE_OPTIONS);
   if (handle == NULL) {
      result = vk_errorf(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY, "%m");
      goto fail_heap;
   }

   mtl_buffer *map = mtl_new_buffer_with_length(handle, size_B, 0u);
   if (map == NULL) {
      result = vk_errorf(log_obj, VK_ERROR_OUT_OF_DEVICE_MEMORY, "%m");
      goto fail_map;
   }

   struct kk_bo *bo = CALLOC_STRUCT(kk_bo);

   if (bo == NULL) {
      result = vk_errorf(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY, "%m");
      goto fail_alloc;
   }

   bo->mtl_handle = handle;
   bo->size_B = size_B;
   bo->map = map;
   bo->gpu = mtl_buffer_get_gpu_address(map);
   bo->cpu = mtl_get_contents(map);

   kk_device_add_heap_to_residency_set(dev, handle);

   *bo_out = bo;
   return result;

fail_alloc:
   mtl_release(map);
fail_map:
   mtl_release(handle);
fail_heap:
   return result;
}

void
kk_destroy_bo(struct kk_device *dev, struct kk_bo *bo)
{
   if (bo->is_lazy) {
      FREE(bo);
      return;
   }

   if (bo->slab != NULL) {
      struct kk_bo_slab *slab = bo->slab;
      struct kk_bo_slab *destroy_slab = NULL;
      if (bo->map)
         mtl_release(bo->map);

      simple_mtx_lock(&dev->bo_pool.lock);
      slab->free_bits[bo->slab_slot / 64u] |= (1ull << (bo->slab_slot % 64u));
      slab->live_count--;
      if (slab->live_count == 0u) {
         uint32_t *idle = slab->shared_buf ? &dev->bo_pool.idle_tiny_slabs
                                           : &dev->bo_pool.idle_cmd_slabs;
         if (*idle >= KK_BO_SLAB_MAX_IDLE) {
            list_del(&slab->link);
            destroy_slab = slab;
         } else {
            (*idle)++;
         }
      }
      simple_mtx_unlock(&dev->bo_pool.lock);

      if (destroy_slab)
         kk_bo_slab_destroy(dev, destroy_slab);
      FREE(bo);
      return;
   }

   /* We may only have a mapped buffer, for example if the memory was imported
    * from a host pointer */
   if (bo->mtl_handle)
      kk_device_remove_heap_from_residency_set(dev, bo->mtl_handle);
   else
      kk_device_remove_buffer_from_residency_set(dev, bo->map);

   mtl_release(bo->map);

   if (bo->mtl_handle)
      mtl_release(bo->mtl_handle);

   FREE(bo);
}

VkResult
kk_bo_map_placed(struct kk_device *dev, struct kk_bo *bo, void **addr)
{
#if DETECT_OS_APPLE
   kk_vm_address_t src_addr = (kk_vm_address_t)bo->cpu;
   kk_vm_address_t dst_addr = (kk_vm_address_t)*addr;

   int flags = VM_FLAGS_ANYWHERE;
   if (dst_addr)
      flags = VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE;

   vm_prot_t cur_prot;
   vm_prot_t max_prot;

   /* Metal provides us with its own CPU mapping of the memory. mach_vm_remap
    * allows us to create a second mapping pointing to that same memory, placed
    * wherever the caller requests. Note that this is used even without a fixed
    * address, since we need a unique mapping to support reserved unmap. */
   kern_return_t ret = kk_vm_remap(mach_task_self(), &dst_addr, bo->size_B, 0,
                                     flags, mach_task_self(), src_addr, false,
                                     &cur_prot, &max_prot, VM_INHERIT_DEFAULT);
   if (ret != KERN_SUCCESS)
      return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED,
                       "mach_vm_remap failed: %d", ret);

   *addr = (void *)dst_addr;
#endif /* DETECT_OS_APPLE */

   return VK_SUCCESS;
}

VkResult
kk_bo_unmap(struct kk_device *dev, struct kk_bo *bo, void *addr, bool reserved)
{
#if DETECT_OS_APPLE
   kk_vm_address_t unmap_addr = (kk_vm_address_t)addr;
   if (reserved) {
      /* Replace with a reserved mapping using mach_vm_map */
      kern_return_t ret = kk_vm_map(
         mach_task_self(), &unmap_addr, bo->size_B, 0,
         VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, MEMORY_OBJECT_NULL, 0, false,
         VM_PROT_NONE, VM_PROT_READ | VM_PROT_WRITE, VM_INHERIT_DEFAULT);
      if (ret != KERN_SUCCESS)
         return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED,
                          "mach_vm_map failed: %d", ret);
   } else {
      /* According to spec, we can only return a fail code here if the reserve
       * flag is set, so ignore the result */
      kk_vm_deallocate(mach_task_self(), unmap_addr, bo->size_B);
   }
#endif /* DETECT_OS_APPLE */

   return VK_SUCCESS;
}

void
kk_bo_set_label(struct kk_bo *bo, const char *label)
{
   if (bo->is_lazy || bo->slab)
      return;
   if (bo->mtl_handle)
      mtl_heap_set_label(bo->mtl_handle, label);
   if (bo->map)
      mtl_resource_set_label(bo->map, label);
}
