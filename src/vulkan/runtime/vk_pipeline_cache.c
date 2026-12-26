/*
 * Copyright © 2021 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#include "vk_pipeline_cache.h"

#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_device.h"
#include "vk_log.h"
#include "vk_physical_device.h"

#include "compiler/nir/nir_serialize.h"

#include "util/blob.h"
#include "util/u_debug.h"
#include "util/disk_cache.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "c11/threads.h"
#include "util/disk_cache_os.h"
#include <stdlib.h>
#include "util/os_time.h"
#ifdef __APPLE__
#include <mach/mach.h>
#include <malloc/malloc.h>
#endif

#define vk_pipeline_cache_log(cache, ...)                                      \
   if (cache->base.client_visible)                                             \
      vk_logw(VK_LOG_OBJS(cache), __VA_ARGS__)

static struct disk_cache *
get_disk_cache(const struct vk_pipeline_cache *cache)
{
   if (cache->disk_cache)
      return cache->disk_cache;

   return cache->base.device->physical->disk_cache;
}

/* Only a real disk-cache transaction may discard the reusable MSL.
 * Size queries, pipeline binaries and debug round trips use the same
 * serializer. Scope the opt-in to this thread and the exact stream. */
static _Thread_local const void *disk_io_stream;
static once_flag disk_config_once = ONCE_FLAG_INIT;
static uint32_t sentinel_bytes = 131072;
static once_flag auto_prune_once = ONCE_FLAG_INIT;
static bool auto_prune_enabled = true;
static int64_t total_object_cache_entries = 0;

#define KK_AUTO_PRUNE_INSERTS 512u
#define KK_AUTO_PRUNE_MIN_ENTRIES 64u
#define KK_AUTO_PRUNE_INTERVAL_NS (30LL * 1000000000LL)

static void
init_auto_prune(void)
{
   const char *env = getenv("KK_AUTO_PRUNE");
   if (env && env[0] == '0' && env[1] == '\0')
      auto_prune_enabled = false;
}

static uint64_t
kk_pc_phys_footprint_mb(void)
{
#ifdef __APPLE__
   task_vm_info_data_t vminfo;
   mach_msg_type_number_t vmcount = TASK_VM_INFO_COUNT;
   if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vminfo, &vmcount) == KERN_SUCCESS)
      return (uint64_t)(vminfo.phys_footprint / (1024ULL * 1024ULL));
#endif
   return 0;
}

uint64_t
vk_pipeline_cache_total_entries(void)
{
   int64_t v = __atomic_load_n(&total_object_cache_entries, __ATOMIC_RELAXED);
   return v > 0 ? (uint64_t)v : 0;
}

static void
init_disk_config(void)
{
   const char *env = getenv("MADEIRA_KK_PC_SENTINEL_BYTES");
   if (env && *env) {
      char *end;
      unsigned long value = strtoul(env, &end, 0);
      if (end != env && !*end && value <= 4UL * 1024UL * 1024UL)
         sentinel_bytes = (uint32_t)value;
   }
}

static bool
use_disk_cache(const struct vk_pipeline_cache *cache)
{
   call_once(&disk_config_once, init_disk_config);
   struct disk_cache *disk = get_disk_cache(cache);
   return sentinel_bytes && !cache->skip_disk_cache && disk &&
          !disk->path_init_failed && disk->path;
}

bool
vk_pipeline_cache_disk_io(const void *stream)
{
   return stream && stream == disk_io_stream;
}

static const uint8_t sentinel_key[16] = {
   'K','K','D','C','A','R','C','H','V','1', 0, 0, 0, 0, 0, 1
};

static bool
vk_raw_data_cache_object_serialize(struct vk_pipeline_cache_object *object,
                                   struct blob *blob)
{
   struct vk_raw_data_cache_object *data_obj =
      container_of(object, struct vk_raw_data_cache_object, base);

   blob_write_bytes(blob, data_obj->data, data_obj->data_size);

   return true;
}

static struct vk_pipeline_cache_object *
vk_raw_data_cache_object_deserialize(struct vk_pipeline_cache *cache,
                                     const void *key_data,
                                     size_t key_size,
                                     struct blob_reader *blob)
{
   /* We consume the entire blob_reader.  Each call to ops->deserialize()
    * happens with a brand new blob reader for error checking anyway so we
    * can assume the blob consumes the entire reader and we don't need to
    * serialize the data size separately.
    */
   assert(blob->current < blob->end);
   size_t data_size = blob->end - blob->current;
   const void *data = blob_read_bytes(blob, data_size);

   struct vk_raw_data_cache_object *data_obj =
      vk_raw_data_cache_object_create(cache->base.device, key_data, key_size,
                                      data, data_size);

   return data_obj ? &data_obj->base : NULL;
}

static void
vk_raw_data_cache_object_destroy(struct vk_device *device,
                                 struct vk_pipeline_cache_object *object)
{
   struct vk_raw_data_cache_object *data_obj =
      container_of(object, struct vk_raw_data_cache_object, base);

   vk_free(&device->alloc, data_obj);
}

const struct vk_pipeline_cache_object_ops vk_raw_data_cache_object_ops = {
   .serialize = vk_raw_data_cache_object_serialize,
   .deserialize = vk_raw_data_cache_object_deserialize,
   .destroy = vk_raw_data_cache_object_destroy,
};

struct vk_raw_data_cache_object *
vk_raw_data_cache_object_create(struct vk_device *device,
                                const void *key_data, size_t key_size,
                                const void *data, size_t data_size)
{
   VK_MULTIALLOC(ma);
   VK_MULTIALLOC_DECL(&ma, struct vk_raw_data_cache_object, data_obj, 1);
   VK_MULTIALLOC_DECL_SIZE(&ma, char, obj_key_data, key_size);
   VK_MULTIALLOC_DECL_SIZE(&ma, char, obj_data, data_size);

   if (!vk_multialloc_alloc(&ma, &device->alloc,
                            VK_SYSTEM_ALLOCATION_SCOPE_DEVICE))
      return NULL;

   vk_pipeline_cache_object_init(device, &data_obj->base,
                                 &vk_raw_data_cache_object_ops,
                                 obj_key_data, key_size);
   data_obj->data = obj_data;
   data_obj->data_size = data_size;

   memcpy(obj_key_data, key_data, key_size);
   memcpy(obj_data, data, data_size);

   return data_obj;
}

static bool
object_keys_equal(const void *void_a, const void *void_b)
{
   const struct vk_pipeline_cache_object *a = void_a, *b = void_b;
   if (a->key_size != b->key_size)
      return false;

   return memcmp(a->key_data, b->key_data, a->key_size) == 0;
}

static uint32_t
object_key_hash(const void *void_object)
{
   const struct vk_pipeline_cache_object *object = void_object;
   return _mesa_hash_data(object->key_data, object->key_size);
}

static void
vk_pipeline_cache_lock(struct vk_pipeline_cache *cache)
{

   if (!(cache->flags & VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT))
      simple_mtx_lock(&cache->lock);
}

static void
vk_pipeline_cache_unlock(struct vk_pipeline_cache *cache)
{
   if (!(cache->flags & VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT))
      simple_mtx_unlock(&cache->lock);
}

/* cache->lock must be held when calling */
static void
vk_pipeline_cache_remove_object(struct vk_pipeline_cache *cache,
                                uint32_t hash,
                                struct vk_pipeline_cache_object *object)
{
   struct set_entry *entry =
      _mesa_set_search_pre_hashed(cache->object_cache, hash, object);
   if (entry && entry->key == (const void *)object) {
      /* Drop the reference owned by the cache */
      if (!cache->weak_ref)
         vk_pipeline_cache_object_unref(cache->base.device, object);

      _mesa_set_remove(cache->object_cache, entry);
      __atomic_fetch_sub(&total_object_cache_entries, 1, __ATOMIC_RELAXED);
   }
}

static inline struct vk_pipeline_cache_object *
vk_pipeline_cache_object_weak_ref(struct vk_pipeline_cache *cache,
                                  struct vk_pipeline_cache_object *object)
{
   assert(!object->weak_owner);
   p_atomic_set(&object->weak_owner, cache);
   return object;
}

void
vk_pipeline_cache_object_unref(struct vk_device *device, struct vk_pipeline_cache_object *object)
{
   assert(object && p_atomic_read(&object->ref_cnt) >= 1);

   struct vk_pipeline_cache *weak_owner = p_atomic_read(&object->weak_owner);
   if (!weak_owner) {
      if (p_atomic_dec_zero(&object->ref_cnt))
         object->ops->destroy(device, object);
   } else {
      vk_pipeline_cache_lock(weak_owner);
      bool destroy = p_atomic_dec_zero(&object->ref_cnt);
      if (destroy) {
         uint32_t hash = object_key_hash(object);
         vk_pipeline_cache_remove_object(weak_owner, hash, object);
      }
      vk_pipeline_cache_unlock(weak_owner);
      if (destroy)
         object->ops->destroy(device, object);
   }
}

static bool
vk_pipeline_cache_object_serialize(struct vk_pipeline_cache *cache,
                                   struct vk_pipeline_cache_object *object,
                                   struct blob *blob, uint32_t *data_size)
{
   if (object->ops->serialize == NULL)
      return false;

   assert(blob->size == align64(blob->size, VK_PIPELINE_CACHE_BLOB_ALIGN));
   size_t start = blob->size;

   /* Special case for if we're writing to a NULL blob (just to get the size)
    * and we already know the data size of the allocation.  This should make
    * the first GetPipelineCacheData() call to get the data size faster in the
    * common case where a bunch of our objects were loaded from a previous
    * cache or where we've already serialized the cache once.
    */
   if (blob->data == NULL && blob->fixed_allocation) {
      *data_size = p_atomic_read(&object->data_size);
      if (*data_size > 0) {
         blob_write_bytes(blob, NULL, *data_size);
         return true;
      }
   }

   if (!object->ops->serialize(object, blob)) {
      vk_pipeline_cache_log(cache, "Failed to serialize pipeline cache object");
      return false;
   }

   size_t size = blob->size - start;
   if (size > UINT32_MAX) {
      vk_pipeline_cache_log(cache, "Skipping giant (4 GiB or larger) object");
      return false;
   }

   if (blob->out_of_memory) {
      vk_pipeline_cache_log(cache,
                            "Insufficient memory for pipeline cache data");
      return false;
   }

   *data_size = (uint32_t)size;
   p_atomic_set(&object->data_size, *data_size);

   return true;
}

static struct vk_pipeline_cache_object *
vk_pipeline_cache_object_deserialize(struct vk_pipeline_cache *cache,
                                     const void *key_data, uint32_t key_size,
                                     const void *data, size_t data_size,
                                     const struct vk_pipeline_cache_object_ops *ops)
{
   if (ops == NULL)
      ops = &vk_raw_data_cache_object_ops;

   if (unlikely(ops->deserialize == NULL)) {
      vk_pipeline_cache_log(cache,
                            "Pipeline cache object cannot be deserialized");
      return NULL;
   }

   struct blob_reader reader;
   blob_reader_init(&reader, data, data_size);

   const void *saved = disk_io_stream;
   disk_io_stream = use_disk_cache(cache) ? &reader : NULL;
   struct vk_pipeline_cache_object *object =
      ops->deserialize(cache, key_data, key_size, &reader);
   disk_io_stream = saved;

   if (object == NULL)
      return NULL;

   assert(reader.current == reader.end && !reader.overrun);
   assert(object->ops == ops);
   assert(object->ref_cnt == 1);
   assert(object->key_size == key_size);
   assert(memcmp(object->key_data, key_data, key_size) == 0);

   return object;
}

static struct vk_pipeline_cache_object *
vk_pipeline_cache_insert_object(struct vk_pipeline_cache *cache,
                                struct vk_pipeline_cache_object *object)
{
   assert(object->ops != NULL);

   if (!cache->has_object_cache)
      return object;

   uint32_t hash = object_key_hash(object);

   vk_pipeline_cache_lock(cache);
   bool found = false;
   struct set_entry *entry = _mesa_set_search_or_add_pre_hashed(
       cache->object_cache, hash, object, &found);

   struct vk_pipeline_cache_object *result = NULL;
   /* add reference to either the found or inserted object */
   if (found) {
       struct vk_pipeline_cache_object *found_object = (void *)entry->key;
       if (found_object->ops != object->ops) {
          /* The found object in the cache isn't fully formed. Replace it. */
          assert(!cache->weak_ref);
          assert(found_object->ops == &vk_raw_data_cache_object_ops);
          assert(object->ref_cnt == 1);
          entry->key = object;
          object = found_object;
       }

      result = vk_pipeline_cache_object_ref((void *)entry->key);
   } else {
      result = object;
      __atomic_fetch_add(&total_object_cache_entries, 1, __ATOMIC_RELAXED);
      if (!cache->weak_ref) {
         cache->inserts_since_prune++;
         vk_pipeline_cache_object_ref(result);
      } else {
         vk_pipeline_cache_object_weak_ref(cache, result);
      }
   }
   vk_pipeline_cache_unlock(cache);

   if (found) {
      vk_pipeline_cache_object_unref(cache->base.device, object);
   }
   return result;
}

/* cache->lock must be held when calling. */
static struct set *
vk_pipeline_cache_swap_prune_locked(struct vk_pipeline_cache *cache,
                                    int64_t now_ns)
{
   struct set *fresh = _mesa_set_create(NULL, object_key_hash, object_keys_equal);
   if (fresh == NULL)
      return NULL;
   struct set *old = cache->object_cache;
   if (old != NULL && old->entries > 0)
      __atomic_fetch_sub(&total_object_cache_entries,
                         (int64_t)old->entries, __ATOMIC_RELAXED);
   cache->object_cache = fresh;
   cache->last_prune_ns = now_ns;
   cache->inserts_since_prune = 0;
   return old;
}

static void
vk_pipeline_cache_finish_prune(struct vk_pipeline_cache *cache,
                               struct set *prune_set,
                               uint64_t phys_before,
                               const char *reason,
                               int pdata_flag)
{
   uint32_t dropped = prune_set->entries;
   set_foreach(prune_set, entry) {
      vk_pipeline_cache_object_unref(cache->base.device, (void *)entry->key);
   }
   _mesa_set_destroy(prune_set, NULL);
   uint64_t phys_after = phys_before;
#ifdef __APPLE__
   malloc_zone_pressure_relief(NULL, 0);
   phys_after = kk_pc_phys_footprint_mb();
#endif
   fprintf(stderr,
           "[kk-mem] pruned pipeline cache: dropped=%u phys=%llu->%lluMB (pData=%d reason=%s)\n",
           dropped, (unsigned long long)phys_before,
           (unsigned long long)phys_after, pdata_flag, reason);
}

static void
vk_pipeline_cache_maybe_auto_prune(struct vk_pipeline_cache *cache)
{
   call_once(&auto_prune_once, init_auto_prune);
   if (!auto_prune_enabled || cache == NULL || cache->weak_ref ||
       !cache->has_object_cache || !use_disk_cache(cache))
      return;

   static int64_t last_pressure_sample_ns = 0;
   static uint64_t cached_pressure_mb = 0;
   int64_t now_ns = os_time_get_nano();
   int64_t last_sample = __atomic_load_n(&last_pressure_sample_ns, __ATOMIC_RELAXED);
   uint64_t phys_sampled = __atomic_load_n(&cached_pressure_mb, __ATOMIC_RELAXED);
   if (now_ns - last_sample >= 1000000000LL &&
       __atomic_compare_exchange_n(&last_pressure_sample_ns, &last_sample,
                                   now_ns, false, __ATOMIC_RELAXED,
                                   __ATOMIC_RELAXED)) {
      phys_sampled = kk_pc_phys_footprint_mb();
      __atomic_store_n(&cached_pressure_mb, phys_sampled, __ATOMIC_RELAXED);
   }

   struct set *prune_set = NULL;
   uint64_t phys_before = 0;
   const char *reason = NULL;

   vk_pipeline_cache_lock(cache);
   if (cache->object_cache != NULL && cache->object_cache->entries > 0) {
      uint32_t entries = cache->object_cache->entries;
      if (cache->inserts_since_prune >= KK_AUTO_PRUNE_INSERTS) {
         reason = "auto-count";
      } else if (entries >= KK_AUTO_PRUNE_MIN_ENTRIES &&
                 (now_ns - cache->last_prune_ns) >= KK_AUTO_PRUNE_INTERVAL_NS) {
         reason = "auto-time";
      } else if (entries >= 512 &&
                 (now_ns - cache->last_prune_ns) > 15LL * 1000000000LL &&
                 phys_sampled > 6500) {
         phys_before = phys_sampled;
         reason = "auto-pressure";
      }
      if (reason != NULL)
         prune_set = vk_pipeline_cache_swap_prune_locked(cache, now_ns);
   }
   vk_pipeline_cache_unlock(cache);

   if (prune_set != NULL) {
      if (phys_before == 0)
         phys_before = kk_pc_phys_footprint_mb();
      vk_pipeline_cache_finish_prune(cache, prune_set, phys_before, reason, 0);
   }
}

struct vk_pipeline_cache_object *
vk_pipeline_cache_lookup_object(struct vk_pipeline_cache *cache,
                                const void *key_data, size_t key_size,
                                const struct vk_pipeline_cache_object_ops *ops,
                                bool *cache_hit)
{
   assert(key_size <= UINT32_MAX);
   assert(ops != NULL);

   if (cache_hit != NULL)
      *cache_hit = false;

   struct vk_pipeline_cache_object key = {
      .key_data = key_data,
      .key_size = key_size,
   };
   uint32_t hash = object_key_hash(&key);

   struct vk_pipeline_cache_object *object = NULL;

   if (cache != NULL && cache->has_object_cache) {
      vk_pipeline_cache_lock(cache);
      struct set_entry *entry =
         _mesa_set_search_pre_hashed(cache->object_cache, hash, &key);
      if (entry) {
         object = vk_pipeline_cache_object_ref((void *)entry->key);
         if (cache_hit != NULL)
            *cache_hit = true;
      }
      vk_pipeline_cache_unlock(cache);
   }

   if (object == NULL) {
      struct disk_cache *disk_cache = get_disk_cache(cache);
      if (!cache->skip_disk_cache && disk_cache && cache->has_object_cache) {
         cache_key cache_key;
         disk_cache_compute_key(disk_cache, key_data, key_size, cache_key);

         size_t data_size;
         uint8_t *data = disk_cache_get(disk_cache, cache_key, &data_size);
         if (data) {
            object = vk_pipeline_cache_object_deserialize(cache,
                                                          key_data, key_size,
                                                          data, data_size,
                                                          ops);
            free(data);
            if (object != NULL) {
               object = vk_pipeline_cache_insert_object(cache, object);
               vk_pipeline_cache_maybe_auto_prune(cache);
               return object;
            }

            /* Deserialization failed, there is likely an issue with the disk
             * cache entry, just remove it.
             */
            disk_cache_remove(disk_cache, cache_key);
         }
      }

      /* No disk cache or not found in the disk cache */
      return NULL;
   }

   if (object->ops == &vk_raw_data_cache_object_ops &&
       ops != &vk_raw_data_cache_object_ops) {
      /* The object isn't fully formed yet and we need to deserialize it into
       * a real object before it can be used.
       */
      struct vk_raw_data_cache_object *data_obj =
         container_of(object, struct vk_raw_data_cache_object, base);

      struct vk_pipeline_cache_object *real_object =
         vk_pipeline_cache_object_deserialize(cache,
                                              data_obj->base.key_data,
                                              data_obj->base.key_size,
                                              data_obj->data,
                                              data_obj->data_size, ops);
      if (real_object == NULL) {
         vk_pipeline_cache_log(cache,
                               "Deserializing pipeline cache object failed");

         vk_pipeline_cache_lock(cache);
         vk_pipeline_cache_remove_object(cache, hash, object);
         vk_pipeline_cache_unlock(cache);
         vk_pipeline_cache_object_unref(cache->base.device, object);
         return NULL;
      }

      vk_pipeline_cache_object_unref(cache->base.device, object);
      object = vk_pipeline_cache_insert_object(cache, real_object);
      vk_pipeline_cache_maybe_auto_prune(cache);
   }

   assert(object->ops == ops);

   return object;
}

struct vk_pipeline_cache_object *
vk_pipeline_cache_add_object(struct vk_pipeline_cache *cache,
                             struct vk_pipeline_cache_object *object)
{
   struct vk_pipeline_cache_object *inserted =
       vk_pipeline_cache_insert_object(cache, object);

   if (object == inserted) {
      /* If it wasn't in the object cache, it might not be in the disk cache
       * either.  Better try and add it.
       */

      struct disk_cache *disk_cache = get_disk_cache(cache);
      if (!cache->skip_disk_cache && object->ops->serialize && disk_cache) {
         struct blob blob;
         blob_init(&blob);

         const void *saved = disk_io_stream;
         disk_io_stream = use_disk_cache(cache) ? &blob : NULL;
         bool serialized = object->ops->serialize(object, &blob);
         disk_io_stream = saved;
         if (serialized && !blob.out_of_memory) {
            cache_key cache_key;
            disk_cache_compute_key(disk_cache, object->key_data,
                                   object->key_size, cache_key);

            disk_cache_put(disk_cache, cache_key, blob.data, blob.size, NULL);
         }

         blob_finish(&blob);
      }
   }

   vk_pipeline_cache_maybe_auto_prune(cache);
   return inserted;
}

void
vk_pipeline_cache_drop_object(struct vk_pipeline_cache *cache,
                              struct vk_pipeline_cache_object *object)
{
   /* When the disk cache holds the serialized copy, evict large transient
    * objects (such as precompiled NIR blobs) from the strong in-memory cache.
    * The caller keeps its own reference until compilation finishes. */
   if (cache == NULL || cache->weak_ref || !use_disk_cache(cache) ||
       object == NULL)
      return;

   uint32_t hash = object_key_hash(object);
   vk_pipeline_cache_lock(cache);
   if (cache->object_cache)
      vk_pipeline_cache_remove_object(cache, hash, object);
   vk_pipeline_cache_unlock(cache);
}

struct vk_pipeline_cache_object *
vk_pipeline_cache_create_and_insert_object(struct vk_pipeline_cache *cache,
                                           const void *key_data, uint32_t key_size,
                                           const void *data, size_t data_size,
                                           const struct vk_pipeline_cache_object_ops *ops)
{
   struct disk_cache *disk_cache = get_disk_cache(cache);
   if (!cache->skip_disk_cache && disk_cache) {
      cache_key cache_key;
      disk_cache_compute_key(disk_cache, key_data, key_size, cache_key);
      disk_cache_put(disk_cache, cache_key, data, data_size, NULL);
   }

   struct vk_pipeline_cache_object *object =
       vk_pipeline_cache_object_deserialize(cache, key_data, key_size, data,
                                            data_size, ops);

   if (object) {
      object = vk_pipeline_cache_insert_object(cache, object);
      vk_pipeline_cache_maybe_auto_prune(cache);
   }

   return object;
}

nir_shader *
vk_pipeline_cache_lookup_nir(struct vk_pipeline_cache *cache,
                             const void *key_data, size_t key_size,
                             const struct nir_shader_compiler_options *nir_options,
                             bool *cache_hit, void *mem_ctx)
{
   struct vk_pipeline_cache_object *object =
      vk_pipeline_cache_lookup_object(cache, key_data, key_size,
                                      &vk_raw_data_cache_object_ops,
                                      cache_hit);
   if (object == NULL)
      return NULL;

   struct vk_raw_data_cache_object *data_obj =
      container_of(object, struct vk_raw_data_cache_object, base);

   struct blob_reader blob;
   blob_reader_init(&blob, data_obj->data, data_obj->data_size);

   nir_shader *nir = nir_deserialize(mem_ctx, nir_options, &blob);
   vk_pipeline_cache_object_unref(cache->base.device, object);

   if (blob.overrun) {
      ralloc_free(nir);
      return NULL;
   }

   return nir;
}

void
vk_pipeline_cache_add_nir(struct vk_pipeline_cache *cache,
                          const void *key_data, size_t key_size,
                          const nir_shader *nir)
{
   struct blob blob;
   blob_init(&blob);

   nir_serialize(&blob, nir, false);
   if (blob.out_of_memory) {
      vk_pipeline_cache_log(cache, "Ran out of memory serializing NIR shader");
      blob_finish(&blob);
      return;
   }

   struct vk_raw_data_cache_object *data_obj =
      vk_raw_data_cache_object_create(cache->base.device,
                                      key_data, key_size,
                                      blob.data, blob.size);
   blob_finish(&blob);
   if (data_obj == NULL) {
      vk_pipeline_cache_log(cache, "Ran out of memory creating NIR shader");
      return;
   }

   struct vk_pipeline_cache_object *cached =
      vk_pipeline_cache_add_object(cache, &data_obj->base);
   vk_pipeline_cache_drop_object(cache, cached);
   vk_pipeline_cache_object_unref(cache->base.device, cached);
}

static int32_t
find_type_for_ops(const struct vk_physical_device *pdevice,
                  const struct vk_pipeline_cache_object_ops *ops)
{
   const struct vk_pipeline_cache_object_ops *const *import_ops =
      pdevice->pipeline_cache_import_ops;

   if (import_ops == NULL)
      return -1;

   for (int32_t i = 0; import_ops[i]; i++) {
      if (import_ops[i] == ops)
         return i;
   }

   return -1;
}

static const struct vk_pipeline_cache_object_ops *
find_ops_for_type(const struct vk_physical_device *pdevice,
                  int32_t type)
{
   const struct vk_pipeline_cache_object_ops *const *import_ops =
      pdevice->pipeline_cache_import_ops;

   if (import_ops == NULL || type < 0)
      return NULL;

   for (int32_t i = 0; import_ops[i]; i++) {
      if (i == type)
         return import_ops[i];
   }
   return NULL;
}

static void
vk_pipeline_cache_load(struct vk_pipeline_cache *cache,
                       const void *data, size_t size)
{
   struct blob_reader blob;
   blob_reader_init(&blob, data, size);

   struct vk_pipeline_cache_header header;
   blob_copy_bytes(&blob, &header, sizeof(header));
   uint32_t count = blob_read_uint32(&blob);
   if (blob.overrun)
      return;

   if (memcmp(&header, &cache->header, sizeof(header)) != 0)
      return;

   for (uint32_t i = 0; i < count; i++) {
      int32_t type = blob_read_uint32(&blob);
      uint32_t key_size = blob_read_uint32(&blob);
      uint32_t data_size = blob_read_uint32(&blob);
      const void *key_data = blob_read_bytes(&blob, key_size);
      blob_reader_align(&blob, VK_PIPELINE_CACHE_BLOB_ALIGN);
      const void *data = blob_read_bytes(&blob, data_size);
      if (blob.overrun)
         break;

      const struct vk_pipeline_cache_object_ops *ops =
         find_ops_for_type(cache->base.device->physical, type);
      /* Mesa also uses type -1 to defer decoding ordinary raw objects. */
      if ((type == -1 && key_size == sizeof(sentinel_key) &&
           !memcmp(key_data, sentinel_key, sizeof(sentinel_key))) ||
          (ops == NULL && type != -1))
         continue;

      struct vk_pipeline_cache_object *object =
         vk_pipeline_cache_create_and_insert_object(cache, key_data, key_size,
                                                    data, data_size, ops);

      if (object == NULL) {
         vk_pipeline_cache_log(cache, "Failed to load pipeline cache object");
         continue;
      }

      vk_pipeline_cache_object_unref(cache->base.device, object);
   }
}

struct vk_pipeline_cache *
vk_pipeline_cache_create(struct vk_device *device,
                         const struct vk_pipeline_cache_create_info *info,
                         const VkAllocationCallbacks *pAllocator)
{
   static const struct VkPipelineCacheCreateInfo default_create_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
   };
   struct vk_pipeline_cache *cache;

   const struct VkPipelineCacheCreateInfo *pCreateInfo =
      info->pCreateInfo != NULL ? info->pCreateInfo : &default_create_info;

   assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO);

   cache = vk_object_zalloc(device, pAllocator, sizeof(*cache),
                            VK_OBJECT_TYPE_PIPELINE_CACHE);
   if (cache == NULL)
      return NULL;

   cache->flags = pCreateInfo->flags;
   cache->weak_ref = info->weak_ref;
#ifndef ENABLE_SHADER_CACHE
   cache->skip_disk_cache = true;
#else
   cache->skip_disk_cache = info->skip_disk_cache;
   cache->disk_cache = info->disk_cache;
#endif

   struct VkPhysicalDeviceProperties pdevice_props;
   device->physical->dispatch_table.GetPhysicalDeviceProperties(
      vk_physical_device_to_handle(device->physical), &pdevice_props);

   cache->header = (struct vk_pipeline_cache_header) {
      .header_size = sizeof(struct vk_pipeline_cache_header),
      .header_version = VK_PIPELINE_CACHE_HEADER_VERSION_ONE,
      .vendor_id = pdevice_props.vendorID,
      .device_id = pdevice_props.deviceID,
   };
   memcpy(cache->header.uuid, pdevice_props.pipelineCacheUUID, VK_UUID_SIZE);

   simple_mtx_init(&cache->lock, mtx_plain);
   cache->last_prune_ns = os_time_get_nano();

   if (info->force_enable ||
       debug_get_bool_option("VK_ENABLE_PIPELINE_CACHE", true)) {
      cache->object_cache = _mesa_set_create(NULL, object_key_hash,
                                             object_keys_equal);
   }

   cache->has_object_cache = cache->object_cache != NULL;
   if (cache->object_cache && pCreateInfo->initialDataSize > 0) {
      vk_pipeline_cache_load(cache, pCreateInfo->pInitialData,
                             pCreateInfo->initialDataSize);
   }

   return cache;
}

void
vk_pipeline_cache_destroy(struct vk_pipeline_cache *cache,
                          const VkAllocationCallbacks *pAllocator)
{
   if (cache->object_cache) {
      if (cache->object_cache->entries > 0)
         __atomic_fetch_sub(&total_object_cache_entries,
                            (int64_t)cache->object_cache->entries,
                            __ATOMIC_RELAXED);
      if (!cache->weak_ref) {
         set_foreach(cache->object_cache, entry) {
            vk_pipeline_cache_object_unref(cache->base.device, (void *)entry->key);
         }
      } else {
         assert(cache->object_cache->entries == 0);
      }
      _mesa_set_destroy(cache->object_cache, NULL);
   }
   simple_mtx_destroy(&cache->lock);
   vk_object_free(cache->base.device, pAllocator, cache);
}

VKAPI_ATTR VkResult VKAPI_CALL
vk_common_CreatePipelineCache(VkDevice _device,
                              const VkPipelineCacheCreateInfo *pCreateInfo,
                              const VkAllocationCallbacks *pAllocator,
                              VkPipelineCache *pPipelineCache)
{
   VK_FROM_HANDLE(vk_device, device, _device);
   struct vk_pipeline_cache *cache;

   struct vk_pipeline_cache_create_info info = {
      .pCreateInfo = pCreateInfo,
      .skip_disk_cache = device->disable_internal_cache,
   };
   cache = vk_pipeline_cache_create(device, &info, pAllocator);
   if (cache == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   *pPipelineCache = vk_pipeline_cache_to_handle(cache);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
vk_common_DestroyPipelineCache(VkDevice device,
                               VkPipelineCache pipelineCache,
                               const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(vk_pipeline_cache, cache, pipelineCache);

   if (cache == NULL)
      return;

   assert(cache->base.device == vk_device_from_handle(device));
   vk_pipeline_cache_destroy(cache, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL
vk_common_GetPipelineCacheData(VkDevice _device,
                               VkPipelineCache pipelineCache,
                               size_t *pDataSize,
                               void *pData)
{
   VK_FROM_HANDLE(vk_device, device, _device);
   VK_FROM_HANDLE(vk_pipeline_cache, cache, pipelineCache);

   struct blob blob;
   if (pData) {
      blob_init_fixed(&blob, pData, *pDataSize);
   } else {
      blob_init_fixed(&blob, NULL, SIZE_MAX);
   }

   if (pData && *pDataSize < sizeof(cache->header) + sizeof(uint32_t)) {
      if (*pDataSize >= sizeof(cache->header)) {
         memcpy(pData, &cache->header, sizeof(cache->header));
         *pDataSize = sizeof(cache->header);
      } else {
         *pDataSize = 0;
      }
      blob_finish(&blob);
      return VK_INCOMPLETE;
   }
   blob_write_bytes(&blob, &cache->header, sizeof(cache->header));

   uint32_t count = 0;
   intptr_t count_offset = blob_reserve_uint32(&blob);
   if (count_offset < 0) {
      *pDataSize = 0;
      blob_finish(&blob);
      return VK_INCOMPLETE;
   }

   vk_pipeline_cache_lock(cache);

   VkResult result = VK_SUCCESS;
   if (use_disk_cache(cache)) {
      /* A complete opaque marker tells clients which require a non-empty
       * cache that the actual pipelines live on disk. A short write must
       * still produce a loadable prefix and must not trigger a save prune. */
      const size_t required =
         align64(blob.size + 3 * sizeof(uint32_t) + sizeof(sentinel_key),
                 VK_PIPELINE_CACHE_BLOB_ALIGN) + sentinel_bytes;
      if (pData && *pDataSize < required) {
         vk_pipeline_cache_unlock(cache);
         blob_overwrite_uint32(&blob, count_offset, 0);
         *pDataSize = blob.size;
         blob_finish(&blob);
         return VK_INCOMPLETE;
      }

      /* Swap strong references under the per-cache lock, unref outside. */
      struct set *prune_set = NULL;
      uint64_t phys_before = kk_pc_phys_footprint_mb();
      int64_t last_prune_ns = cache->last_prune_ns;
      int64_t now_ns = os_time_get_nano();
      bool want_prune = !cache->weak_ref && cache->object_cache != NULL &&
                        cache->object_cache->entries > 0 &&
                        ((pData != NULL && (now_ns - last_prune_ns) > 5LL * 1000000000LL) ||
                         (phys_before > 6500 && cache->object_cache->entries >= 512 &&
                          (now_ns - last_prune_ns) > 15LL * 1000000000LL));
      if (want_prune)
         prune_set = vk_pipeline_cache_swap_prune_locked(cache, now_ns);
      vk_pipeline_cache_unlock(cache);

      if (prune_set != NULL) {
         vk_pipeline_cache_finish_prune(cache, prune_set, phys_before,
                                        pData != NULL ? "save" : "pressure",
                                        pData != NULL);
      } else if (pData != NULL) {
#ifdef __APPLE__
         malloc_zone_pressure_relief(NULL, 0);
#endif
      }

      blob_write_uint32(&blob, (uint32_t)-1);
      blob_write_uint32(&blob, (uint32_t)sizeof(sentinel_key));
      blob_write_uint32(&blob, sentinel_bytes);
      blob_write_bytes(&blob, sentinel_key, sizeof(sentinel_key));
      blob_align(&blob, VK_PIPELINE_CACHE_BLOB_ALIGN);
      intptr_t payload = blob_reserve_bytes(&blob, sentinel_bytes);
      if (payload >= 0 && blob.data) {
         static const char label[] = "KK_DISK_CACHE_ACTIVE_V1";
         memset(blob.data + payload, 0, sentinel_bytes);
         memcpy(blob.data + payload, label, MIN2(sentinel_bytes, sizeof(label) - 1));
      }

      static uint32_t fast_pc_logs;
      static uint32_t fast_pc_data_logs;
      uint32_t n = p_atomic_inc_return(&fast_pc_logs);
      uint32_t nd = pData != NULL ? p_atomic_inc_return(&fast_pc_data_logs) : 0u;
      if (n <= 5u || (pData != NULL && nd <= 20u) || (n % 50u) == 0u) {
         fprintf(stderr,
                 "[kk-mem] GetPipelineCacheData fast sentinel #%u (pData=%p data_n=%u in=%zu out=%zu)\n",
                 n, pData, nd, pData ? *pDataSize : 0, blob.size);
      }
      if (blob.out_of_memory) {
         *pDataSize = 0;
         blob_finish(&blob);
         return VK_INCOMPLETE;
      }
      blob_overwrite_uint32(&blob, count_offset, 1);
      *pDataSize = blob.size;
      blob_finish(&blob);
      return VK_SUCCESS;
   }

   if (cache->object_cache != NULL) {
      set_foreach(cache->object_cache, entry) {
         struct vk_pipeline_cache_object *object = (void *)entry->key;

         if (object->ops->serialize == NULL)
            continue;

         size_t blob_size_save = blob.size;

         int32_t type = find_type_for_ops(device->physical, object->ops);
         blob_write_uint32(&blob, type);
         blob_write_uint32(&blob, object->key_size);
         intptr_t data_size_resv = blob_reserve_uint32(&blob);
         blob_write_bytes(&blob, object->key_data, object->key_size);

         if (!blob_align(&blob, VK_PIPELINE_CACHE_BLOB_ALIGN)) {
            result = VK_INCOMPLETE;
            break;
         }

         uint32_t data_size;
         if (!vk_pipeline_cache_object_serialize(cache, object,
                                                 &blob, &data_size)) {
            blob.size = blob_size_save;
            if (blob.out_of_memory) {
               result = VK_INCOMPLETE;
               break;
            }

            /* Failed for some other reason; keep going */
            continue;
         }

         /* vk_pipeline_cache_object_serialize should have failed */
         assert(!blob.out_of_memory);

         assert(data_size_resv >= 0);
         blob_overwrite_uint32(&blob, data_size_resv, data_size);

         count++;
      }
   }

   vk_pipeline_cache_unlock(cache);

   blob_overwrite_uint32(&blob, count_offset, count);

   *pDataSize = blob.size;

   blob_finish(&blob);

   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
vk_common_MergePipelineCaches(VkDevice _device,
                              VkPipelineCache dstCache,
                              uint32_t srcCacheCount,
                              const VkPipelineCache *pSrcCaches)
{
   VK_FROM_HANDLE(vk_pipeline_cache, dst, dstCache);
   VK_FROM_HANDLE(vk_device, device, _device);
   assert(dst->base.device == device);
   assert(!dst->weak_ref);

   if (!dst->has_object_cache)
      return VK_SUCCESS;

   vk_pipeline_cache_lock(dst);

   for (uint32_t i = 0; i < srcCacheCount; i++) {
      VK_FROM_HANDLE(vk_pipeline_cache, src, pSrcCaches[i]);
      assert(src->base.device == device);

      if (!src->has_object_cache)
         continue;

      assert(src != dst);
      if (src == dst)
         continue;

      vk_pipeline_cache_lock(src);

      set_foreach(src->object_cache, src_entry) {
         struct vk_pipeline_cache_object *src_object = (void *)src_entry->key;

         bool found_in_dst = false;
         struct set_entry *dst_entry =
            _mesa_set_search_or_add_pre_hashed(dst->object_cache,
                                               src_entry->hash,
                                               src_object, &found_in_dst);
         if (found_in_dst) {
            struct vk_pipeline_cache_object *dst_object = (void *)dst_entry->key;
            if (dst_object->ops == &vk_raw_data_cache_object_ops &&
                src_object->ops != &vk_raw_data_cache_object_ops) {
               /* Even though dst has the object, it only has the blob version
                * which isn't as useful.  Replace it with the real object.
                */
               vk_pipeline_cache_object_unref(device, dst_object);
               dst_entry->key = vk_pipeline_cache_object_ref(src_object);
            }
         } else {
            /* We inserted src_object in dst so it needs a reference */
            assert(dst_entry->key == (const void *)src_object);
            __atomic_fetch_add(&total_object_cache_entries, 1, __ATOMIC_RELAXED);
            dst->inserts_since_prune++;
            vk_pipeline_cache_object_ref(src_object);
         }
      }

      vk_pipeline_cache_unlock(src);
   }

   vk_pipeline_cache_unlock(dst);
   vk_pipeline_cache_maybe_auto_prune(dst);

   return VK_SUCCESS;
}
