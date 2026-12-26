/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include <CommonCrypto/CommonDigest.h>
#include <mach/mach.h>
#include <malloc/malloc.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include "mtl_compiler.h"
#include "mtl_format.h"

#import <Foundation/Foundation.h>
#import <objc/runtime.h>

#include <Metal/MTL4Archive.h>
#include <Metal/MTL4Compiler.h>
#include <Metal/MTL4ComputePipeline.h>
#include <Metal/MTL4LibraryDescriptor.h>
#include <Metal/MTL4LibraryFunctionDescriptor.h>
#include <Metal/MTL4PipelineDataSetSerializer.h>
#include <Metal/MTL4RenderPipeline.h>
#include <Metal/MTLDevice.h>

static uint64_t
kk_now_ns(void)
{
   return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static uint64_t g_cached_phys_mb = 0;

static uint64_t
kk_phys_footprint_mb(void)
{
   task_vm_info_data_t info;
   mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
   if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) !=
       KERN_SUCCESS)
      return 0;
   uint64_t mb = (uint64_t)(info.phys_footprint / (1024ULL * 1024ULL));
   __atomic_store_n(&g_cached_phys_mb, mb, __ATOMIC_RELAXED);
   return mb;
}

static uint64_t
kk_phys_footprint_mb_throttled(uint64_t *ctr, uint64_t mask)
{
   uint64_t n = __atomic_add_fetch(ctr, 1, __ATOMIC_RELAXED);
   uint64_t cached = __atomic_load_n(&g_cached_phys_mb, __ATOMIC_RELAXED);
   if (cached == 0 || cached > 5500 || (n & mask) == 0ULL)
      return kk_phys_footprint_mb();
   return cached;
}

static pthread_once_t g_async_archive_once = PTHREAD_ONCE_INIT;
static int g_async_archive_enabled = 1;

static void
kk_async_archive_init(void)
{
   const char *env = getenv("MADEIRA_KK_ASYNC_ARCHIVE");
   g_async_archive_enabled = (env && strcmp(env, "0") == 0) ? 0 : 1;
}

static BOOL
kk_async_archive_is_enabled(void)
{
   pthread_once(&g_async_archive_once, kk_async_archive_init);
   return g_async_archive_enabled != 0;
}

static uint64_t g_lib_calls = 0;
static uint64_t g_lib_hits = 0;
static uint64_t g_lib_ns = 0;
static uint64_t g_vs_subgroup_fixed = 0;
static uint64_t g_vs_subgroup_failed = 0;

/* Bounded LRU cache for compiled id<MTLLibrary> keyed by SHA-256 of
 * (device, msl_version, math_mode, math_fp_fns, source bytes).
 * In Detroit: Become Human, >56% of pipeline calls reuse identical MSL text;
 * deduplicating MTLLibrary compilation avoids massive redundant frontend work.
 * Also optionally rotates the library MTL4Compiler every `rotateEvery` misses
 * to test/avoid per-compiler degradation around ~59k compilations. */
@interface KKLibCacheNode : NSObject {
@public
   NSData *_key;
   id<MTLLibrary> _lib;
   KKLibCacheNode *_prev;
   KKLibCacheNode *_next;
}
@end
@implementation KKLibCacheNode
- (void)dealloc
{
   [_key release];
   [_lib release];
   [super dealloc];
}
@end

static pthread_mutex_t g_lib_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static NSMutableDictionary<NSData *, KKLibCacheNode *> *g_lib_cache_map = nil;
static KKLibCacheNode *g_lib_cache_head = nil;
static KKLibCacheNode *g_lib_cache_tail = nil;
static NSUInteger g_lib_cache_count = 0;
static NSUInteger g_lib_cache_cap = 0;
static BOOL g_lib_cache_inited = NO;

static pthread_rwlock_t g_lib_comp_lock = PTHREAD_RWLOCK_INITIALIZER;
static id<MTL4Compiler> g_lib_rot_compiler = nil;
static id<MTLDevice> g_lib_rot_device = nil;
static uint64_t g_lib_rot_misses = 0;
static uint64_t g_lib_rot_count = 0;
static NSUInteger g_lib_rot_every = 0;
static BOOL g_lib_rot_inited = NO;
static uint64_t g_archive_chunks = 0;
static uint64_t (*g_pc_entries_fn)(void) = NULL;
static pthread_once_t g_mem_log_once = PTHREAD_ONCE_INIT;
static int g_mem_log_enabled = 0;
static uint64_t g_mem_log_last_ns = 0;

static void
kk_mem_log_init(void)
{
   const char *env = getenv("MADEIRA_KK_MEM_LOG");
   g_mem_log_enabled = (env && strcmp(env, "1") == 0) ? 1 : 0;
}

static void
kk_mem_log_maybe(void)
{
   pthread_once(&g_mem_log_once, kk_mem_log_init);
   if (!g_mem_log_enabled)
      return;
   uint64_t now = kk_now_ns();
   uint64_t last = __atomic_load_n(&g_mem_log_last_ns, __ATOMIC_RELAXED);
   if (last != 0 && now - last < 30ULL * 1000000000ULL)
      return;
   if (!__atomic_compare_exchange_n(&g_mem_log_last_ns, &last, now, false,
                                    __ATOMIC_RELAXED, __ATOMIC_RELAXED))
      return;
   uint64_t (*pc_fn)(void) = __atomic_load_n(&g_pc_entries_fn, __ATOMIC_ACQUIRE);
   uint64_t pc_entries = pc_fn ? pc_fn() : 0;
   pthread_mutex_lock(&g_lib_cache_lock);
   NSUInteger lib_cache = g_lib_cache_count;
   pthread_mutex_unlock(&g_lib_cache_lock);
   uint64_t chunks = __atomic_load_n(&g_archive_chunks, __ATOMIC_RELAXED);
   uint64_t lib_rot = __atomic_load_n(&g_lib_rot_count, __ATOMIC_RELAXED);
   uint64_t lib_rot_misses = __atomic_load_n(&g_lib_rot_misses, __ATOMIC_RELAXED);
   uint64_t phys = kk_phys_footprint_mb();
   malloc_statistics_t zstats = {0};
   malloc_zone_statistics(malloc_default_zone(), &zstats);
   fprintf(stderr,
           "[kk-mem] periodic: object_cache.entries=%llu lib_cache=%lu chunks=%llu lib_rot=%llu (misses=%llu) phys=%lluMB default_zone=%.1f/%.1fMB\n",
           (unsigned long long)pc_entries,
           (unsigned long)lib_cache,
           (unsigned long long)chunks,
           (unsigned long long)lib_rot,
           (unsigned long long)lib_rot_misses,
           (unsigned long long)phys,
           zstats.size_in_use / (1024.0 * 1024.0),
           zstats.size_allocated / (1024.0 * 1024.0));
}

static NSUInteger kk_env_ulong(const char *name, NSUInteger def, NSUInteger minVal, NSUInteger maxVal);

static void
kk_lib_cache_init_locked(void)
{
   if (g_lib_cache_inited)
      return;
   g_lib_cache_inited = YES;
   g_lib_cache_cap = kk_env_ulong("MADEIRA_KK_LIB_CACHE", 2048, 0, 16384);
   if (g_lib_cache_cap > 0)
      g_lib_cache_map = [[NSMutableDictionary alloc] initWithCapacity:g_lib_cache_cap];
   fprintf(stderr, "[kk-lib-cache] initialized cap=%lu\n",
           (unsigned long)g_lib_cache_cap);
}

static void
kk_lib_cache_remove_node_locked(KKLibCacheNode *node)
{
   if (node->_prev)
      node->_prev->_next = node->_next;
   else if (g_lib_cache_head == node)
      g_lib_cache_head = node->_next;
   if (node->_next)
      node->_next->_prev = node->_prev;
   else if (g_lib_cache_tail == node)
      g_lib_cache_tail = node->_prev;
   node->_prev = nil;
   node->_next = nil;
}

static void
kk_lib_cache_push_front_locked(KKLibCacheNode *node)
{
   node->_prev = nil;
   node->_next = g_lib_cache_head;
   if (g_lib_cache_head)
      g_lib_cache_head->_prev = node;
   else
      g_lib_cache_tail = node;
   g_lib_cache_head = node;
}

static NSData *
kk_lib_cache_key(uint64_t deviceID, const char *src,
                 enum mtl_language_version msl_version,
                 enum mtl_math_mode math_mode,
                 enum mtl_math_floating_point_functions math_fp_fns)
{
   uint32_t hdr[3] = {(uint32_t)msl_version, (uint32_t)math_mode,
                      (uint32_t)math_fp_fns};
   uint8_t digest[CC_SHA256_DIGEST_LENGTH];
   CC_SHA256_CTX ctx;
   CC_SHA256_Init(&ctx);
   CC_SHA256_Update(&ctx, &deviceID, sizeof(deviceID));
   CC_SHA256_Update(&ctx, hdr, sizeof(hdr));
   CC_SHA256_Update(&ctx, src, (CC_LONG)strlen(src));
   CC_SHA256_Final(digest, &ctx);
   return [NSData dataWithBytes:digest length:sizeof(digest)];
}

static NSUInteger
kk_lib_cache_effective_cap(uint64_t physMB)
{
   if (physMB > 7000)
      return 0;
   if (physMB > 6600)
      return g_lib_cache_cap > 64 ? 64 : g_lib_cache_cap;
   if (physMB > 6000)
      return g_lib_cache_cap > 256 ? 256 : g_lib_cache_cap;
   return g_lib_cache_cap;
}

static NSUInteger
kk_lib_cache_trim_locked(NSUInteger maxEntries)
{
   NSUInteger evicted = 0;
   while (g_lib_cache_count > maxEntries && g_lib_cache_tail != nil) {
      KKLibCacheNode *victim = g_lib_cache_tail;
      kk_lib_cache_remove_node_locked(victim);
      [g_lib_cache_map removeObjectForKey:victim->_key];
      g_lib_cache_count--;
      evicted++;
   }
   return evicted;
}

static id<MTLLibrary>
kk_lib_cache_lookup(NSData *key)
{
   if (key == nil)
      return nil;
   static uint64_t lookup_ctr = 0;
   BOOL checkMem = ((__atomic_add_fetch(&lookup_ctr, 1, __ATOMIC_RELAXED) & 63ULL) == 0ULL);
   uint64_t physMB = checkMem ? kk_phys_footprint_mb() : 0;
   BOOL relieved = NO;
   NSUInteger evicted = 0;
   id<MTLLibrary> lib = nil;
   pthread_mutex_lock(&g_lib_cache_lock);
   kk_lib_cache_init_locked();
   if (g_lib_cache_map != nil) {
      if (checkMem && physMB > 6000) {
         NSUInteger cap = kk_lib_cache_effective_cap(physMB);
         evicted = kk_lib_cache_trim_locked(cap);
         if (physMB > 6600)
            relieved = YES;
      }
      KKLibCacheNode *node = g_lib_cache_map[key];
      if (node != nil) {
         if (node != g_lib_cache_head) {
            kk_lib_cache_remove_node_locked(node);
            kk_lib_cache_push_front_locked(node);
         }
         lib = [node->_lib retain];
      }
   }
   pthread_mutex_unlock(&g_lib_cache_lock);
   if (evicted > 0 || relieved) {
      malloc_zone_pressure_relief(NULL, 0);
      if (evicted >= 64) {
         fprintf(stderr,
                 "[kk-lib-cache] trimmed %lu entries at phys=%lluMB\n",
                 (unsigned long)evicted, (unsigned long long)physMB);
      }
   }
   return lib;
}

static void
kk_lib_cache_store(NSData *key, id<MTLLibrary> lib)
{
   if (key == nil || lib == nil)
      return;
   static uint64_t store_ctr = 0;
   uint64_t physMB = kk_phys_footprint_mb_throttled(&store_ctr, 15ULL);
   NSUInteger evicted = 0;
   pthread_mutex_lock(&g_lib_cache_lock);
   kk_lib_cache_init_locked();
   if (g_lib_cache_map != nil && g_lib_cache_cap > 0) {
      KKLibCacheNode *existing = g_lib_cache_map[key];
      if (existing != nil) {
         if (existing != g_lib_cache_head) {
            kk_lib_cache_remove_node_locked(existing);
            kk_lib_cache_push_front_locked(existing);
         }
         pthread_mutex_unlock(&g_lib_cache_lock);
         return;
      }
      /* Keep library cache small well before the 8 GB Jetsam ceiling. */
      NSUInteger effectiveCap = kk_lib_cache_effective_cap(physMB);
      if (effectiveCap == 0) {
         evicted = kk_lib_cache_trim_locked(0);
         pthread_mutex_unlock(&g_lib_cache_lock);
         if (evicted > 0)
            malloc_zone_pressure_relief(NULL, 0);
         return;
      }
      evicted = kk_lib_cache_trim_locked(effectiveCap - 1);
      KKLibCacheNode *node = [[KKLibCacheNode alloc] init];
      node->_key = [key copy];
      node->_lib = [lib retain];
      g_lib_cache_map[node->_key] = node;
      kk_lib_cache_push_front_locked(node);
      g_lib_cache_count++;
      [node release];
   }
   pthread_mutex_unlock(&g_lib_cache_lock);
   if (evicted >= 64) {
      malloc_zone_pressure_relief(NULL, 0);
      fprintf(stderr,
              "[kk-lib-cache] store-trimmed %lu entries at phys=%lluMB\n",
              (unsigned long)evicted, (unsigned long long)physMB);
   }
}

static id<MTLLibrary>
kk_compile_library_rotating(id<MTL4Compiler> fallback,
                            MTL4LibraryDescriptor *desc,
                            NSError **error)
{
   pthread_rwlock_rdlock(&g_lib_comp_lock);
   if (!g_lib_rot_inited) {
      pthread_rwlock_unlock(&g_lib_comp_lock);
      pthread_rwlock_wrlock(&g_lib_comp_lock);
      if (!g_lib_rot_inited) {
         g_lib_rot_inited = YES;
         g_lib_rot_every =
            kk_env_ulong("MADEIRA_KK_LIB_COMPILER_ROTATE", 16384, 0, 131072);
         if (g_lib_rot_every > 0) {
            g_lib_rot_device = [fallback.device retain];
            MTL4CompilerDescriptor *cdesc = [[MTL4CompilerDescriptor new] autorelease];
            cdesc.label = @"kk-lib-0";
            NSError *cerr = nil;
            g_lib_rot_compiler = [g_lib_rot_device newCompilerWithDescriptor:cdesc error:&cerr];
            fprintf(stderr, "[kk-lib-cache] lib compiler rotation every %lu misses (ok=%d)\n",
                    (unsigned long)g_lib_rot_every, g_lib_rot_compiler != nil);
         }
      }
      pthread_rwlock_unlock(&g_lib_comp_lock);
      pthread_rwlock_rdlock(&g_lib_comp_lock);
   }

   id<MTL4Compiler> target = (g_lib_rot_compiler != nil && g_lib_rot_device == fallback.device)
                                ? g_lib_rot_compiler
                                : fallback;
   id<MTLLibrary> lib = [target newLibraryWithDescriptor:desc error:error];
   BOOL doRotate = NO;
   if (g_lib_rot_every > 0 && g_lib_rot_compiler != nil && g_lib_rot_device == fallback.device) {
      uint64_t m = __atomic_add_fetch(&g_lib_rot_misses, 1, __ATOMIC_RELAXED);
      if ((m % g_lib_rot_every) == 0)
         doRotate = YES;
   }
   pthread_rwlock_unlock(&g_lib_comp_lock);

   if (doRotate) {
      id<MTL4Compiler> old = nil;
      uint64_t gen = 0;
      BOOL rotated = NO;
      pthread_rwlock_wrlock(&g_lib_comp_lock);
      if (g_lib_rot_device != nil) {
         gen = __atomic_add_fetch(&g_lib_rot_count, 1, __ATOMIC_RELAXED);
         MTL4CompilerDescriptor *cdesc = [[MTL4CompilerDescriptor new] autorelease];
         cdesc.label = [NSString stringWithFormat:@"kk-lib-%llu", (unsigned long long)gen];
         NSError *cerr = nil;
         id<MTL4Compiler> fresh = [g_lib_rot_device newCompilerWithDescriptor:cdesc error:&cerr];
         if (fresh != nil) {
            old = g_lib_rot_compiler;
            g_lib_rot_compiler = fresh;
            rotated = YES;
         }
      }
      pthread_rwlock_unlock(&g_lib_comp_lock);
      if (rotated) {
         [old release];
         fprintf(stderr,
                 "[kk-lib-cache] rotated lib compiler #%llu (misses=%llu phys=%lluMB)\n",
                 (unsigned long long)gen,
                 (unsigned long long)__atomic_load_n(&g_lib_rot_misses, __ATOMIC_RELAXED),
                 (unsigned long long)kk_phys_footprint_mb());
      }
   }
   return lib;
}

/* Chunked Metal 4 binary pipeline archive manager.
 *
 * Design goals:
 *   1. Keep RAM bounded (< 8 GB Jetsam ceiling on iPhone): flush the capturing
 *      MTL4PipelineDataSetSerializer every `chunkLimit` newly compiled
 *      pipelines, release both the old serializer and old capturing compiler
 *      immediately, and reopen the flushed chunk read-only as an MTL4Archive.
 *   2. Zero duplicate capture: always probe loaded read-only MTL4Archives
 *      first (returns immediately on miss without touching the serializer).
 *      Only missed pipelines compile on the capturing compiler.
 *   3. Parallel compilation: worker threads hold captureLock in shared (read)
 *      mode; only the brief serializer/compiler swap takes the write lock.
 */
@interface KKMTLArchiveManager : NSObject {
@public
   id<MTLDevice> _device;
   NSString *_dirPath;

   pthread_rwlock_t _captureLock;
   pthread_mutex_t _stateLock;
   pthread_cond_t _flushCond;
   dispatch_queue_t _flushQueue;
   BOOL _flushInFlight;

   id<MTL4PipelineDataSetSerializer> _inflightSerializer;
   id<MTL4Compiler> _inflightCompiler;
   NSUInteger _inflightCount;
   NSUInteger _inflightChunkIdx;
   uint64_t _inflightBytesNow;

   NSMutableArray<id<MTL4Archive>> *_archives;
   NSArray<id<MTL4Archive>> *_snapshot;
   NSUInteger _lastHitIndex;

   id<MTL4PipelineDataSetSerializer> _serializer;
   id<MTL4Compiler> _captureCompiler;

   NSUInteger _chunkLimit;
   uint64_t _maxBytes;
   NSUInteger _pendingCount;
   NSUInteger _nextChunkIndex;
   uint64_t _flushedBytes;
   BOOL _diskCapReached;
   BOOL _enabled;

   uint64_t _hits;
   uint64_t _misses;
   uint64_t _hitNs;
   uint64_t _missNs;
   uint64_t _missLookupNs;
   uint64_t _lastLogTotal;
   uint64_t _asyncFlushes;
   uint64_t _backpressureWaits;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device dirPath:(NSString *)dirPath;
- (id<MTLRenderPipelineState>)newRenderPipelineWithDescriptor:(MTL4RenderPipelineDescriptor *)desc
                                             fallbackCompiler:(id<MTL4Compiler>)fallback
                                                        error:(NSError **)error;
- (id<MTLComputePipelineState>)newComputePipelineWithDescriptor:(MTL4ComputePipelineDescriptor *)desc
                                               fallbackCompiler:(id<MTL4Compiler>)fallback
                                                          error:(NSError **)error;
- (void)flushForce:(BOOL)force;
@end

static const void *kKKArchiveManagerKey = &kKKArchiveManagerKey;
static pthread_mutex_t g_mgr_lock = PTHREAD_MUTEX_INITIALIZER;
/* Compilers own their manager. Weak values prevent a permanent retain of
 * the archive snapshots, the serializer and every previously used device. */
static NSMapTable<NSString *, KKMTLArchiveManager *> *g_mgr_by_dir;
static int g_archive_exiting = 0;

static void
kk_archive_atexit_flush(void)
{
   __atomic_store_n(&g_archive_exiting, 1, __ATOMIC_RELAXED);
   @autoreleasepool {
      pthread_mutex_lock(&g_mgr_lock);
      NSArray *managers = [[g_mgr_by_dir objectEnumerator] allObjects];
      pthread_mutex_unlock(&g_mgr_lock);
      for (KKMTLArchiveManager *mgr in managers)
         [mgr flushForce:YES];
   }
}

static NSUInteger
kk_env_ulong(const char *name, NSUInteger def, NSUInteger minVal, NSUInteger maxVal)
{
   const char *s = getenv(name);
   if (!s || !*s)
      return def;
   char *end = NULL;
   unsigned long v = strtoul(s, &end, 10);
   if (end == s || *end || *s == '-')
      return def;
   if (v == 0 && minVal == 0)
      return 0;
   if (v < minVal)
      return minVal;
   if (v > maxVal)
      return maxVal;
   return (NSUInteger)v;
}

@implementation KKMTLArchiveManager

- (BOOL)_createCaptureCompilerLocked:(id<MTL4PipelineDataSetSerializer> *)outSer
                            compiler:(id<MTL4Compiler> *)outComp
                               index:(NSUInteger)idx
{
   MTL4PipelineDataSetSerializerDescriptor *sdesc =
      [[MTL4PipelineDataSetSerializerDescriptor new] autorelease];
   sdesc.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
   id<MTL4PipelineDataSetSerializer> ser =
      [_device newPipelineDataSetSerializerWithDescriptor:sdesc];
   if (ser == nil) {
      fprintf(stderr, "[kk-archive] failed to create MTL4PipelineDataSetSerializer\n");
      return NO;
   }

   MTL4CompilerDescriptor *cdesc = [[MTL4CompilerDescriptor new] autorelease];
   cdesc.label = [NSString stringWithFormat:@"kk-capture-%lu", (unsigned long)idx];
   cdesc.pipelineDataSetSerializer = ser;

   NSError *err = nil;
   id<MTL4Compiler> comp = [_device newCompilerWithDescriptor:cdesc error:&err];
   if (comp == nil) {
      fprintf(stderr, "[kk-archive] failed to create capturing MTL4Compiler: %s\n",
              err ? [[err localizedDescription] UTF8String] : "unknown");
      [ser release];
      return NO;
   }

   *outSer = ser;
   *outComp = comp;
   return YES;
}

- (void)_loadExistingArchives
{
   NSFileManager *fm = [NSFileManager defaultManager];
   NSError *err = nil;
   if (![fm createDirectoryAtPath:_dirPath
       withIntermediateDirectories:YES
                        attributes:nil
                             error:&err]) {
      fprintf(stderr, "[kk-archive] cannot create dir %s: %s\n",
              [_dirPath UTF8String],
              err ? [[err localizedDescription] UTF8String] : "unknown");
      _enabled = NO;
      return;
   }

   NSArray<NSString *> *entries = [fm contentsOfDirectoryAtPath:_dirPath error:&err];
   if (entries == nil)
      return;

   NSArray<NSString *> *sorted =
      [entries sortedArrayUsingSelector:@selector(compare:)];
   for (NSString *name in sorted) {
      NSString *fullPath = [_dirPath stringByAppendingPathComponent:name];
      if ([name hasSuffix:@".tmp.mtl4archive"]) {
         [fm removeItemAtPath:fullPath error:NULL];
         continue;
      }
      if (![name hasPrefix:@"chunk-"] || ![name hasSuffix:@".mtl4archive"])
         continue;

      /* Parse chunk-NNNN.mtl4archive index */
      const char *cname = [name UTF8String];
      unsigned long parsed = strtoul(cname + 6, NULL, 10);
      if (parsed + 1 > _nextChunkIndex)
         _nextChunkIndex = parsed + 1;

      struct stat st;
      uint64_t fsize = 0;
      if (stat([fullPath UTF8String], &st) == 0 && st.st_size > 0)
         fsize = (uint64_t)st.st_size;

      /* Count unreadable archives towards the cap as well. */
      _flushedBytes += fsize;
      NSURL *url = [NSURL fileURLWithPath:fullPath];
      NSError *loadErr = nil;
      id<MTL4Archive> arch = [_device newArchiveWithURL:url error:&loadErr];
      if (arch != nil) {
         [_archives addObject:arch];
         [arch release];
      } else {
         fprintf(stderr, "[kk-archive] skip unreadable %s: %s\n",
                 cname,
                 loadErr ? [[loadErr localizedDescription] UTF8String] : "unknown");
      }
   }

   _snapshot = [_archives copy];
   if (_archives.count > 0) {
      _lastHitIndex = _archives.count - 1;
      __atomic_fetch_add(&g_archive_chunks, (uint64_t)_archives.count, __ATOMIC_RELAXED);
   }
   fprintf(stderr,
           "[kk-archive] loaded %lu chunk(s) (%.1f MB) from %s (chunk=%lu max=%llu MB)\n",
           (unsigned long)_archives.count,
           _flushedBytes / (1024.0 * 1024.0),
           [_dirPath UTF8String],
           (unsigned long)_chunkLimit,
           (unsigned long long)(_maxBytes / (1024ULL * 1024ULL)));
}

- (instancetype)initWithDevice:(id<MTLDevice>)device dirPath:(NSString *)dirPath
{
   self = [super init];
   if (!self)
      return nil;

   _device = [device retain];
   _dirPath = [dirPath copy];
   pthread_rwlock_init(&_captureLock, NULL);
   pthread_mutex_init(&_stateLock, NULL);
   pthread_cond_init(&_flushCond, NULL);
   _flushQueue = dispatch_queue_create("com.madeira.kk.archive-flush", DISPATCH_QUEUE_SERIAL);

   _chunkLimit = kk_env_ulong("MADEIRA_KK_ARCHIVE_CHUNK", 1024, 0, 16384);
   NSUInteger maxMB = kk_env_ulong("MADEIRA_KK_ARCHIVE_MAX_MB", 12288, 64, 65536);
   _maxBytes = (uint64_t)maxMB * 1024ULL * 1024ULL;
   _archives = [[NSMutableArray alloc] init];

   if (_chunkLimit == 0) {
      fprintf(stderr, "[kk-archive] disabled via MADEIRA_KK_ARCHIVE_CHUNK=0\n");
      _enabled = NO;
      _snapshot = [[NSArray alloc] init];
      return self;
   }

   _enabled = YES;
   [self _loadExistingArchives];
   if (_enabled && _flushedBytes < _maxBytes) {
      if (![self _createCaptureCompilerLocked:&_serializer
                                    compiler:&_captureCompiler
                                       index:_nextChunkIndex]) {
         _enabled = NO;
      }
   } else if (_flushedBytes >= _maxBytes) {
      _diskCapReached = YES;
      fprintf(stderr, "[kk-archive] disk cap reached on startup (%.1f MB)\n",
              _flushedBytes / (1024.0 * 1024.0));
   }


   return self;
}

- (void)dealloc
{
   pthread_mutex_lock(&_stateLock);
   while (_flushInFlight)
      pthread_cond_wait(&_flushCond, &_stateLock);
   pthread_mutex_unlock(&_stateLock);
   if (_flushQueue) {
      dispatch_release(_flushQueue);
      _flushQueue = nil;
   }
   if (_serializer) {
      [_serializer release];
      _serializer = nil;
   }
   if (_captureCompiler) {
      [_captureCompiler release];
      _captureCompiler = nil;
   }
   if (_archives.count > 0)
      __atomic_fetch_sub(&g_archive_chunks, (uint64_t)_archives.count, __ATOMIC_RELAXED);
   [_snapshot release];
   [_inflightSerializer release];
   _inflightSerializer = nil;
   [_inflightCompiler release];
   _inflightCompiler = nil;
   [_archives release];
   [_dirPath release];
   [_device release];
   pthread_rwlock_destroy(&_captureLock);
   pthread_cond_destroy(&_flushCond);
   pthread_mutex_destroy(&_stateLock);
   [super dealloc];
}

- (NSArray<id<MTL4Archive>> *)_copySnapshot
{
   pthread_mutex_lock(&_stateLock);
   NSArray<id<MTL4Archive>> *snap = [_snapshot retain];
   pthread_mutex_unlock(&_stateLock);
   return snap;
}

- (void)_noteResultHit:(BOOL)hit
                 hitNs:(uint64_t)hitNs
                missNs:(uint64_t)missNs
          missLookupNs:(uint64_t)missLookupNs
{
   uint64_t total = 0, hits = 0, misses = 0, hns = 0, mns = 0, mlns = 0;
   uint64_t flushedBytes = 0;
   NSUInteger chunks = 0, pending = 0;
   BOOL shouldFlush = NO;
   BOOL doLog = NO;

   pthread_mutex_lock(&_stateLock);
   if (hit) {
      _hits++;
      _hitNs += hitNs;
   } else {
      _misses++;
      _missNs += missNs;
      _missLookupNs += missLookupNs;
      shouldFlush = !_diskCapReached && _pendingCount >= _chunkLimit;
   }
   total = _hits + _misses;
   if (total - _lastLogTotal >= 512) {
      _lastLogTotal = total;
      hits = _hits;
      misses = _misses;
      hns = _hitNs;
      mns = _missNs;
      mlns = _missLookupNs;
      chunks = _archives.count;
      flushedBytes = _flushedBytes;
      pending = _pendingCount;
      doLog = YES;
   }
   pthread_mutex_unlock(&_stateLock);

   if (doLog) {
      uint64_t lcalls = __atomic_load_n(&g_lib_calls, __ATOMIC_RELAXED);
      uint64_t lhits = __atomic_load_n(&g_lib_hits, __ATOMIC_RELAXED);
      uint64_t lns = __atomic_load_n(&g_lib_ns, __ATOMIC_RELAXED);
      uint64_t vfix = __atomic_load_n(&g_vs_subgroup_fixed, __ATOMIC_RELAXED);
      uint64_t vfail = __atomic_load_n(&g_vs_subgroup_failed, __ATOMIC_RELAXED);
      uint64_t lmiss = lcalls > lhits ? (lcalls - lhits) : 0;
      fprintf(stderr,
              "[kk-archive] pipes=%llu hit=%llu (%.1f%%) hit_avg=%.2fms miss_avg=%.2fms lookup_avg=%.2fms lib=%llu lhit=%llu (%.1f%%) lmiss_avg=%.2fms chunks=%lu disk=%.1fMB pending=%lu phys=%lluMB vs_fix=%llu/%llu\n",
              (unsigned long long)total,
              (unsigned long long)hits,
              total ? (100.0 * hits / total) : 0.0,
              hits ? (hns / 1e6 / hits) : 0.0,
              misses ? (mns / 1e6 / misses) : 0.0,
              misses ? (mlns / 1e6 / misses) : 0.0,
              (unsigned long long)lcalls,
              (unsigned long long)lhits,
              lcalls ? (100.0 * lhits / lcalls) : 0.0,
              lmiss ? (lns / 1e6 / lmiss) : 0.0,
              (unsigned long)chunks,
              flushedBytes / (1024.0 * 1024.0),
              (unsigned long)pending,
              (unsigned long long)kk_phys_footprint_mb(),
              (unsigned long long)vfix,
              (unsigned long long)(vfix + vfail));
   }

   if (shouldFlush)
      [self flushForce:NO];
}

- (void)_writeDetachedSerializer:(id<MTL4PipelineDataSetSerializer>)oldSer
                        compiler:(id<MTL4Compiler>)oldComp
                           count:(NSUInteger)count
                        chunkIdx:(NSUInteger)chunkIdx
                        bytesNow:(uint64_t)bytesNow
{
   @autoreleasepool {
      if (oldSer != nil && count > 0) {
         uint64_t physBefore = kk_phys_footprint_mb();
         uint64_t t0 = kk_now_ns();
         NSString *finalName =
            [NSString stringWithFormat:@"chunk-%04lu.mtl4archive", (unsigned long)chunkIdx];
         NSString *tmpName =
            [NSString stringWithFormat:@"chunk-%04lu.tmp.mtl4archive", (unsigned long)chunkIdx];
         NSString *finalPath = [_dirPath stringByAppendingPathComponent:finalName];
         NSString *tmpPath = [_dirPath stringByAppendingPathComponent:tmpName];
         NSURL *tmpURL = [NSURL fileURLWithPath:tmpPath];
         NSURL *finalURL = [NSURL fileURLWithPath:finalPath];

         NSError *serErr = nil;
         BOOL ok = [oldSer serializeAsArchiveAndFlushToURL:tmpURL error:&serErr];
         uint64_t t1 = kk_now_ns();

         /* Release capturing compiler + serializer BEFORE mapping the archive. */
         [oldSer release];
         oldSer = nil;
         [oldComp release];
         oldComp = nil;

         struct stat st;
         if (ok && (stat(tmpPath.fileSystemRepresentation, &st) || st.st_size <= 0))
            ok = NO;
         if (ok && (uint64_t)st.st_size > _maxBytes - bytesNow) {
            /* Never publish a chunk larger than the remaining budget.
             * Keep existing read-only archives available. */
            unlink(tmpPath.fileSystemRepresentation);
            pthread_rwlock_wrlock(&_captureLock);
            pthread_mutex_lock(&_stateLock);
            _diskCapReached = YES;
            _pendingCount = 0;
            pthread_mutex_unlock(&_stateLock);
            [_captureCompiler release];
            _captureCompiler = nil;
            [_serializer release];
            _serializer = nil;
            pthread_rwlock_unlock(&_captureLock);
            fprintf(stderr, "[kk-archive] chunk exceeds disk cap; stopping capture\n");
         } else if (ok) {
            if (rename([tmpPath UTF8String], [finalPath UTF8String]) == 0) {
               uint64_t fsize = (uint64_t)st.st_size;

               uint64_t t2 = kk_now_ns();
               NSError *loadErr = nil;
               id<MTL4Archive> arch = [_device newArchiveWithURL:finalURL error:&loadErr];
               uint64_t t3 = kk_now_ns();

               uint64_t totalBytes = 0;
               NSUInteger totalChunks = 0;
               pthread_mutex_lock(&_stateLock);
               _flushedBytes += fsize;
               totalBytes = _flushedBytes;
               if (arch != nil &&
                   !__atomic_load_n(&g_archive_exiting, __ATOMIC_RELAXED)) {
                  [_archives addObject:arch];
                  __atomic_fetch_add(&g_archive_chunks, 1, __ATOMIC_RELAXED);
                  [_snapshot release];
                  _snapshot = [_archives copy];
                  __atomic_store_n(&_lastHitIndex, _archives.count - 1, __ATOMIC_RELAXED);
               }
               totalChunks = _archives.count;
               pthread_mutex_unlock(&_stateLock);

               if (arch != nil)
                  [arch release];
               else
                  fprintf(stderr, "[kk-archive] reload %s failed: %s\n",
                          [finalName UTF8String],
                          loadErr ? [[loadErr localizedDescription] UTF8String] : "unknown");

               uint64_t physAfter = kk_phys_footprint_mb();
               fprintf(stderr,
                       "[kk-archive] flushed %s (pipelines=%lu size=%.1fMB flush=%.0fms load=%.0fms phys=%llu->%lluMB total=%.1fMB chunks=%lu)\n",
                       [finalName UTF8String],
                       (unsigned long)count,
                       fsize / (1024.0 * 1024.0),
                       (t1 - t0) / 1e6,
                       (t3 - t2) / 1e6,
                       (unsigned long long)physBefore,
                       (unsigned long long)physAfter,
                       totalBytes / (1024.0 * 1024.0),
                       (unsigned long)totalChunks);
            } else {
               unlink([tmpPath UTF8String]);
               fprintf(stderr, "[kk-archive] rename %s failed\n", [finalName UTF8String]);
            }
         } else {
            unlink([tmpPath UTF8String]);
            fprintf(stderr, "[kk-archive] serialize %s failed: %s\n",
                    [finalName UTF8String],
                    serErr ? [[serErr localizedDescription] UTF8String] : "unknown");
         }
      } else {
         [oldSer release];
         [oldComp release];
      }
   }

   pthread_mutex_lock(&_stateLock);
   __atomic_store_n(&_flushInFlight, NO, __ATOMIC_RELEASE);
   pthread_cond_broadcast(&_flushCond);
   pthread_mutex_unlock(&_stateLock);
}

- (void)_writeInflightDetached
{
   id<MTL4PipelineDataSetSerializer> oldSer = _inflightSerializer;
   id<MTL4Compiler> oldComp = _inflightCompiler;
   NSUInteger count = _inflightCount;
   NSUInteger chunkIdx = _inflightChunkIdx;
   uint64_t bytesNow = _inflightBytesNow;
   _inflightSerializer = nil;
   _inflightCompiler = nil;
   [self _writeDetachedSerializer:oldSer
                         compiler:oldComp
                            count:count
                         chunkIdx:chunkIdx
                         bytesNow:bytesNow];
}

- (void)flushForce:(BOOL)force
{
   if (!_enabled)
      return;

   BOOL useAsync = !force && kk_async_archive_is_enabled() && _flushQueue != nil;
   NSUInteger threshold = force ? 1 : _chunkLimit;

   /* Sample task_info outside _stateLock to avoid blocking archive readers. */
   uint64_t physMB = 0;
   if (!force && __atomic_load_n(&_flushInFlight, __ATOMIC_ACQUIRE))
      physMB = kk_phys_footprint_mb();

   pthread_mutex_lock(&_stateLock);
   if (force) {
      /* Drain any in-flight async flush first so bytesNow and archives are final. */
      while (_flushInFlight)
         pthread_cond_wait(&_flushCond, &_stateLock);
   } else if (_flushInFlight) {
      /* Single in-flight backpressure: wait only at 2x chunk limit or > 6500 MB. */
      BOOL backpressure = !_diskCapReached &&
                          (_pendingCount >= _chunkLimit * 2 || physMB > 6500);
      if (!backpressure) {
         pthread_mutex_unlock(&_stateLock);
         return;
      }
      _backpressureWaits++;
      while (_flushInFlight)
         pthread_cond_wait(&_flushCond, &_stateLock);
   }

   BOOL need = (_pendingCount >= threshold && !_diskCapReached);
   if (!need) {
      pthread_mutex_unlock(&_stateLock);
      return;
   }
   uint64_t bytesNow = _flushedBytes;
   if (bytesNow >= _maxBytes) {
      _diskCapReached = YES;
      pthread_mutex_unlock(&_stateLock);
      fprintf(stderr, "[kk-archive] disk cap reached (%.1f MB); stopping capture\n",
              bytesNow / (1024.0 * 1024.0));
      pthread_rwlock_wrlock(&_captureLock);
      [_serializer release];
      _serializer = nil;
      [_captureCompiler release];
      _captureCompiler = nil;
      pthread_rwlock_unlock(&_captureLock);
      return;
   }
   /* Claim the single flush slot before releasing _stateLock. */
   __atomic_store_n(&_flushInFlight, YES, __ATOMIC_RELEASE);
   pthread_mutex_unlock(&_stateLock);

   /* Detach old serializer/compiler under write lock so workers resume immediately. */
   id<MTL4PipelineDataSetSerializer> oldSer = nil;
   id<MTL4Compiler> oldComp = nil;
   NSUInteger count = 0;
   NSUInteger chunkIdx = 0;

   pthread_rwlock_wrlock(&_captureLock);
   pthread_mutex_lock(&_stateLock);
   count = _pendingCount;
   chunkIdx = _nextChunkIndex++;
   _pendingCount = 0;
   pthread_mutex_unlock(&_stateLock);

   oldSer = _serializer;
   oldComp = _captureCompiler;
   _serializer = nil;
   _captureCompiler = nil;

   if (!__atomic_load_n(&g_archive_exiting, __ATOMIC_RELAXED) &&
       bytesNow < _maxBytes) {
      [self _createCaptureCompilerLocked:&_serializer
                                compiler:&_captureCompiler
                                   index:chunkIdx + 1];
   }
   pthread_rwlock_unlock(&_captureLock);

   if (useAsync && !__atomic_load_n(&g_archive_exiting, __ATOMIC_RELAXED)) {
      /* Transfer detached ownership to ivars so the MRR block only captures
       * self; otherwise _Block_copy keeps oldSer/oldComp alive across
       * newArchiveWithURL: and doubles peak memory. */
      _inflightSerializer = oldSer;
      _inflightCompiler = oldComp;
      _inflightCount = count;
      _inflightChunkIdx = chunkIdx;
      _inflightBytesNow = bytesNow;
      pthread_mutex_lock(&_stateLock);
      _asyncFlushes++;
      pthread_mutex_unlock(&_stateLock);
      dispatch_async(_flushQueue, ^{
         [self _writeInflightDetached];
      });
   } else {
      [self _writeDetachedSerializer:oldSer
                            compiler:oldComp
                               count:count
                            chunkIdx:chunkIdx
                            bytesNow:bytesNow];
   }
}

- (id<MTLRenderPipelineState>)newRenderPipelineWithDescriptor:(MTL4RenderPipelineDescriptor *)desc
                                             fallbackCompiler:(id<MTL4Compiler>)fallback
                                                        error:(NSError **)error
{
   uint64_t t0 = kk_now_ns();
   NSArray<id<MTL4Archive>> *snap = [self _copySnapshot];
   NSUInteger snapCount = snap.count;
   if (snapCount > 0) {
      NSUInteger start = __atomic_load_n(&_lastHitIndex, __ATOMIC_RELAXED);
      if (start >= snapCount)
         start = snapCount - 1;
      for (NSUInteger step = 0; step < snapCount; step++) {
         NSUInteger idx = (start + snapCount - step) % snapCount;
         id<MTL4Archive> arch = snap[idx];
         id<MTLRenderPipelineState> hit =
            [arch newRenderPipelineStateWithDescriptor:desc error:NULL];
         if (hit != nil) {
            if (idx != start)
               __atomic_store_n(&_lastHitIndex, idx, __ATOMIC_RELAXED);
            uint64_t dt = kk_now_ns() - t0;
            [snap release];
            [self _noteResultHit:YES hitNs:dt missNs:0 missLookupNs:0];
            return hit;
         }
      }
   }
   [snap release];
   uint64_t lookupNs = kk_now_ns() - t0;

   uint64_t tc0 = kk_now_ns();
   id<MTLRenderPipelineState> pipe = nil;
   pthread_rwlock_rdlock(&_captureLock);
   id<MTL4Compiler> target = _captureCompiler != nil ? _captureCompiler : fallback;
   pipe = [target newRenderPipelineStateWithDescriptor:desc
                                   compilerTaskOptions:nil
                                                 error:error];
   /* Charge the pending work to the serializer we actually used. */
   if (pipe && _captureCompiler) {
      pthread_mutex_lock(&_stateLock);
      _pendingCount++;
      pthread_mutex_unlock(&_stateLock);
   }
   pthread_rwlock_unlock(&_captureLock);
   uint64_t compileNs = kk_now_ns() - tc0;

   if (pipe != nil)
      [self _noteResultHit:NO hitNs:0 missNs:compileNs missLookupNs:lookupNs];
   return pipe;
}

- (id<MTLComputePipelineState>)newComputePipelineWithDescriptor:(MTL4ComputePipelineDescriptor *)desc
                                               fallbackCompiler:(id<MTL4Compiler>)fallback
                                                          error:(NSError **)error
{
   uint64_t t0 = kk_now_ns();
   NSArray<id<MTL4Archive>> *snap = [self _copySnapshot];
   NSUInteger snapCount = snap.count;
   if (snapCount > 0) {
      NSUInteger start = __atomic_load_n(&_lastHitIndex, __ATOMIC_RELAXED);
      if (start >= snapCount)
         start = snapCount - 1;
      for (NSUInteger step = 0; step < snapCount; step++) {
         NSUInteger idx = (start + snapCount - step) % snapCount;
         id<MTL4Archive> arch = snap[idx];
         id<MTLComputePipelineState> hit =
            [arch newComputePipelineStateWithDescriptor:desc error:NULL];
         if (hit != nil) {
            if (idx != start)
               __atomic_store_n(&_lastHitIndex, idx, __ATOMIC_RELAXED);
            uint64_t dt = kk_now_ns() - t0;
            [snap release];
            [self _noteResultHit:YES hitNs:dt missNs:0 missLookupNs:0];
            return hit;
         }
      }
   }
   [snap release];
   uint64_t lookupNs = kk_now_ns() - t0;

   uint64_t tc0 = kk_now_ns();
   id<MTLComputePipelineState> pipe = nil;
   pthread_rwlock_rdlock(&_captureLock);
   id<MTL4Compiler> target = _captureCompiler != nil ? _captureCompiler : fallback;
   pipe = [target newComputePipelineStateWithDescriptor:desc
                                    compilerTaskOptions:nil
                                                  error:error];
   /* Charge the pending work to the serializer we actually used. */
   if (pipe && _captureCompiler) {
      pthread_mutex_lock(&_stateLock);
      _pendingCount++;
      pthread_mutex_unlock(&_stateLock);
   }
   pthread_rwlock_unlock(&_captureLock);
   uint64_t compileNs = kk_now_ns() - tc0;

   if (pipe != nil)
      [self _noteResultHit:NO hitNs:0 missNs:compileNs missLookupNs:lookupNs];
   return pipe;
}

@end

static KKMTLArchiveManager *
kk_get_archive_manager(mtl_compiler *compiler)
{
   if (compiler == NULL)
      return nil;
   return (KKMTLArchiveManager *)objc_getAssociatedObject(
      (id)compiler, kKKArchiveManagerKey);
}

/* Compiler */
mtl_compiler *
mtl_new_compiler(mtl_device *device)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;

      MTL4CompilerDescriptor *desc = [[MTL4CompilerDescriptor new] autorelease];

      NSError *error = nil;
      id<MTL4Compiler> compiler = [dev newCompilerWithDescriptor:desc error:&error];

      if (compiler == nil) {
         fprintf(stderr, "Failed to create MTL4Compiler: %s\n", [error.localizedDescription UTF8String]);
      }

      return compiler;
   }
}

void
mtl_compiler_set_archive_dir(mtl_compiler *compiler, const char *dir_path)
{
   if (compiler == NULL || dir_path == NULL || !*dir_path)
      return;
   @autoreleasepool {
      id<MTL4Compiler> comp = (id<MTL4Compiler>)compiler;
      if (objc_getAssociatedObject(comp, kKKArchiveManagerKey) != nil)
         return;
      NSString *nsDir = [NSString stringWithUTF8String:dir_path];
      if (!nsDir)
         return;
      static dispatch_once_t once;
      dispatch_once(&once, ^{
         g_mgr_by_dir = [[NSMapTable strongToWeakObjectsMapTable] retain];
         atexit(kk_archive_atexit_flush);
      });
      /* Serialize the first directory scan as well as publication. Two
       * compilers must never capture the same chunk number independently. */
      pthread_mutex_lock(&g_mgr_lock);
      KKMTLArchiveManager *mgr = [[g_mgr_by_dir objectForKey:nsDir] retain];
      if (!mgr) {
         mgr = [[KKMTLArchiveManager alloc] initWithDevice:comp.device dirPath:nsDir];
         if (mgr && mgr->_enabled)
            [g_mgr_by_dir setObject:mgr forKey:nsDir];
      }
      if (mgr && mgr->_device == comp.device)
         objc_setAssociatedObject(comp, kKKArchiveManagerKey, mgr,
                                  OBJC_ASSOCIATION_RETAIN);
      pthread_mutex_unlock(&g_mgr_lock);
      [mgr release];
   }
}

void
mtl_compiler_register_mem_stats(uint64_t (*pc_entries_fn)(void))
{
   __atomic_store_n(&g_pc_entries_fn, pc_entries_fn, __ATOMIC_RELEASE);
}

void
mtl_compiler_flush_archive(mtl_compiler *compiler)
{
   if (compiler == NULL)
      return;
   @autoreleasepool {
      KKMTLArchiveManager *mgr = kk_get_archive_manager(compiler);
      if (mgr != nil)
         [mgr flushForce:YES];
   }
}

/* madeira-bcd (X-Plane 12, build 674): when Metal refuses a library, the
 * error names lines of "program_source" that nobody can see. The first three
 * refused sources are logged with their line numbers ([kk-msl-fail], at most
 * 800 lines each), so a log names the shader and what it does. Only on a
 * failure; a library Metal takes is not logged. */
static void
kk_msl_fail_dump(const char *src)
{
   static int dumped;
   const char *line = src;
   unsigned n = 1;

   if (!src || __atomic_fetch_add(&dumped, 1, __ATOMIC_RELAXED) >= 3)
      return;
   fprintf(stderr, "[kk-msl-fail] madeira-bcd begin: the source Metal refused\n");
   while (*line && n <= 800) {
      const char *end = strchr(line, '\n');
      int len = end ? (int)(end - line) : (int)strlen(line);
      fprintf(stderr, "[kk-msl-fail] %4u: %.*s\n", n, len, line);
      if (!end)
         break;
      line = end + 1;
      n++;
   }
   fprintf(stderr, "[kk-msl-fail] madeira-bcd end (%u lines%s)\n", n > 800 ? 800 : n - (*line ? 0 : 1),
           *line && n > 800 ? ", cut at 800" : "");
}

/* Repair only the signature emitted by Mesa's old vertex generator.
 * Do not depend on Metal's diagnostic language or modify a later kernel. */
static NSString *
kk_try_patch_vs_subgroup_msl(const char *src)
{
   if (!src)
      return nil;
   const char *entry = strstr(src, "\nvertex ");
   const char *body = entry ? strstr(entry, "\n)\n{\n") : NULL;
   if (!body || strchr(entry, '{') != body + 3)
      return nil;
   body += strlen("\n)\n{\n");
   NSMutableString *header =
      [[[NSMutableString alloc] initWithBytes:entry length:(NSUInteger)(body - entry)
                                    encoding:NSASCIIStringEncoding] autorelease];
   if (!header)
      return nil;

   static const struct {
      const char *name;
      const char *attribute;
      unsigned value;
   } params[] = {
      {"gl_SubGroupInvocation", "thread_index_in_simdgroup", 0},
      {"gl_SubGroupSize", "threads_per_simdgroup", 32},
      {"gl_NumSubGroups", "simdgroups_per_threadgroup", 1},
      {"gl_SubGroupID", "simdgroup_index_in_threadgroup", 0},
   };
   BOOL changed = NO;
   for (size_t i = 0; i < sizeof(params) / sizeof(params[0]); ++i) {
      NSString *decl = [NSString stringWithFormat:@"uint %s [[%s]],\n",
                                 params[i].name, params[i].attribute];
      NSRange match = [header rangeOfString:decl];
      if (match.location == NSNotFound)
         continue;
      [header deleteCharactersInRange:match];
      [header appendFormat:@"    const uint %s = %uu;\n", params[i].name, params[i].value];
      changed = YES;
   }
   if (!changed)
      return nil;

   NSString *prefix = [[[NSString alloc] initWithBytes:src length:(NSUInteger)(entry - src)
                                             encoding:NSASCIIStringEncoding] autorelease];
   NSString *suffix = [NSString stringWithCString:body encoding:NSASCIIStringEncoding];
   return prefix && suffix ? [NSString stringWithFormat:@"%@%@%@", prefix, header, suffix] : nil;
}

/* Library */
mtl_library *
mtl_new_library(mtl_compiler *compiler, const char *src,
                enum mtl_language_version msl_version,
                enum mtl_math_mode math_mode,
                enum mtl_math_floating_point_functions math_fp_fns)
{
   @autoreleasepool {
      id<MTL4Compiler> comp = (id<MTL4Compiler>)compiler;
      __atomic_fetch_add(&g_lib_calls, 1, __ATOMIC_RELAXED);
      NSData *cacheKey = kk_lib_cache_key(comp.device.registryID, src, msl_version, math_mode, math_fp_fns);
      id<MTLLibrary> cachedLib = kk_lib_cache_lookup(cacheKey);
      if (cachedLib != nil) {
         __atomic_fetch_add(&g_lib_hits, 1, __ATOMIC_RELAXED);
         return cachedLib;
      }

      NSString *ns_src = [NSString stringWithCString:src encoding:NSASCIIStringEncoding];

      MTLCompileOptions *opts = [[MTLCompileOptions new] autorelease];
      opts.languageVersion = (MTLLanguageVersion)msl_version;
      opts.mathMode = (MTLMathMode)math_mode;
      opts.mathFloatingPointFunctions = (MTLMathFloatingPointFunctions)math_fp_fns;

      MTL4LibraryDescriptor *desc = [[MTL4LibraryDescriptor new] autorelease];
      desc.source = ns_src;
      desc.options = opts;

      uint64_t t0 = kk_now_ns();
      NSError *error = nil;
      id<MTLLibrary> lib = kk_compile_library_rotating(comp, desc, &error);
      uint64_t dt = kk_now_ns() - t0;
      __atomic_fetch_add(&g_lib_ns, dt, __ATOMIC_RELAXED);

      if (lib == nil && error != nil) {
         if (strstr(src, "\nvertex ")) {
            NSString *patched = kk_try_patch_vs_subgroup_msl(src);
            if (patched != nil) {
               MTL4LibraryDescriptor *rdesc =
                  [[MTL4LibraryDescriptor new] autorelease];
               rdesc.source = patched;
               rdesc.options = opts;
               NSError *rerr = nil;
               lib = kk_compile_library_rotating(comp, rdesc, &rerr);
               if (lib != nil) {
                  uint64_t n = __atomic_add_fetch(&g_vs_subgroup_fixed, 1,
                                                  __ATOMIC_RELAXED);
                  if (n <= 5 || (n % 25) == 0)
                     fprintf(stderr,
                             "[kk-vs-subgroup-fix] patched cached vertex shader #%llu (ok)\n",
                             (unsigned long long)n);
               } else {
                  uint64_t n = __atomic_add_fetch(&g_vs_subgroup_failed, 1,
                                                  __ATOMIC_RELAXED);
                  fprintf(stderr,
                          "[kk-vs-subgroup-fix] retry #%llu FAILED: %s\n",
                          (unsigned long long)n,
                          rerr ? [[rerr localizedDescription] UTF8String] : "unknown");
                  error = rerr ? rerr : error;
               }
            }
         }
      }

      if (lib == nil) {
         fprintf(stderr, "Failed to create MTLLibrary: %s\n",
                 error ? [error.localizedDescription UTF8String] : "unknown");
         kk_msl_fail_dump(src);
      } else {
         kk_lib_cache_store(cacheKey, lib);
      }

      kk_mem_log_maybe();
      return lib;
   }
}

mtl_function_descriptor *
mtl_new_library_function_descriptor(mtl_library *library, const char *entry_point)
{
   @autoreleasepool {
      id<MTLLibrary> lib = (id<MTLLibrary>)library;
      NSString *ns_entry_point = [NSString stringWithCString:entry_point encoding:NSASCIIStringEncoding];

      MTL4LibraryFunctionDescriptor *desc = [MTL4LibraryFunctionDescriptor new];
      desc.name = ns_entry_point;
      desc.library = lib;
      return desc;
   }
}

/* Compute pipeline */
mtl_compute_pipeline_state *
mtl_new_compute_pipeline_state(mtl_compiler *compiler,
                               mtl_function_descriptor *function,
                               uint64_t max_total_threads_per_threadgroup)
{
   @autoreleasepool {
      id<MTL4Compiler> comp = (id<MTL4Compiler>)compiler;

      MTL4ComputePipelineDescriptor *desc = [[MTL4ComputePipelineDescriptor new] autorelease];
      desc.computeFunctionDescriptor = (MTL4FunctionDescriptor *)function;
      desc.maxTotalThreadsPerThreadgroup = max_total_threads_per_threadgroup;

      NSError *error = nil;
      KKMTLArchiveManager *mgr = kk_get_archive_manager(compiler);
      id<MTLComputePipelineState> pipeline = nil;
      if (mgr != nil && mgr->_enabled) {
         pipeline = [mgr newComputePipelineWithDescriptor:desc
                                         fallbackCompiler:comp
                                                    error:&error];
      } else {
         pipeline = [comp newComputePipelineStateWithDescriptor:desc
                                            compilerTaskOptions:nil
                                                          error:&error];
      }

      if (pipeline == nil) {
         fprintf(stderr, "Failed to create MTLComputePipelineState: %s\n",
                 error ? [error.localizedDescription UTF8String] : "unknown");
      }

      kk_mem_log_maybe();
      return pipeline;
   }
}

/* Render pipeline descriptor */
mtl_render_pipeline_descriptor *
mtl_new_render_pipeline_descriptor()
{
   @autoreleasepool {
      return [MTL4RenderPipelineDescriptor new];
   }
}

void
mtl_render_pipeline_descriptor_set_vertex_shader(mtl_render_pipeline_descriptor *descriptor,
                                                 mtl_function_descriptor *shader)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.vertexFunctionDescriptor = (MTL4FunctionDescriptor *)shader;
   }
}

void
mtl_render_pipeline_descriptor_set_fragment_shader(mtl_render_pipeline_descriptor *descriptor,
                                                   mtl_function_descriptor *shader)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.fragmentFunctionDescriptor = (MTL4FunctionDescriptor *)shader;
   }
}

void
mtl_render_pipeline_descriptor_set_input_primitive_topology(mtl_render_pipeline_descriptor *descriptor,
                                                            enum mtl_primitive_topology_class class)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)class;
   }
}

void
mtl_render_pipeline_descriptor_set_color_attachment_format(mtl_render_pipeline_descriptor *descriptor,
                                                           uint8_t index,
                                                           enum mtl_pixel_format format)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.colorAttachments[index].pixelFormat = (MTLPixelFormat)format;
   }
}

void
mtl_render_pipeline_descriptor_set_raster_sample_count(mtl_render_pipeline_descriptor *descriptor,
                                                       uint32_t sample_count)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.rasterSampleCount = sample_count;
   }
}

void
mtl_render_pipeline_descriptor_set_rasterization_enabled(mtl_render_pipeline_descriptor *descriptor,
                                                         bool enabled)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.rasterizationEnabled = enabled;
   }
}

void
mtl_render_pipeline_descriptor_set_max_vertex_amplification_count(mtl_render_pipeline_descriptor *descriptor,
                                                                  uint32_t count)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.maxVertexAmplificationCount = count;
   }
}

/* Render pipeline */
mtl_render_pipeline_state *
mtl_new_render_pipeline(mtl_compiler *compiler, mtl_render_pass_descriptor *descriptor)
{
   @autoreleasepool {
      id<MTL4Compiler> comp = (id<MTL4Compiler>)compiler;
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;

      NSError *error = nil;
      KKMTLArchiveManager *mgr = kk_get_archive_manager(compiler);
      id<MTLRenderPipelineState> pipeline = nil;
      if (mgr != nil && mgr->_enabled) {
         pipeline = [mgr newRenderPipelineWithDescriptor:desc
                                        fallbackCompiler:comp
                                                   error:&error];
      } else {
         pipeline = [comp newRenderPipelineStateWithDescriptor:desc
                                           compilerTaskOptions:nil
                                                         error:&error];
      }

      if (pipeline == nil) {
         fprintf(stderr, "Failed to create MTLRenderPipelineState: %s\n",
                 error ? [error.localizedDescription UTF8String] : "unknown");
      }

      kk_mem_log_maybe();
      return pipeline;
   }
}
