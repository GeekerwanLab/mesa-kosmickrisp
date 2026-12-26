/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "mtl_encoder.h"

#include <objc/message.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#include <Metal/MTL4CommandBuffer.h>
#include <Metal/MTL4ComputeCommandEncoder.h>
#include <Metal/MTL4Counters.h>
#include <Metal/MTL4RenderCommandEncoder.h>
#include <Metal/MTLRenderPass.h>

typedef void (*kk_enc_set_obj_imp)(id, SEL, id);
typedef void (*kk_enc_barrier_enc_imp)(id, SEL, MTLStages, MTLStages,
                                       MTL4VisibilityOptions);
typedef void (*kk_renc_set_arg_imp)(id, SEL, id, MTLRenderStages);
typedef void (*kk_renc_vps_imp)(id, SEL, const MTLViewport *, NSUInteger);
typedef void (*kk_renc_scs_imp)(id, SEL, const MTLScissorRect *, NSUInteger);
typedef void (*kk_renc_stencil_ref_imp)(id, SEL, uint32_t, uint32_t);
typedef void (*kk_renc_fill_imp)(id, SEL, MTLTriangleFillMode);
typedef void (*kk_renc_wind_imp)(id, SEL, MTLWinding);
typedef void (*kk_renc_cull_imp)(id, SEL, MTLCullMode);
typedef void (*kk_renc_bias_imp)(id, SEL, float, float, float);
typedef void (*kk_renc_clip_imp)(id, SEL, MTLDepthClipMode);
typedef void (*kk_renc_bounds_imp)(id, SEL, float, float);
typedef void (*kk_renc_vis_imp)(id, SEL, MTLVisibilityResultMode, NSUInteger);
typedef void (*kk_renc_draw_imp)(id, SEL, MTLPrimitiveType, NSUInteger,
                                 NSUInteger, NSUInteger, NSUInteger);
typedef void (*kk_renc_draw_idx_imp)(id, SEL, MTLPrimitiveType, NSUInteger,
                                     MTLIndexType, MTLGPUAddress, NSUInteger,
                                     NSUInteger, NSInteger, NSUInteger);
typedef void (*kk_renc_draw_ind_imp)(id, SEL, MTLPrimitiveType, MTLGPUAddress);
typedef void (*kk_renc_draw_idx_ind_imp)(id, SEL, MTLPrimitiveType,
                                         MTLIndexType, MTLGPUAddress,
                                         NSUInteger, MTLGPUAddress);
typedef void (*kk_cenc_disp_imp)(id, SEL, MTLSize, MTLSize);
typedef void (*kk_cenc_disp_ind_tg_imp)(id, SEL, MTLGPUAddress, MTLSize);
typedef void (*kk_cenc_disp_ind_th_imp)(id, SEL, MTLGPUAddress);

struct kk_renc_imps {
   SEL sel_pso, sel_ds, sel_arg, sel_vps, sel_scs, sel_stref;
   SEL sel_fill, sel_wind, sel_cull, sel_bias, sel_clip, sel_bounds, sel_vis;
   SEL sel_draw, sel_draw_idx, sel_draw_ind, sel_draw_idx_ind, sel_barrier;
   kk_enc_set_obj_imp fn_pso;
   kk_enc_set_obj_imp fn_ds;
   kk_renc_set_arg_imp fn_arg;
   kk_renc_vps_imp fn_vps;
   kk_renc_scs_imp fn_scs;
   kk_renc_stencil_ref_imp fn_stref;
   kk_renc_fill_imp fn_fill;
   kk_renc_wind_imp fn_wind;
   kk_renc_cull_imp fn_cull;
   kk_renc_bias_imp fn_bias;
   kk_renc_clip_imp fn_clip;
   kk_renc_bounds_imp fn_bounds;
   kk_renc_vis_imp fn_vis;
   kk_renc_draw_imp fn_draw;
   kk_renc_draw_idx_imp fn_draw_idx;
   kk_renc_draw_ind_imp fn_draw_ind;
   kk_renc_draw_idx_ind_imp fn_draw_idx_ind;
   kk_enc_barrier_enc_imp fn_barrier;
};

struct kk_cenc_imps {
   SEL sel_pso, sel_arg, sel_disp, sel_disp_ind_tg, sel_disp_ind_th;
   SEL sel_barrier;
   kk_enc_set_obj_imp fn_pso;
   kk_enc_set_obj_imp fn_arg;
   kk_cenc_disp_imp fn_disp;
   kk_cenc_disp_ind_tg_imp fn_disp_ind_tg;
   kk_cenc_disp_ind_th_imp fn_disp_ind_th;
   kk_enc_barrier_enc_imp fn_barrier;
};

static pthread_once_t g_kk_enc_imp_once = PTHREAD_ONCE_INIT;
static _Atomic(int) g_kk_enc_imp_mode = 1;
static pthread_mutex_t g_kk_renc_imp_lock = PTHREAD_MUTEX_INITIALIZER;
static _Atomic(Class) g_kk_renc_cls = NULL;
static struct kk_renc_imps g_kk_renc_imps;

static pthread_mutex_t g_kk_cenc_imp_lock = PTHREAD_MUTEX_INITIALIZER;
static _Atomic(Class) g_kk_cenc_cls = NULL;
static struct kk_cenc_imps g_kk_cenc_imps;

static void
kk_enc_imp_cache_env_init(void)
{
   const char *env = getenv("MADEIRA_KK_IMP_CACHE");
   int mode = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
   atomic_store_explicit(&g_kk_enc_imp_mode, mode, memory_order_relaxed);
}

static inline bool
kk_enc_imp_cache_enabled(void)
{
   pthread_once(&g_kk_enc_imp_once, kk_enc_imp_cache_env_init);
   return atomic_load_explicit(&g_kk_enc_imp_mode, memory_order_relaxed) != 0;
}

static inline IMP
kk_lookup_direct_imp(Class cls, SEL sel)
{
   if (!class_respondsToSelector(cls, sel))
      return NULL;
   IMP imp = class_getMethodImplementation(cls, sel);
   if (!imp || imp == _objc_msgForward)
      return NULL;
   return imp;
}

static inline const struct kk_renc_imps *
kk_get_renc_imps(id<MTL4RenderCommandEncoder> enc)
{
   if (__builtin_expect(!enc || !kk_enc_imp_cache_enabled(), 0))
      return NULL;
   Class cls = object_getClass(enc);
   if (__builtin_expect(!cls, 0))
      return NULL;
   Class cached = atomic_load_explicit(&g_kk_renc_cls, memory_order_acquire);
   if (__builtin_expect(cls == cached, 1))
      return &g_kk_renc_imps;
   if (__builtin_expect(cached == NULL, 0)) {
      pthread_mutex_lock(&g_kk_renc_imp_lock);
      if (atomic_load_explicit(&g_kk_renc_cls, memory_order_relaxed) == NULL) {
         struct kk_renc_imps tmp = {0};
         tmp.sel_pso = @selector(setRenderPipelineState:);
         tmp.sel_ds = @selector(setDepthStencilState:);
         tmp.sel_arg = @selector(setArgumentTable:atStages:);
         tmp.sel_vps = @selector(setViewports:count:);
         tmp.sel_scs = @selector(setScissorRects:count:);
         tmp.sel_stref = @selector(setStencilFrontReferenceValue:backReferenceValue:);
         tmp.sel_fill = @selector(setTriangleFillMode:);
         tmp.sel_wind = @selector(setFrontFacingWinding:);
         tmp.sel_cull = @selector(setCullMode:);
         tmp.sel_bias = @selector(setDepthBias:slopeScale:clamp:);
         tmp.sel_clip = @selector(setDepthClipMode:);
         tmp.sel_bounds = @selector(setDepthTestMinBound:maxBound:);
         tmp.sel_vis = @selector(setVisibilityResultMode:offset:);
         tmp.sel_draw = @selector(drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:);
         tmp.sel_draw_idx = @selector(drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferLength:instanceCount:baseVertex:baseInstance:);
         tmp.sel_draw_ind = @selector(drawPrimitives:indirectBuffer:);
         tmp.sel_draw_idx_ind = @selector(drawIndexedPrimitives:indexType:indexBuffer:indexBufferLength:indirectBuffer:);
         tmp.sel_barrier = @selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:);
         tmp.fn_pso = (kk_enc_set_obj_imp)kk_lookup_direct_imp(cls, tmp.sel_pso);
         tmp.fn_ds = (kk_enc_set_obj_imp)kk_lookup_direct_imp(cls, tmp.sel_ds);
         tmp.fn_arg = (kk_renc_set_arg_imp)kk_lookup_direct_imp(cls, tmp.sel_arg);
         tmp.fn_vps = (kk_renc_vps_imp)kk_lookup_direct_imp(cls, tmp.sel_vps);
         tmp.fn_scs = (kk_renc_scs_imp)kk_lookup_direct_imp(cls, tmp.sel_scs);
         tmp.fn_stref = (kk_renc_stencil_ref_imp)kk_lookup_direct_imp(cls, tmp.sel_stref);
         tmp.fn_fill = (kk_renc_fill_imp)kk_lookup_direct_imp(cls, tmp.sel_fill);
         tmp.fn_wind = (kk_renc_wind_imp)kk_lookup_direct_imp(cls, tmp.sel_wind);
         tmp.fn_cull = (kk_renc_cull_imp)kk_lookup_direct_imp(cls, tmp.sel_cull);
         tmp.fn_bias = (kk_renc_bias_imp)kk_lookup_direct_imp(cls, tmp.sel_bias);
         tmp.fn_clip = (kk_renc_clip_imp)kk_lookup_direct_imp(cls, tmp.sel_clip);
         tmp.fn_bounds = (kk_renc_bounds_imp)kk_lookup_direct_imp(cls, tmp.sel_bounds);
         tmp.fn_vis = (kk_renc_vis_imp)kk_lookup_direct_imp(cls, tmp.sel_vis);
         tmp.fn_draw = (kk_renc_draw_imp)kk_lookup_direct_imp(cls, tmp.sel_draw);
         tmp.fn_draw_idx = (kk_renc_draw_idx_imp)kk_lookup_direct_imp(cls, tmp.sel_draw_idx);
         tmp.fn_draw_ind = (kk_renc_draw_ind_imp)kk_lookup_direct_imp(cls, tmp.sel_draw_ind);
         tmp.fn_draw_idx_ind = (kk_renc_draw_idx_ind_imp)kk_lookup_direct_imp(cls, tmp.sel_draw_idx_ind);
         tmp.fn_barrier = (kk_enc_barrier_enc_imp)kk_lookup_direct_imp(cls, tmp.sel_barrier);
         g_kk_renc_imps = tmp;
         atomic_store_explicit(&g_kk_renc_cls, cls, memory_order_release);
      }
      pthread_mutex_unlock(&g_kk_renc_imp_lock);
      if (cls == atomic_load_explicit(&g_kk_renc_cls, memory_order_acquire))
         return &g_kk_renc_imps;
   }
   return NULL;
}

static inline const struct kk_cenc_imps *
kk_get_cenc_imps(id<MTL4ComputeCommandEncoder> enc)
{
   if (__builtin_expect(!enc || !kk_enc_imp_cache_enabled(), 0))
      return NULL;
   Class cls = object_getClass(enc);
   if (__builtin_expect(!cls, 0))
      return NULL;
   Class cached = atomic_load_explicit(&g_kk_cenc_cls, memory_order_acquire);
   if (__builtin_expect(cls == cached, 1))
      return &g_kk_cenc_imps;
   if (__builtin_expect(cached == NULL, 0)) {
      pthread_mutex_lock(&g_kk_cenc_imp_lock);
      if (atomic_load_explicit(&g_kk_cenc_cls, memory_order_relaxed) == NULL) {
         struct kk_cenc_imps tmp = {0};
         tmp.sel_pso = @selector(setComputePipelineState:);
         tmp.sel_arg = @selector(setArgumentTable:);
         tmp.sel_disp = @selector(dispatchThreads:threadsPerThreadgroup:);
         tmp.sel_disp_ind_tg = @selector(dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:);
         tmp.sel_disp_ind_th = @selector(dispatchThreadsWithIndirectBuffer:);
         tmp.sel_barrier = @selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:);
         tmp.fn_pso = (kk_enc_set_obj_imp)kk_lookup_direct_imp(cls, tmp.sel_pso);
         tmp.fn_arg = (kk_enc_set_obj_imp)kk_lookup_direct_imp(cls, tmp.sel_arg);
         tmp.fn_disp = (kk_cenc_disp_imp)kk_lookup_direct_imp(cls, tmp.sel_disp);
         tmp.fn_disp_ind_tg = (kk_cenc_disp_ind_tg_imp)kk_lookup_direct_imp(cls, tmp.sel_disp_ind_tg);
         tmp.fn_disp_ind_th = (kk_cenc_disp_ind_th_imp)kk_lookup_direct_imp(cls, tmp.sel_disp_ind_th);
         tmp.fn_barrier = (kk_enc_barrier_enc_imp)kk_lookup_direct_imp(cls, tmp.sel_barrier);
         g_kk_cenc_imps = tmp;
         atomic_store_explicit(&g_kk_cenc_cls, cls, memory_order_release);
      }
      pthread_mutex_unlock(&g_kk_cenc_imp_lock);
      if (cls == atomic_load_explicit(&g_kk_cenc_cls, memory_order_acquire))
         return &g_kk_cenc_imps;
   }
   return NULL;
}

static pthread_once_t g_light_barriers_once = PTHREAD_ONCE_INIT;
static int g_light_barriers_enabled = 1;

static void
kk_light_barriers_init(void)
{
   const char *env = getenv("MADEIRA_KK_LIGHT_BARRIERS");
   g_light_barriers_enabled = (env && strcmp(env, "0") == 0) ? 0 : 1;
}

bool
mtl_light_barriers_enabled(void)
{
   pthread_once(&g_light_barriers_once, kk_light_barriers_init);
   return g_light_barriers_enabled != 0;
}

static inline MTL4VisibilityOptions
kk_barrier_visibility(bool alias_visibility)
{
   if (alias_visibility || !mtl_light_barriers_enabled())
      return MTL4VisibilityOptionResourceAlias;
   return MTL4VisibilityOptionDevice;
}

/* Common encoder utils */
void
mtl_end_encoding(void *encoder)
{
   id<MTL4CommandEncoder> enc = (id<MTL4CommandEncoder>)encoder;
   [enc endEncoding];
}

void
mtl_barrier_after_stages_opts(void *encoder, enum mtl_stages after_stages,
                              enum mtl_stages before_queue_stages,
                              bool alias_visibility)
{
   id<MTL4CommandEncoder> enc = (id<MTL4CommandEncoder>)encoder;
   [enc barrierAfterStages:(MTLStages)after_stages beforeQueueStages:(MTLStages)before_queue_stages
        visibilityOptions:kk_barrier_visibility(alias_visibility)];
}

void
mtl_barrier_after_stages(void *encoder, enum mtl_stages after_stages,
                         enum mtl_stages before_queue_stages)
{
   mtl_barrier_after_stages_opts(encoder, after_stages, before_queue_stages, false);
}

void
mtl_barrier_after_encoder_stages_opts(void *encoder, enum mtl_stages after_stages,
                                      enum mtl_stages before_queue_stages,
                                      bool alias_visibility)
{
   id<MTL4CommandEncoder> enc = (id<MTL4CommandEncoder>)encoder;
   MTL4VisibilityOptions vis = kk_barrier_visibility(alias_visibility);
   if (__builtin_expect(kk_enc_imp_cache_enabled(), 1)) {
      Class cls = object_getClass(enc);
      if (cls == atomic_load_explicit(&g_kk_renc_cls, memory_order_acquire) &&
          g_kk_renc_imps.fn_barrier) {
         g_kk_renc_imps.fn_barrier(enc, g_kk_renc_imps.sel_barrier,
                                   (MTLStages)after_stages,
                                   (MTLStages)before_queue_stages, vis);
         return;
      }
      if (cls == atomic_load_explicit(&g_kk_cenc_cls, memory_order_acquire) &&
          g_kk_cenc_imps.fn_barrier) {
         g_kk_cenc_imps.fn_barrier(enc, g_kk_cenc_imps.sel_barrier,
                                   (MTLStages)after_stages,
                                   (MTLStages)before_queue_stages, vis);
         return;
      }
   }
   [enc barrierAfterEncoderStages:(MTLStages)after_stages beforeEncoderStages:(MTLStages)before_queue_stages
        visibilityOptions:vis];
}

void
mtl_barrier_after_encoder_stages(void *encoder, enum mtl_stages after_stages,
                                 enum mtl_stages before_queue_stages)
{
   mtl_barrier_after_encoder_stages_opts(encoder, after_stages, before_queue_stages, false);
}

void
mtl_barrier_after_queue_stages_opts(void *encoder,
                                    enum mtl_stages after_queue_stages,
                                    enum mtl_stages before_stages,
                                    bool alias_visibility)
{
   id<MTL4CommandEncoder> enc = (id<MTL4CommandEncoder>)encoder;
   [enc barrierAfterQueueStages:(MTLStages)after_queue_stages
                   beforeStages:(MTLStages)before_stages
              visibilityOptions:kk_barrier_visibility(alias_visibility)];
}

void
mtl_barrier_after_queue_stages(void *encoder,
                               enum mtl_stages after_queue_stages,
                               enum mtl_stages before_stages)
{
   mtl_barrier_after_queue_stages_opts(encoder, after_queue_stages, before_stages, false);
}

void
mtl_update_fence(void *encoder, mtl_fence *fence, enum mtl_stages after_stages)
{
   id<MTL4CommandEncoder> enc = (id<MTL4CommandEncoder>)encoder;
   id<MTLFence> f = (id<MTLFence>)fence;
   [enc updateFence:f afterEncoderStages:(MTLStages)after_stages];
}

void
mtl_wait_for_fence(void *encoder, mtl_fence *fence,
                   enum mtl_stages before_stages)
{
   id<MTL4CommandEncoder> enc = (id<MTL4CommandEncoder>)encoder;
   id<MTLFence> f = (id<MTLFence>)fence;
   [enc waitForFence:f beforeEncoderStages:(MTLStages)before_stages];
}

void
mtl_encoder_set_label(void *encoder, const char *label)
{
   @autoreleasepool {
      id<MTL4CommandEncoder> enc = (id<MTL4CommandEncoder>)encoder;
      enc.label = @(label);
   }
}

void
mtl_encoder_insert_debug_signpost(void *encoder, const char *label)
{
   @autoreleasepool {
      id<MTL4CommandEncoder> enc = (id<MTL4CommandEncoder>)encoder;
      [enc insertDebugSignpost:@(label)];
   }
}

void
mtl_encoder_push_debug_group(void *encoder, const char *label)
{
   @autoreleasepool {
      id<MTL4CommandEncoder> enc = (id<MTL4CommandEncoder>)encoder;
      [enc pushDebugGroup:@(label)];
   }
}

void
mtl_encoder_pop_debug_group(void *encoder)
{
   id<MTL4CommandEncoder> enc = (id<MTL4CommandEncoder>)encoder;
   [enc popDebugGroup];
}

/* MTLComputeEncoder */
mtl_compute_encoder *
mtl_new_compute_command_encoder(mtl_command_buffer *cmd_buffer)
{
   @autoreleasepool {
      id<MTL4CommandBuffer> cmd_buf = (id<MTL4CommandBuffer>)cmd_buffer;
      return [[cmd_buf computeCommandEncoder] retain];
   }
}

void
mtl_copy_from_buffer_to_buffer(mtl_compute_encoder *encoder,
                               mtl_buffer *src_buf, size_t src_offset,
                               mtl_buffer *dst_buf, size_t dst_offset,
                               size_t size)
{
   id<MTL4ComputeCommandEncoder> enc = (id<MTL4ComputeCommandEncoder>)encoder;
   id<MTLBuffer> mtl_src_buffer = (id<MTLBuffer>)src_buf;
   id<MTLBuffer> mtl_dst_buffer = (id<MTLBuffer>)dst_buf;
   [enc copyFromBuffer:mtl_src_buffer sourceOffset:src_offset toBuffer:mtl_dst_buffer destinationOffset:dst_offset size:size];
}

void
mtl_copy_from_buffer_to_texture(mtl_compute_encoder *encoder,
                                struct mtl_buffer_image_copy *data)
{
   const MTLSize size = MTLSizeMake(data->image_size.x, data->image_size.y, data->image_size.z);
   const MTLOrigin origin = MTLOriginMake(data->image_origin.x, data->image_origin.y, data->image_origin.z);
   id<MTL4ComputeCommandEncoder> enc = (id<MTL4ComputeCommandEncoder>)encoder;
   id<MTLBuffer> buffer = (id<MTLBuffer>)data->buffer;
   id<MTLTexture> image = (id<MTLTexture>)data->image;
   [enc copyFromBuffer:buffer
          sourceOffset:data->buffer_offset_B
     sourceBytesPerRow:data->buffer_stride_B
   sourceBytesPerImage:data->buffer_2d_image_size_B
            sourceSize:size
             toTexture:image
      destinationSlice:data->image_slice
      destinationLevel:data->image_level
     destinationOrigin:origin
               options:(MTLBlitOption)data->options];
}

void
mtl_copy_from_texture_to_buffer(mtl_compute_encoder *encoder,
                                struct mtl_buffer_image_copy *data)
{
   const MTLSize size = MTLSizeMake(data->image_size.x, data->image_size.y, data->image_size.z);
   const MTLOrigin origin = MTLOriginMake(data->image_origin.x, data->image_origin.y, data->image_origin.z);
   id<MTL4ComputeCommandEncoder> enc = (id<MTL4ComputeCommandEncoder>)encoder;
   id<MTLBuffer> buffer = (id<MTLBuffer>)data->buffer;
   id<MTLTexture> image = (id<MTLTexture>)data->image;
   [enc copyFromTexture:image
            sourceSlice:data->image_slice
            sourceLevel:data->image_level
           sourceOrigin:origin
             sourceSize:size
               toBuffer:buffer
      destinationOffset:data->buffer_offset_B
    destinationBytesPerRow:data->buffer_stride_B
  destinationBytesPerImage:data->buffer_2d_image_size_B
                options:(MTLBlitOption)data->options];
}

void
mtl_copy_from_texture_to_texture(mtl_compute_encoder *encoder,
                                 mtl_texture *src_tex_handle, size_t src_slice,
                                 size_t src_level, struct mtl_origin src_origin,
                                 struct mtl_size src_size,
                                 mtl_texture *dst_tex_handle, size_t dst_slice,
                                 size_t dst_level, struct mtl_origin dst_origin)
{
   MTLOrigin mtl_src_origin = MTLOriginMake(src_origin.x, src_origin.y, src_origin.z);
   MTLSize mtl_src_size = MTLSizeMake(src_size.x, src_size.y, src_size.z);
   MTLOrigin mtl_dst_origin = MTLOriginMake(dst_origin.x, dst_origin.y, dst_origin.z);
   id<MTLTexture> mtl_dst_tex = (id<MTLTexture>)dst_tex_handle;
   id<MTL4ComputeCommandEncoder> enc = (id<MTL4ComputeCommandEncoder>)encoder;
   id<MTLTexture> mtl_src_tex = (id<MTLTexture>)src_tex_handle;
   [enc copyFromTexture:mtl_src_tex
            sourceSlice:src_slice
            sourceLevel:src_level
           sourceOrigin:mtl_src_origin
             sourceSize:mtl_src_size
              toTexture:mtl_dst_tex
       destinationSlice:dst_slice
       destinationLevel:dst_level
      destinationOrigin:mtl_dst_origin];
}

void
mtl_compute_set_pipeline_state(mtl_compute_encoder *encoder,
                               mtl_compute_pipeline_state *state_handle)
{
   id<MTL4ComputeCommandEncoder> enc = (id<MTL4ComputeCommandEncoder>)encoder;
   id<MTLComputePipelineState> state = (id<MTLComputePipelineState>)state_handle;
   const struct kk_cenc_imps *imps = kk_get_cenc_imps(enc);
   if (__builtin_expect(imps && imps->fn_pso, 1)) {
      imps->fn_pso(enc, imps->sel_pso, state);
      return;
   }
   [enc setComputePipelineState:state];
}

void
mtl_compute_set_argument_table(mtl_compute_encoder *encoder,
                               mtl_argument_table *table)
{
   id<MTL4ComputeCommandEncoder> enc = (id<MTL4ComputeCommandEncoder>)encoder;
   id<MTL4ArgumentTable> t = (id<MTL4ArgumentTable>)table;
   const struct kk_cenc_imps *imps = kk_get_cenc_imps(enc);
   if (__builtin_expect(imps && imps->fn_arg, 1)) {
      imps->fn_arg(enc, imps->sel_arg, t);
      return;
   }
   [enc setArgumentTable:t];
}

void
mtl_dispatch_threads(mtl_compute_encoder *encoder,
                     struct mtl_size grid_size, struct mtl_size local_size)
{
   id<MTL4ComputeCommandEncoder> enc = (id<MTL4ComputeCommandEncoder>)encoder;
   MTLSize thread_count = MTLSizeMake(grid_size.x, grid_size.y, grid_size.z);
   MTLSize threads_per_threadgroup = MTLSizeMake(local_size.x, local_size.y,
                                                 local_size.z);
   const struct kk_cenc_imps *imps = kk_get_cenc_imps(enc);
   if (__builtin_expect(imps && imps->fn_disp, 1)) {
      imps->fn_disp(enc, imps->sel_disp, thread_count, threads_per_threadgroup);
      return;
   }
   [enc dispatchThreads:thread_count threadsPerThreadgroup:threads_per_threadgroup];
}

void
mtl_dispatch_threadgroups_with_indirect_buffer(mtl_compute_encoder *encoder,
                                               uint64_t addr,
                                               struct mtl_size local_size)
{
   id<MTL4ComputeCommandEncoder> enc = (id<MTL4ComputeCommandEncoder>)encoder;
   MTLSize threads_per_threadgroup = MTLSizeMake(local_size.x,
                                                 local_size.y,
                                                 local_size.z);
   const struct kk_cenc_imps *imps = kk_get_cenc_imps(enc);
   if (__builtin_expect(imps && imps->fn_disp_ind_tg, 1)) {
      imps->fn_disp_ind_tg(enc, imps->sel_disp_ind_tg, addr,
                           threads_per_threadgroup);
      return;
   }
   [enc dispatchThreadgroupsWithIndirectBuffer:addr threadsPerThreadgroup:threads_per_threadgroup];
}

void
mtl_dispatch_threads_with_indirect_buffer(mtl_compute_encoder *encoder,
                                          uint64_t addr)
{
   id<MTL4ComputeCommandEncoder> enc = (id<MTL4ComputeCommandEncoder>)encoder;
   const struct kk_cenc_imps *imps = kk_get_cenc_imps(enc);
   if (__builtin_expect(imps && imps->fn_disp_ind_th, 1)) {
      imps->fn_disp_ind_th(enc, imps->sel_disp_ind_th, addr);
      return;
   }
   [enc dispatchThreadsWithIndirectBuffer:addr];
}

/* MTLRenderEncoder */

/* Encoder commands */
mtl_render_encoder *
mtl_new_render_command_encoder_with_descriptor(
   mtl_command_buffer *command_buffer, mtl_render_pass_descriptor *descriptor)
{
   @autoreleasepool {
      id<MTL4CommandBuffer> cmd = (id<MTL4CommandBuffer>)command_buffer;
      MTL4RenderPassDescriptor *desc = (MTL4RenderPassDescriptor *)descriptor;
      return [[cmd renderCommandEncoderWithDescriptor:desc] retain];
   }
}

void
mtl_set_viewports(mtl_render_encoder *encoder, struct mtl_viewport *viewports,
                  uint32_t count)
{
   id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
   MTLViewport *vps = (MTLViewport *)viewports;
   const struct kk_renc_imps *imps = kk_get_renc_imps(enc);
   if (__builtin_expect(imps && imps->fn_vps, 1)) {
      imps->fn_vps(enc, imps->sel_vps, vps, count);
      return;
   }
   [enc setViewports:vps count:count];
}

void
mtl_set_scissor_rects(mtl_render_encoder *encoder,
                      struct mtl_scissor_rect *scissor_rects, uint32_t count)
{
   id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
   MTLScissorRect *rects = (MTLScissorRect *)scissor_rects;
   const struct kk_renc_imps *imps = kk_get_renc_imps(enc);
   if (__builtin_expect(imps && imps->fn_scs, 1)) {
      imps->fn_scs(enc, imps->sel_scs, rects, count);
      return;
   }
   [enc setScissorRects:rects count:count];
}

void
mtl_render_set_pipeline_state(mtl_render_encoder *encoder,
                              mtl_render_pipeline_state *pipeline)
{
   id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
   id<MTLRenderPipelineState> pipe = (id<MTLRenderPipelineState>)pipeline;
   const struct kk_renc_imps *imps = kk_get_renc_imps(enc);
   if (__builtin_expect(imps && imps->fn_pso, 1)) {
      imps->fn_pso(enc, imps->sel_pso, pipe);
      return;
   }
   [enc setRenderPipelineState:pipe];
}

void
mtl_set_depth_stencil_state(mtl_render_encoder *encoder,
                            mtl_depth_stencil_state *state)
{
   id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
   id<MTLDepthStencilState> s = (id<MTLDepthStencilState>)state;
   const struct kk_renc_imps *imps = kk_get_renc_imps(enc);
   if (__builtin_expect(imps && imps->fn_ds, 1)) {
      imps->fn_ds(enc, imps->sel_ds, s);
      return;
   }
   [enc setDepthStencilState:s];
}

void
mtl_set_stencil_references(mtl_render_encoder *encoder, uint32_t front,
                           uint32_t back)
{
   id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
   const struct kk_renc_imps *imps = kk_get_renc_imps(enc);
   if (__builtin_expect(imps && imps->fn_stref, 1)) {
      imps->fn_stref(enc, imps->sel_stref, front, back);
      return;
   }
   [enc setStencilFrontReferenceValue:front backReferenceValue:back];
}

void
mtl_set_triangle_fill_mode(mtl_render_encoder *encoder,
                           enum mtl_triangle_fill_mode mode)
{
   id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
   const struct kk_renc_imps *imps = kk_get_renc_imps(enc);
   if (__builtin_expect(imps && imps->fn_fill, 1)) {
      imps->fn_fill(enc, imps->sel_fill, (MTLTriangleFillMode)mode);
      return;
   }
   [enc setTriangleFillMode:(MTLTriangleFillMode)mode];
}

void
mtl_set_front_face_winding(mtl_render_encoder *encoder,
                           enum mtl_winding winding)
{
   id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
   const struct kk_renc_imps *imps = kk_get_renc_imps(enc);
   if (__builtin_expect(imps && imps->fn_wind, 1)) {
      imps->fn_wind(enc, imps->sel_wind, (MTLWinding)winding);
      return;
   }
   [enc setFrontFacingWinding:(MTLWinding)winding];
}

void
mtl_set_cull_mode(mtl_render_encoder *encoder, enum mtl_cull_mode mode)
{
   id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
   const struct kk_renc_imps *imps = kk_get_renc_imps(enc);
   if (__builtin_expect(imps && imps->fn_cull, 1)) {
      imps->fn_cull(enc, imps->sel_cull, (MTLCullMode)mode);
      return;
   }
   [enc setCullMode:(MTLCullMode)mode];
}

void
mtl_set_visibility_result_mode(mtl_render_encoder *encoder,
                               enum mtl_visibility_result_mode mode,
                               size_t offset)
{
   id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
   const struct kk_renc_imps *imps = kk_get_renc_imps(enc);
   if (__builtin_expect(imps && imps->fn_vis, 1)) {
      imps->fn_vis(enc, imps->sel_vis, (MTLVisibilityResultMode)mode, offset);
      return;
   }
   [enc setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:offset];
}

void
mtl_set_depth_bias(mtl_render_encoder *encoder, float depth_bias,
                   float slope_scale, float clamp)
{
   id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
   const struct kk_renc_imps *imps = kk_get_renc_imps(enc);
   if (__builtin_expect(imps && imps->fn_bias, 1)) {
      imps->fn_bias(enc, imps->sel_bias, depth_bias, slope_scale, clamp);
      return;
   }
   [enc setDepthBias:depth_bias slopeScale:slope_scale clamp:clamp];
}

void
mtl_set_depth_clip_mode(mtl_render_encoder *encoder,
                        enum mtl_depth_clip_mode mode)
{
   id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
   const struct kk_renc_imps *imps = kk_get_renc_imps(enc);
   if (__builtin_expect(imps && imps->fn_clip, 1)) {
      imps->fn_clip(enc, imps->sel_clip, (MTLDepthClipMode)mode);
      return;
   }
   [enc setDepthClipMode:(MTLDepthClipMode)mode];
}

void
mtl_set_depth_test_bounds(mtl_render_encoder *encoder, float min, float max)
{
   id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
   const struct kk_renc_imps *imps = kk_get_renc_imps(enc);
   if (__builtin_expect(imps && imps->fn_bounds, 1)) {
      imps->fn_bounds(enc, imps->sel_bounds, min, max);
      return;
   }
   [enc setDepthTestMinBound:min maxBound:max];
}

void
mtl_set_vertex_amplification_count(mtl_render_encoder *encoder,
                                   uint32_t *layer_ids, uint32_t id_count)
{
   id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
   MTLVertexAmplificationViewMapping mappings[32];
   for (uint32_t i = 0u; i < id_count; ++i) {
      mappings[i].renderTargetArrayIndexOffset = layer_ids[i];
      mappings[i].viewportArrayIndexOffset = 0u;
   }
   [enc setVertexAmplificationCount:id_count viewMappings:mappings];
}

void
mtl_render_set_argument_table(mtl_render_encoder *encoder,
                              mtl_argument_table *table,
                              enum mtl_render_stages stages)
{
   id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
   id<MTL4ArgumentTable> t = (id<MTL4ArgumentTable>)table;
   const struct kk_renc_imps *imps = kk_get_renc_imps(enc);
   if (__builtin_expect(imps && imps->fn_arg, 1)) {
      imps->fn_arg(enc, imps->sel_arg, t, (MTLRenderStages)stages);
      return;
   }
   [enc setArgumentTable:t atStages:(MTLRenderStages)stages];
}

void
mtl_draw_primitives(mtl_render_encoder *encoder,
                    enum mtl_primitive_type primitve_type, uint32_t vertexStart,
                    uint32_t vertexCount, uint32_t instanceCount,
                    uint32_t baseInstance)
{
   id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
   MTLPrimitiveType type = (MTLPrimitiveType)primitve_type;
   const struct kk_renc_imps *imps = kk_get_renc_imps(enc);
   if (__builtin_expect(imps && imps->fn_draw, 1)) {
      imps->fn_draw(enc, imps->sel_draw, type, vertexStart, vertexCount,
                    instanceCount, baseInstance);
      return;
   }
   [enc drawPrimitives:type vertexStart:vertexStart vertexCount:vertexCount instanceCount:instanceCount baseInstance:baseInstance];
}

void
mtl_draw_indexed_primitives(mtl_render_encoder *encoder,
                            enum mtl_primitive_type primitve_type,
                            uint32_t index_count,
                            enum mtl_index_type index_type, uint64_t index_addr,
                            uint64_t index_buffer_length,
                            uint32_t instance_count, int32_t base_vertex,
                            uint32_t base_instance)
{
   id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
   MTLIndexType ndx_type = (MTLIndexType)index_type;
   MTLPrimitiveType primitive = (MTLPrimitiveType)primitve_type;
   const struct kk_renc_imps *imps = kk_get_renc_imps(enc);
   if (__builtin_expect(imps && imps->fn_draw_idx, 1)) {
      imps->fn_draw_idx(enc, imps->sel_draw_idx, primitive, index_count,
                        ndx_type, index_addr, index_buffer_length,
                        instance_count, base_vertex, base_instance);
      return;
   }
   [enc drawIndexedPrimitives:primitive
                   indexCount:index_count
                    indexType:ndx_type
                  indexBuffer:index_addr
            indexBufferLength:index_buffer_length
                instanceCount:instance_count
                   baseVertex:base_vertex
                 baseInstance:base_instance];
}

void
mtl_draw_primitives_indirect(mtl_render_encoder *encoder,
                             enum mtl_primitive_type primitve_type,
                             uint64_t addr)
{
   id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
   const struct kk_renc_imps *imps = kk_get_renc_imps(enc);
   if (__builtin_expect(imps && imps->fn_draw_ind, 1)) {
      imps->fn_draw_ind(enc, imps->sel_draw_ind,
                        (MTLPrimitiveType)primitve_type, addr);
      return;
   }
   [enc drawPrimitives:(MTLPrimitiveType)primitve_type indirectBuffer:addr];
}

void
mtl_draw_indexed_primitives_indirect(mtl_render_encoder *encoder,
                                     enum mtl_primitive_type primitve_type,
                                     enum mtl_index_type index_type,
                                     uint64_t index_addr,
                                     uint64_t index_buffer_length,
                                     uint64_t addr)
{
   id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
   MTLPrimitiveType type = (MTLPrimitiveType)primitve_type;
   MTLIndexType ndx_type = (MTLIndexType)index_type;
   const struct kk_renc_imps *imps = kk_get_renc_imps(enc);
   if (__builtin_expect(imps && imps->fn_draw_idx_ind, 1)) {
      imps->fn_draw_idx_ind(enc, imps->sel_draw_idx_ind, type, ndx_type,
                            index_addr, index_buffer_length, addr);
      return;
   }
   [enc drawIndexedPrimitives:type
                    indexType:ndx_type
                  indexBuffer:index_addr
            indexBufferLength:index_buffer_length
               indirectBuffer:addr];
}

void
mtl_compute_write_timestamp(mtl_compute_encoder *encoder,
                            mtl_counter_heap *heap, uint32_t index)
{
   id<MTL4ComputeCommandEncoder> enc =
      (id<MTL4ComputeCommandEncoder>)encoder;
   id<MTL4CounterHeap> h = (id<MTL4CounterHeap>)heap;
   [enc writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed
                             intoHeap:h
                              atIndex:index];
}

void
mtl_render_write_timestamp(mtl_render_encoder *encoder,
                           enum mtl_render_stages stage, mtl_counter_heap *heap,
                           uint32_t index)
{
   id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
   id<MTL4CounterHeap> h = (id<MTL4CounterHeap>)heap;
   [enc writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed
                           afterStage:(MTLRenderStages)stage
                             intoHeap:h
                              atIndex:index];
}


void
mtl_render_set_color_store_action(mtl_render_encoder *encoder,
                                  enum mtl_store_action action,
                                  uint32_t index)
{
     id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
     [enc setColorStoreAction:(MTLStoreAction)action
                      atIndex:index];
}

void mtl_render_set_depth_store_action(mtl_render_encoder *encoder,
                                       enum mtl_store_action action)
{
     id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
     [enc setDepthStoreAction:(MTLStoreAction)action];
}

void mtl_render_set_stencil_store_action(mtl_render_encoder *encoder,
                                       enum mtl_store_action action)
{
     id<MTL4RenderCommandEncoder> enc = (id<MTL4RenderCommandEncoder>)encoder;
     [enc setStencilStoreAction:(MTLStoreAction)action];
}
