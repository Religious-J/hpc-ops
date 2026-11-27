// Copyright (C) 2026 Tencent.

#include <algorithm>
#include <cub/block/block_scan.cuh>

#include "src/fuse_moe/fuse_moe.h"
#include "src/fuse_moe/fuse_moe_cp_async.h"
#include "src/fuse_moe/fuse_moe_w4a8.h"
#include "src/fuse_moe/sm90/w4a8_quant.cuh"
#include "src/group_gemm/group_gemm_w4a8.h"

namespace hpc {
namespace fuse_moe {

bool fuse_moe_w4a8_warp_decode_async(void *output, const void *x, const float *x_scale,
                                     const void *w13, const uint8_t *s13, const float *ss13,
                                     const void *w2, const uint8_t *s2, const float *ss2,
                                     const int *ids, const float *weights, void *middle_bf16,
                                     void *middle_fp8, float *middle_scale, int num_seq, int top_k,
                                     cudaStream_t stream, bool w2_k32 = false,
                                     bool w2_n128 = false);

namespace {

constexpr int kExperts = 256, kHidden = 2048, kIntermediate = 512;
constexpr int kWarpDecodeMaxRoutes = 8;
constexpr int kSmallTopK = 8, kSmallBatchTokens = 12, kSmallTileM = 8;
constexpr int kQuantValuesPerThread = 4;
constexpr int kExtendedBatchMin = kSmallBatchTokens + 1, kExtendedBatchMax = 128;
constexpr int kRouteBuilderBlocks = 8;

// CTA 0 builds both native GEMM maps. Other CTAs quantize disjoint input segments.
__global__ void prepare_small_top8(const __nv_bfloat16 *x, __nv_fp8_e4m3 *a, float *scales,
                                   const int *ids, int *indices, int *positions, int *lengths,
                                   int *offsets, int4 *map13, int4 *map2, int columns13,
                                   int columns2, int rows, int *selected_tile_n) {
  const int t = threadIdx.x;
  if (blockIdx.x != 0) {
    const int element = ((blockIdx.x - 1) * blockDim.x + t) * kQuantValuesPerThread;
    const auto values = to<float>(load<__nv_bfloat162, 2>(x + element));
    w4a8_kernels::quantize_w4a8_group(values, a + element, scales + element / 128);
    return;
  }

  __shared__ int starts[kExperts];
  starts[t] = 0;
  __syncthreads();
  const int expert = t < rows ? ids[t] : -1;
  const bool valid = static_cast<unsigned>(expert) < kExperts;
  const int rank = valid ? atomicAdd(starts + expert, 1) : -1;
  __syncthreads();
  const int count = starts[t];
  const int tiles = (count + kSmallTileM - 1) / kSmallTileM;

  // One scan gives both prefixes. The tile sum fits below kRadix, so it cannot carry.
  constexpr unsigned kRadix = 1u << 16;
  static_assert(kSmallBatchTokens * kSmallTopK < kRadix &&
                kSmallBatchTokens * kSmallTopK <= kExperts);
  using Scan = cub::BlockScan<unsigned, kExperts>;
  __shared__ typename Scan::TempStorage scratch;
  unsigned prefix, total;
  Scan(scratch).ExclusiveSum(count * kRadix + tiles, prefix, total);
  starts[t] = prefix / kRadix;
  lengths[t] = count;
  offsets[t] = starts[t];
  const int active_tiles = total % kRadix;
  if (selected_tile_n != nullptr) {
    const int threshold = rows == 7 * kSmallTopK ? 35 : 47;
    const bool paired = active_tiles > threshold;
    if (paired) columns13 /= 2;
    if (t == 0) *selected_tile_n = paired ? 256 : 128;
  }
  if (t == 0) offsets[kExperts] = total / kRadix;
  __syncthreads();
  if (t < rows) {
    const int pos = valid ? starts[expert] + rank : -1;
    positions[t] = pos;
    if (valid) indices[pos] = t / kSmallTopK;
  }
  // At most one M tile per route. Reset padded tasks on every graph replay.
  auto write_map = [&](int4 *map, int columns, int bounds) {
    for (int m = 0; m < tiles; ++m)
      for (int n = 0; n < columns; ++n)
        map[((prefix % kRadix) + m) * columns + n] = {t, m, n, bounds};
    for (int i = active_tiles * columns + t; i < rows * columns; i += kExperts)
      map[i] = {-1, 0, 0, 0};
  };
  write_map(map13, columns13, 0);
  write_map(map2, columns2, (count << 16) | starts[t]);
}

// Each routing CTA builds the same prefixes. CTA 0 publishes the inverse
// route map, and the eight CTAs divide disjoint task-map ranges among their warps.
template <int kRoutesPerThread>
__global__ void prepare_extended_top8(const __nv_bfloat16 *x, __nv_fp8_e4m3 *a, float *scales,
                                      const int *ids, int *indices, int *positions, int *lengths,
                                      int *offsets, int4 *map13, int4 *map2, int columns13,
                                      int columns2, int capacity13, int capacity2, int rows) {
  const int t = threadIdx.x;
  if (blockIdx.x >= kRouteBuilderBlocks) {
    const int element =
        ((blockIdx.x - kRouteBuilderBlocks) * blockDim.x + t) * kQuantValuesPerThread;
    const auto values = to<float>(load<__nv_bfloat162, 2>(x + element));
    w4a8_kernels::quantize_w4a8_group(values, a + element, scales + element / 128);
    return;
  }

  __shared__ int starts[kExperts + (kRoutesPerThread <= 2)];
  starts[t] = 0;
  __syncthreads();
  int experts[kRoutesPerThread], ranks[kRoutesPerThread];
#pragma unroll
  for (int slot = 0; slot < kRoutesPerThread; ++slot) {
    const int route = t + slot * kExperts;
    const int expert = route < rows ? ids[route] : -1;
    experts[slot] = expert;
    ranks[slot] = static_cast<unsigned>(expert) < kExperts ? atomicAdd(starts + expert, 1) : -1;
  }
  __syncthreads();

  const int count = starts[t];
  constexpr int tile_m = kRoutesPerThread <= 2 ? 8 : 16;
  const int tiles = (count + tile_m - 1) / tile_m;
  constexpr unsigned kRadix = 1u << 16;
  static_assert(kExtendedBatchMax * kSmallTopK < kRadix &&
                kExtendedBatchMax * kSmallTopK == 4 * kExperts);
  using Scan = cub::BlockScan<unsigned, kExperts>;
  __shared__ typename Scan::TempStorage scratch;
  __shared__ int tile_offsets[kExperts + 1];
  unsigned prefix, total;
  Scan(scratch).ExclusiveSum(count * kRadix + tiles, prefix, total);
  starts[t] = prefix / kRadix;
  tile_offsets[t] = prefix % kRadix;
  const int active_tiles = total % kRadix;
  if (t == 0) {
    tile_offsets[kExperts] = active_tiles;
    if constexpr (kRoutesPerThread <= 2) starts[kExperts] = total / kRadix;
  }
  if (blockIdx.x == 0) {
    lengths[t] = count;
    offsets[t] = starts[t];
    if (t == 0) offsets[kExperts] = total / kRadix;
  }
  __syncthreads();

  if (blockIdx.x == 0) {
#pragma unroll
    for (int slot = 0; slot < kRoutesPerThread; ++slot) {
      const int route = t + slot * kExperts;
      if (route < rows) {
        const int rank = ranks[slot];
        const int pos = rank >= 0 ? starts[experts[slot]] + rank : -1;
        positions[route] = pos;
        if (pos >= 0) indices[pos] = route / kSmallTopK;
      }
    }
  }

  constexpr int kWarpSize = 32, kWarpsPerBlock = kExperts / kWarpSize;
  const int warp = t / kWarpSize, lane = t % kWarpSize;
  auto write_map = [&]<bool kEncodeBounds>(int4 *map, int columns, int capacity) {
    for (int expert = blockIdx.x * kWarpsPerBlock + warp; expert < kExperts;
         expert += kRouteBuilderBlocks * kWarpsPerBlock) {
      const int first = tile_offsets[expert];
      const int num_tiles = tile_offsets[expert + 1] - first;
      int bounds = 0;
      if constexpr (kEncodeBounds) {
        const int row = starts[expert];
        bounds = ((starts[expert + 1] - row) << 16) | row;
      }
      for (int i = lane; i < num_tiles * columns; i += kWarpSize)
        map[first * columns + i] = {expert, i / columns, i % columns, bounds};
    }
    const int linear_thread = blockIdx.x * kExperts + t;
    for (int i = active_tiles * columns + linear_thread; i < capacity;
         i += kRouteBuilderBlocks * kExperts)
      map[i] = {-1, 0, 0, 0};
  };  // NOLINT(readability/braces): templated lambda.
  write_map.template operator()<false>(map13, columns13, capacity13);
  write_map.template operator()<(kRoutesPerThread <= 2)>(map2, columns2, capacity2);
}

constexpr int kReduceThreads = 64, kReduceValues = 2;
static_assert(kHidden == 2048 && kSmallTopK == 8);

__global__ __launch_bounds__(kReduceThreads) void reduce_small_top8_kernel(
    __nv_bfloat16 *output, const __nv_bfloat16 *values, const int *positions,
    const float *weights) {
  constexpr unsigned kFullWarp = 0xffffffffu;
  const int lane = threadIdx.x % 32;
  const int token = blockIdx.y;
  const int column = (blockIdx.x * kReduceThreads + threadIdx.x) * kReduceValues;
  const int route = token * kSmallTopK + lane;
  int lane_position = -1;
  float lane_weight = 0.0f;
  if (lane < kSmallTopK) {
    lane_position = positions[route];
    lane_weight = weights[route];
  }
  vec_t<float, kReduceValues> sum;
#pragma unroll
  for (int item = 0; item < kReduceValues; ++item) sum[item] = 0.0f;
  // Broadcast the route metadata to the warp while keeping the FP32 FMA order.
#pragma unroll
  for (int slot = 0; slot < kSmallTopK; ++slot) {
    const int row = __shfl_sync(kFullWarp, lane_position, slot);
    const float weight = __shfl_sync(kFullWarp, lane_weight, slot);
    if (row >= 0) {
      const auto data = to<float>(load<__nv_bfloat16, kReduceValues>(values + row * kHidden + column));
#pragma unroll
      for (int item = 0; item < kReduceValues; ++item)
        sum[item] = __fmaf_rn(data[item], weight, sum[item]);
    }
  }
  store(output + token * kHidden + column, to<__nv_bfloat16>(sum));
}

constexpr int kBufferedReduceThreads = 64, kBufferedReduceValues = 8;

__global__ __launch_bounds__(kBufferedReduceThreads) void reduce_m256_top8_buffered_kernel(
    __nv_bfloat16 *output, const __nv_bfloat16 *values, const int *positions,
    const float *weights) {
  constexpr unsigned kFullWarp = 0xffffffffu;
  const int thread = threadIdx.x;
  const int lane = thread % 32;
  const int token = blockIdx.y;
  const int column = (blockIdx.x * kBufferedReduceThreads + thread) * kBufferedReduceValues;
  const int route = token * kSmallTopK + lane;
  int lane_position = -1;
  float lane_weight = 0.0f;
  if (lane < kSmallTopK) {
    lane_position = positions[route];
    lane_weight = weights[route];
  }
  vec_t<__nv_bfloat16, kBufferedReduceValues> row_values[kSmallTopK];
  int rows[kSmallTopK];
  // Issue the independent loads first. Accumulate in the original route-slot order.
#pragma unroll
  for (int slot = 0; slot < kSmallTopK; ++slot) {
    rows[slot] = __shfl_sync(kFullWarp, lane_position, slot);
    if (rows[slot] >= 0)
      row_values[slot] = load<__nv_bfloat16, kBufferedReduceValues>(values + rows[slot] * kHidden + column);
  }
  vec_t<float, kBufferedReduceValues> sum;
#pragma unroll
  for (int item = 0; item < kBufferedReduceValues; ++item) sum[item] = 0.0f;
#pragma unroll
  for (int slot = 0; slot < kSmallTopK; ++slot) {
    const float weight = __shfl_sync(kFullWarp, lane_weight, slot);
    if (rows[slot] >= 0) {
      const auto data = to<float>(row_values[slot]);
#pragma unroll
      for (int item = 0; item < kBufferedReduceValues; ++item)
        sum[item] = __fmaf_rn(data[item], weight, sum[item]);
    }
  }
  store(output + token * kHidden + column, to<__nv_bfloat16>(sum));
}

struct Workspace {
  size_t bytes = 0;
  unsigned char *base;
  int rows, tasks13, tasks2;
  bool warp_decode, paired_gateup, small_route, extended_route;
  bool adaptive_m;
  group_gemm_cp_async::W4A8GemmPlan plan13, plan2;
  void *a13, *a2, *y13, *y2;
  float *as13, *as2;
  int *row_indices, *topk_pos, *seqlens, *cu_seqlens, *tiles, *cu_tiles;
  int4 *task_map13, *task_map2;
  int *selected_tile_n;
  int *selected_m = nullptr;

  void *take(size_t size) {
    size_t offset = bytes;
    bytes += (size + 255) / 256 * 256;
    return base ? base + offset : nullptr;
  }

  Workspace(void *memory, int m, int topk) : base(static_cast<unsigned char *>(memory)) {
    rows = m * topk;
    warp_decode = rows <= kWarpDecodeMaxRoutes || (m == 2 && topk == 8);
    a13 = take(size_t(m) * kHidden);
    as13 = static_cast<float *>(take(size_t(m) * kHidden / 128 * sizeof(float)));
    a2 = take(size_t(rows) * kIntermediate);
    as2 = static_cast<float *>(take(size_t(rows) * kIntermediate / 128 * sizeof(float)));
    if (warp_decode) {
      y13 = take(size_t(rows) * kIntermediate * sizeof(__nv_bfloat16));
      return;
    }
    adaptive_m = m == 256 && topk == kSmallTopK;
    plan13 = group_gemm_cp_async::group_gemm_w4a8_plan(rows, 2 * kIntermediate, kHidden);
    plan2 = group_gemm_cp_async::group_gemm_w4a8_plan(rows, kHidden, kIntermediate);
    paired_gateup = plan13.tile_n >= 256;
    small_route = topk == kSmallTopK && m <= kSmallBatchTokens && plan13.tile_m == kSmallTileM;
    // The existing count builder produces one shared M-tile prefix for both GEMMs.
    int active = rows < kExperts ? rows : kExperts;
    int max_tiles = (rows + active * (plan13.tile_m - 1)) / plan13.tile_m;
    tasks13 = max_tiles * (2 * kIntermediate / plan13.tile_n);
    tasks2 = max_tiles * (kHidden / plan2.tile_n);
    if (adaptive_m) {
      const int max_tiles40 = (rows + active * 39) / 40;
      tasks13 = std::max(tasks13, max_tiles40 * 4);
      tasks2 = std::max(tasks2, max_tiles40 * 8);
      selected_m = static_cast<int *>(take(sizeof(int)));
    }
    y13 = paired_gateup ? nullptr : take(size_t(rows) * 2 * kIntermediate * 2);
    y2 = take(size_t(rows) * kHidden * 2);
    row_indices = static_cast<int *>(take(size_t(rows) * sizeof(int)));
    topk_pos = static_cast<int *>(take(size_t(rows) * sizeof(int)));
    seqlens = static_cast<int *>(take(kExperts * sizeof(int)));
    cu_seqlens = static_cast<int *>(take((kExperts + 1) * sizeof(int)));
    const bool adaptive = small_route && (m == 7 || m == 8) && plan13.tile_n == 128;
    selected_tile_n = adaptive ? static_cast<int *>(take(sizeof(int))) : nullptr;
    extended_route = topk == kSmallTopK && m >= kExtendedBatchMin && m <= kExtendedBatchMax &&
                     plan13.tile_m == (rows <= 2 * kExperts ? 8 : 16);
    if (!small_route && !extended_route) {
      tiles = static_cast<int *>(take(kExperts * sizeof(int)));
      cu_tiles = static_cast<int *>(take((kExperts + 1) * sizeof(int)));
    }
    task_map13 = static_cast<int4 *>(take(size_t(tasks13) * sizeof(int4)));
    task_map2 = static_cast<int4 *>(take(size_t(tasks2) * sizeof(int4)));
  }
};

}  // namespace

size_t fuse_moe_w4a8_workspace_size(int num_seq, int top_k) {
  return Workspace(nullptr, num_seq, top_k).bytes;
}

bool fuse_moe_w4a8_async(void *output, const void *x, const void *w13, const uint8_t *s13,
                         const float *ss13, const void *w2, const uint8_t *s2, const float *ss2,
                         const int *ids, const float *weights, void *workspace, int num_seq,
                         int top_k, cudaStream_t stream, bool w2_k32, bool w2_n128) {
  if (num_seq == 0) return true;
  Workspace w(workspace, num_seq, top_k);
  if (w.warp_decode) {
    w4a8_quantize_async<kHidden, false>(x, w.a13, w.as13, num_seq, stream);
    return fuse_moe_w4a8_warp_decode_async(output, w.a13, w.as13, w13, s13, ss13, w2, s2, ss2, ids,
                                           weights, w.y13, w.a2, w.as2, num_seq, top_k, stream,
                                           w2_k32, w2_n128);
  }
  const int columns13 = 2 * kIntermediate / w.plan13.tile_n;
  const int columns2 = kHidden / w.plan2.tile_n;
  if (w.extended_route) {
    constexpr int blocks_per_token = kHidden / (kExperts * kQuantValuesPerThread);
    static_assert(kHidden % (kExperts * kQuantValuesPerThread) == 0);
    auto prepare = [&]<int kRoutesPerThread>() {
      prepare_extended_top8<kRoutesPerThread>
          <<<kRouteBuilderBlocks + num_seq * blocks_per_token, kExperts, 0, stream>>>(
              static_cast<const __nv_bfloat16 *>(x), static_cast<__nv_fp8_e4m3 *>(w.a13), w.as13,
              ids, w.row_indices, w.topk_pos, w.seqlens, w.cu_seqlens, w.task_map13, w.task_map2,
              columns13, columns2, w.tasks13, w.tasks2, w.rows);
    };  // NOLINT(readability/braces): templated lambda.
    if (w.rows <= kExperts)
      prepare.template operator()<1>();
    else if (w.rows <= 2 * kExperts)
      prepare.template operator()<2>();
    else
      prepare.template operator()<4>();
  } else if (w.small_route) {
    constexpr int blocks_per_token = kHidden / (kExperts * kQuantValuesPerThread);
    static_assert(kHidden % (kExperts * kQuantValuesPerThread) == 0);
    prepare_small_top8<<<1 + num_seq * blocks_per_token, kExperts, 0, stream>>>(
        static_cast<const __nv_bfloat16 *>(x), static_cast<__nv_fp8_e4m3 *>(w.a13), w.as13, ids,
        w.row_indices, w.topk_pos, w.seqlens, w.cu_seqlens, w.task_map13, w.task_map2, columns13,
        columns2, w.rows, w.selected_tile_n);
  } else {
    w4a8_quantize_async<kHidden, false>(x, w.a13, w.as13, num_seq, stream,
                                        num_seq > 128 ? w.seqlens : nullptr);
    if (w.adaptive_m) {
      fuse_moe_cp_async::count_and_build_indices_m256_async(
          ids, w.row_indices, w.topk_pos, w.seqlens, w.cu_seqlens, w.tiles, w.cu_tiles,
          w.task_map13, w.task_map2, w.tasks13, w.tasks2, w.selected_m, stream);
    } else {
      fuse_moe_cp_async::count_and_build_indices_async(
          ids, w.row_indices, w.topk_pos, w.seqlens, w.cu_seqlens, w.tiles, w.cu_tiles,
          w.task_map13, w.task_map2, columns13, columns2, w.tasks13, w.tasks2, num_seq, top_k,
          kExperts, 0, w.plan13.tile_m, stream);
    }
  }
  auto launch_w13 = [&](bool paired, int tasks, group_gemm_cp_async::W4A8W13Dispatch dispatch = {},
                        bool force_m40 = false) {
    static_assert(kHidden == 2048 && kIntermediate == 512);
    if ((num_seq == 4 || num_seq == 6 || num_seq == 8) && top_k == 8 && w2_n128)
      dispatch.down_prefetch_weights = static_cast<const uint8_t *>(w2);
    return group_gemm_cp_async::group_gemm_w4a8_async(
        paired ? w.a2 : w.y13, w.a13, w.as13, w13, s13, ss13, w.row_indices, w.seqlens,
        w.cu_seqlens, w.task_map13, tasks, num_seq, w.rows, 2 * kIntermediate, kHidden, stream,
        paired ? w.as2 : nullptr, dispatch, false, false, force_m40, w.selected_m);
  };
  if (w.adaptive_m) {
    if (!launch_w13(true, w.tasks13) || !launch_w13(true, w.tasks13, {}, true)) return false;
  } else if (w.selected_tile_n != nullptr) {
    // Only the chosen kernel reads the map written on this replay.
    if (!launch_w13(false, w.tasks13, {128, w.selected_tile_n}) ||
        !launch_w13(true, w.tasks13 / 2, {256, w.selected_tile_n}))
      return false;
    w4a8_quantize_async<kIntermediate, true>(w.y13, w.a2, w.as2, w.rows, stream, nullptr,
                                             w.selected_tile_n, w.cu_seqlens + kExperts);
  } else {
    if (!launch_w13(w.paired_gateup, w.tasks13)) return false;
    if (!w.paired_gateup)
      w4a8_quantize_async<kIntermediate, true>(w.y13, w.a2, w.as2, w.rows, stream);
  }
  const bool encoded_bounds = (w.small_route || w.extended_route) && w.plan2.tile_m == 8;
  auto launch_w2 = [&](bool force_m40) {
    return group_gemm_cp_async::group_gemm_w4a8_async(
        w.y2, w.a2, w.as2, w2, s2, ss2, nullptr, w.seqlens, encoded_bounds ? nullptr : w.cu_seqlens,
        w.task_map2, w.tasks2, w.rows, w.rows, kHidden, kIntermediate, stream, nullptr, {}, w2_k32,
        w2_n128, force_m40, w.selected_m);
  };
  if (!launch_w2(false) || (w.adaptive_m && !launch_w2(true))) return false;
  if (num_seq == 256 && top_k == kSmallTopK && get_sm_count() == 78) {
    constexpr int kColumns = kHidden / (kBufferedReduceThreads * kBufferedReduceValues);
    reduce_m256_top8_buffered_kernel<<<dim3(kColumns, num_seq), kBufferedReduceThreads, 0, stream>>>(
        static_cast<__nv_bfloat16 *>(output), static_cast<const __nv_bfloat16 *>(w.y2),
        w.topk_pos, weights);
    return cudaGetLastError() == cudaSuccess;
  }
  if (num_seq == 4 && top_k == kSmallTopK && get_sm_count() == 78) {
    constexpr int kColumns = kHidden / (kReduceThreads * kReduceValues);
    reduce_small_top8_kernel<<<dim3(kColumns, num_seq), kReduceThreads, 0, stream>>>(
        static_cast<__nv_bfloat16 *>(output), static_cast<const __nv_bfloat16 *>(w.y2),
        w.topk_pos, weights);
  } else {
    reduce_async(output, w.y2, w.topk_pos, weights, nullptr, w.rows, num_seq, kHidden, top_k, false,
                 stream);
  }
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace fuse_moe
}  // namespace hpc
