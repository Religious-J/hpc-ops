// Copyright (C) 2026 Tencent.

#include <cuda.h>

#include <type_traits>

#include "cute/tensor.hpp"
#include "cutlass/arch/barrier.h"
#include "src/fuse_moe/sm90/w4a8_quant.cuh"
#include "src/group_gemm/group_gemm_w4a8.h"
#include "src/group_gemm/sm90/cp_async/common.cuh"
#include "src/group_gemm/sm90/cp_async/w4a8_operand.cuh"
#include "src/utils/tma.cuh"
#include "src/utils/utils.h"

namespace hpc {
namespace group_gemm_cp_async {
namespace kernels {

struct DownPrefetch {
  const uint8_t *weights;
};

struct RoutedDownPrefetch : DownPrefetch {
  const int *tile_n;
};

struct SelectedM {
  const int *pointer;
};

template <class Config>
constexpr int w4a8_epilogue_offset() {
  constexpr int kAlignment = 128;
  constexpr int kOperandBytes = Config::kShmSize + Config::kTileM * sizeof(int);
  return (kOperandBytes + kAlignment - 1) / kAlignment * kAlignment;
}

// This is the existing hpc scatter-copy geometry, with source rows cached once
// per output tile and one co-staged FP32 g128 scale for each activation row.
// Weight loading/decoding is the only new arithmetic operand policy.
template <class Config, int kCopyM, class ActivationCopy, class SourceRows>
__device__ __forceinline__ void issue_w4a8_activation(ActivationCopy &destination,
                                                      float *shared_scale, const uint8_t *x,
                                                      const float *x_scale,
                                                      const SourceRows &sources, int scale_source,
                                                      int k_base, int k, int stage) {
  constexpr int kThreadsPerRow = Config::kTileK / 16;
  constexpr int kRowsPerIteration = 128 / kThreadsPerRow;
  constexpr int kIterations = (kCopyM + kRowsPerIteration - 1) / kRowsPerIteration;
  const int local_row = threadIdx.x / kThreadsPerRow;
  const int local_k = threadIdx.x % kThreadsPerRow * 16;
#pragma unroll
  for (int iteration = 0; iteration < kIterations; ++iteration) {
    const int row = iteration * kRowsPerIteration + local_row;
    if (row < kCopyM) {
      const int source = sources(iteration);
      const int valid_bytes = source >= 0 ? 16 : 0;
      const int64_t offset = static_cast<int64_t>(source >= 0 ? source : 0) * k + k_base + local_k;
      void *target = &destination(cute::Int<0>{}, iteration, cute::Int<0>{}, stage);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                   :
                   : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(target))), "l"(x + offset),
                     "r"(valid_bytes)
                   : "memory");
    }
  }
  if (threadIdx.x < kCopyM) {
    const int row = threadIdx.x;
    const int source = scale_source;
    const int64_t offset =
        static_cast<int64_t>(source >= 0 ? source : 0) * (k / 128) + k_base / 128;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                 :
                 : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(shared_scale + row))),
                   "l"(x_scale + offset), "r"(source >= 0 ? 4 : 0)
                 : "memory");
  }
}

template <class Config, bool kGather, class TmaA, class TmaAS, bool kFineTail, class RouteTile,
          bool kEncodedBounds, bool kW2K32 = false, class TmaW = decltype(nullptr),
          bool kN128Weights = false>
__global__ void __launch_bounds__(Config::kThreads,
                                  kGather &&Config::kTileM == 8 && Config::kTileN == 256 ? 3 : 2)
    group_gemm_w4a8_kernel(void *__restrict__ output, const void *__restrict__ input,
                           const float *__restrict__ input_scale,
                           const int32_t *__restrict__ weight, const uint8_t *__restrict__ relative,
                           const float *__restrict__ common_scale,
                           const int *__restrict__ row_indices, const int *__restrict__ seqlens,
                           const int *__restrict__ cu_seqlens, const int4 *__restrict__ task_map,
                           int task_map_len, int source_rows, float *__restrict__ output_scale,
                           const __grid_constant__ TmaA tma_a, const __grid_constant__ TmaAS tma_as,
                           RouteTile selected_tile_n, const __grid_constant__ TmaW tma_w) {
  if constexpr (std::is_same_v<RouteTile, SelectedM>) {
    if (*selected_tile_n.pointer != Config::kTileM) return;
  } else if constexpr (!std::is_same_v<RouteTile, decltype(nullptr)> &&
                       !std::is_same_v<RouteTile, DownPrefetch>) {
    static_assert(kGather && Config::kTileM == 8 &&
                  (Config::kTileN == 128 || Config::kTileN == 256));
    // Even the inactive wide grid must wait for the narrow producer before it exits.
    if constexpr (Config::kTileN == 256) cudaGridDependencySynchronize();
    const int *chosen_n;
    if constexpr (std::is_same_v<RouteTile, RoutedDownPrefetch>) {
      chosen_n = selected_tile_n.tile_n;
    } else {
      chosen_n = selected_tile_n;
    }
    if (*chosen_n != Config::kTileN) return;
    if constexpr (Config::kTileN == 128) cudaTriggerProgrammaticLaunchCompletion();
  }
  using namespace cute;  // NOLINT
  using Tin = typename Config::Tin;
  using Tout = typename Config::Tout;
  using SmemA = typename Config::SmemLayoutA;
  using SmemC = typename Config::SmemLayoutCT;
  constexpr int kM = Config::kTileM;
  constexpr int kN = Config::kTileN;
  constexpr int kK = Config::kTileK;
  constexpr int kStages = Config::kStage;
  constexpr bool kPrefetchWeight = !kGather && kM == 8 && !kW2K32;
  constexpr bool kPrefetchNextK32 =
      kW2K32 && kEncodedBounds && kM == 8 && kN == 128 && kStages == 3;
  constexpr bool kPairedGateUp = kGather && kN >= 256;
  static_assert(!kPairedGateUp || ((kN == 256 || kN == 512) && Config::kThreads == 256));
  constexpr int n = kGather ? 1024 : 2048;
  constexpr int k = kGather ? 2048 : 512;
  constexpr bool kTmaInput = !std::is_same_v<TmaA, decltype(nullptr)>;
  static_assert(kStages >= 2);
  static_assert(!kFineTail || kM == 40);
  constexpr bool kSmallEncodedTma = kW2K32 && kEncodedBounds && kM == 8 && kN == 128;
  static_assert(!kTmaInput || (!kGather && (kM >= 16 || kSmallEncodedTma) && kStages == k / kK));
  static_assert(!kTmaInput || Config::shm_y <= 2 * Config::kPackedStageBytes);
  static_assert(!kW2K32 || !kGather);

  extern __shared__ __align__(128) uint8_t memory[];
  auto *shared_a = reinterpret_cast<Tin *>(memory);
  auto *shared_w = memory + cosize(SmemA{});
  auto *shared_relative = shared_w + kStages * Config::kPackedStageBytes;
  auto *shared_scales =
      reinterpret_cast<float *>(shared_relative + kStages * Config::kRelativeStageBytes);
  auto *shared_sources = reinterpret_cast<int *>(memory + Config::kShmSize);
  auto a = make_tensor(make_smem_ptr(shared_a), SmemA{});
  // Keep the first two stages free to receive the next task while C is written.
  constexpr bool kSeparateC = kEncodedBounds && !kTmaInput && !kGather && kM == 8 && kN == 128;
  auto *c_storage = kTmaInput ? shared_w + 2 * Config::kPackedStageBytes : memory;
  if constexpr (kSeparateC) c_storage = memory + w4a8_epilogue_offset<Config>();
  auto c = make_tensor(make_smem_ptr(reinterpret_cast<Tout *>(c_storage)), SmemC{});
  typename Config::G2SCopyA copy_a;
  auto a_destination = copy_a.get_slice(threadIdx.x % 128).partition_D(a);

  int block = blockIdx.x;
  constexpr int num_k = k / kK;
  constexpr bool kDrainRealCopies = kW2K32 && !kTmaInput && kM == 8 && kN == 128 && kStages == 3;
  static_assert(!kDrainRealCopies || num_k == 4);
  [[maybe_unused]] int phase = 0;
  auto *ready = reinterpret_cast<uint64_t *>(shared_sources);
  using Barrier = cutlass::arch::ClusterTransactionBarrier;
  constexpr auto cache_hint = static_cast<uint64_t>(TMA::CacheHintSm90::EVICT_NORMAL);
  [[maybe_unused]] auto load_tma_stages = [&](int task_id, int begin, int end) {
    if constexpr (kTmaInput) {
      if (threadIdx.x != 0 || task_id >= task_map_len) return;
      const int4 task = task_map[task_id];
      if (task.x < 0) return;
      const int first = kEncodedBounds ? task.w & 0xffff : cu_seqlens[task.x];
      const int row = first + task.y * kM;
      const int col = task.z * kN;
      constexpr int kABytes = kM * kK * sizeof(Tin);
      constexpr int kASBytes = kM * num_k * sizeof(float);
      static_assert(cosize(SmemA{}) == kABytes * kStages);
      static_assert(kStages * sizeof(uint64_t) <= kM * sizeof(int));
      for (int stage = begin; stage < end; ++stage) {
        auto *barrier = ready + stage;
        Barrier::arrive_and_expect_tx(barrier, kABytes + Config::kPackedStageBytes +
                                                   Config::kRelativeStageBytes +
                                                   (stage == 0 ? kASBytes : 0));
        // TMA zero-fills past the physical tensor bounds. The epilogue drops
        // expert padding, including in-bounds rows copied from the next expert.
        auto a_coords = tma_a.get_tma_tensor(make_shape(source_rows, Int<k>{}));
        cute::apply(a_coords(row, stage * kK), [&](auto... coords) {
          SM90_TMA_LOAD::copy(tma_a.get_tma_descriptor(), barrier, cache_hint,
                              shared_a + stage * kABytes / sizeof(Tin), coords...);
        });
        if (stage == 0)
          SM90_TMA_LOAD_1D::copy(tma_as.get_tma_descriptor(), barrier, cache_hint, shared_scales,
                                 row * num_k);
        auto *packed = shared_w + stage * Config::kPackedStageBytes;
        if constexpr (kN128Weights) {
          constexpr int panel_bytes = 128 * kK / 2;
#pragma unroll
          for (int panel = 0; panel < kN / 128; ++panel) {
            const auto *source = w4a8_detail::n128_weight_slab(weight, task.x, col + panel * 128,
                                                               stage * (kK / 32), n, k);
            cp_async_g2s(packed + panel * panel_bytes, source, panel_bytes, barrier);
          }
        } else if constexpr (kW2K32) {
          SM90_TMA_LOAD_3D::copy(&tma_w, barrier, cache_hint, packed, 0, col / 64,
                                 task.x * (k / 32) + stage * 4);
        } else {
          constexpr int kPlaneBytes = Config::kPackedStageBytes / 2;
          const auto *weight_plane =
              weight + (static_cast<int64_t>(task.x) * (k / 64) + stage * 2) * n * 8 + col * 8;
          cp_async_g2s(packed, weight_plane, kPlaneBytes, barrier);
          cp_async_g2s(packed + kPlaneBytes, weight_plane + n * 8, kPlaneBytes, barrier);
        }
        const auto *weight_scale =
            relative + ((static_cast<int64_t>(task.x) * num_k + stage) * n + col) * 4;
        cp_async_g2s(shared_relative + stage * Config::kRelativeStageBytes, weight_scale,
                     Config::kRelativeStageBytes, barrier);
      }
    }
  };
  if constexpr (kTmaInput) {
    if (threadIdx.x < kStages) {
      Barrier::init(ready + threadIdx.x, 1);
      cutlass::arch::fence_view_async_shared();
    }
    __syncthreads();
    load_tma_stages(block, 0, kStages);
  }
  while (true) {
    if (block >= task_map_len) break;
    const int4 task = task_map[block];
    const int expert = task.x;
    if (expert < 0) break;
    if constexpr (kSeparateC) {
      // The previous task can still be reading stage-zero activation scales.
      // All four warps must retire those reads before the next task refills it.
      if (block != static_cast<int>(blockIdx.x)) __syncthreads();
    }
    const int tile_m = task.y;
    const int tile_n = task.z;
    block += gridDim.x;
    const int first = kEncodedBounds ? task.w & 0xffff : cu_seqlens[expert];
    const int valid_rows = kEncodedBounds ? unsigned(task.w) >> 16 : seqlens[expert];
    const int row_base = first + tile_m * kM;
    const int n_base = tile_n * (kPairedGateUp ? kN / 2 : kN);
    constexpr int kRowsPerCopy = 128 / (kK / 16);
    constexpr int kSourceIterations = (kM + kRowsPerCopy - 1) / kRowsPerCopy;
    auto activation_sources = make_tensor<int>(Int<kSourceIterations>{});
    int scale_source = -1;
    if constexpr (!kTmaInput && !kGather && kM == 8 &&
                  (kN == 128 || (kEncodedBounds && kN == 64))) {
      auto source_row = [&](int row) {
        const int source = row_base + row;
        return row < kM && tile_m * kM + row < valid_rows && source < source_rows ? source : -1;
      };
      activation_sources(0) = source_row(threadIdx.x / (kK / 16));
      scale_source = source_row(threadIdx.x);
    } else if constexpr (!kTmaInput) {
      for (int row = threadIdx.x; row < kM; row += Config::kThreads) {
        const bool valid = tile_m * kM + row < valid_rows;
        int source = valid ? row_base + row : -1;
        if constexpr (kGather) source = valid ? row_indices[source] : -1;
        shared_sources[row] = source >= 0 && source < source_rows ? source : -1;
      }
      __syncthreads();
      if (threadIdx.x < 128) {
#pragma unroll
        for (int iteration = 0; iteration < kSourceIterations; ++iteration) {
          const int row = iteration * kRowsPerCopy + threadIdx.x / (kK / 16);
          activation_sources(iteration) = row < kM ? shared_sources[row] : -1;
        }
      }
      scale_source = threadIdx.x < kM ? shared_sources[threadIdx.x] : -1;
    }

    auto run_math = [&](auto math_tag) {
      constexpr int kMathM = decltype(math_tag)::value;
      using Mma = decltype(make_tiled_mma(w4a8_detail::select_rs_mma<kMathM>(),
                                          typename Config::WarpGroupLayout{}));
      auto math_c =
          local_tile(c, make_tile(Int<kN>{}, Int<kMathM>{}), make_coord(Int<0>{}, Int<0>{}));
      Mma mma;
      auto thread_mma = mma.get_slice(threadIdx.x);
      auto coordinates =
          thread_mma.partition_C(make_identity_tensor(make_shape(Int<kN>{}, Int<kMathM>{})));
      // CUTE's partition_fragment_C allocates this same compact shape; no global
      // BF16 view is formed for the paired path's FP8 output buffer.
      auto total = make_tensor<float>(shape(coordinates));
      auto partial = make_tensor<float>(make_shape(shape<0>(total), Int<1>{}, Int<1>{}));
      auto decoded_weight = make_tensor<Tin>(make_shape(Int<16>{}, Int<1>{}, Int<4>{}));
      auto raw_weight = make_tensor<uint32_t>(Int<8>{});
      [[maybe_unused]] auto load_raw = [&](const uint8_t *packed, auto panel) {
        if constexpr (kPrefetchNextK32) {
          static_assert(Config::kThreads == 128 && Config::kPanelsPerWarpGroup == 2);
#pragma unroll
          for (int slice = 0; slice < 4; ++slice) {
            const uint2 pair = reinterpret_cast<const uint2 *>(
                packed)[(slice * 2 + decltype(panel)::value) * 128 + threadIdx.x];
            raw_weight(2 * slice) = pair.x;
            raw_weight(2 * slice + 1) = pair.y;
          }
        } else {
#pragma unroll
          for (int plane = 0; plane < 2; ++plane) {
            const int tile = threadIdx.x / 128 + decltype(panel)::value * Config::kWarpGroups;
            const auto quad = reinterpret_cast<const uint4 *>(
                packed)[(plane * (kN / 64) + tile) * 128 + threadIdx.x % 128];
            const uint32_t words[4] = {quad.x, quad.y, quad.z, quad.w};
#pragma unroll
            for (int word = 0; word < 4; ++word) raw_weight(plane * 4 + word) = words[word];
          }
        }
      };
      clear(total);

      [[maybe_unused]] auto prefetch = [&](int tile, int stage) {
        if (tile < num_k) {
          // The activation copy layout is the original 128-thread hpc layout.
          if (threadIdx.x < 128) {
            issue_w4a8_activation<Config, kFineTail ? kMathM : kM>(
                a_destination, shared_scales + stage * kM, static_cast<const uint8_t *>(input),
                input_scale, activation_sources, scale_source, tile * kK, k, stage);
          }
          if constexpr (kN128Weights && kEncodedBounds && !kTmaInput && kM == 8 && kN == 128 &&
                        kStages == 3) {
            // A complete K128 weight tile is one contiguous 8 KiB range.
            constexpr int panels = n / kN;
            constexpr int stages = k / kK;
            const int panel = n_base / kN;
            const int slab = (expert * panels + panel) * stages + tile;
            const auto *src_w =
                reinterpret_cast<const uint8_t *>(weight) + slab * Config::kPackedStageBytes;
            auto *dst_w = shared_w + stage * Config::kPackedStageBytes;
#pragma unroll
            for (int copy = 0; copy < Config::kPackedStageBytes / (Config::kThreads * 16); ++copy) {
              const int offset = (copy * Config::kThreads + threadIdx.x) * 16;
              w4a8_detail::copy_weight_16(dst_w + offset, src_w + offset);
            }
            if (threadIdx.x < Config::kRelativeStageBytes / 16) {
              const int offset = threadIdx.x * 16;
              const int scale_start = (expert * stages + tile) * (n * 4) + n_base * 4;
              w4a8_detail::copy_weight_16(
                  shared_relative + stage * Config::kRelativeStageBytes + offset,
                  relative + scale_start + offset);
            }
          } else {
            w4a8_detail::issue_weight_stage<Config, kPairedGateUp, kW2K32, kN128Weights>(
                shared_w + stage * Config::kPackedStageBytes,
                shared_relative + stage * Config::kRelativeStageBytes, weight, relative, expert,
                n_base, tile * kK, n, k, threadIdx.x);
          }
        }
        // Empty commits keep the same group count in the final pipeline drain.
        cp_async_fence();
      };
      if constexpr (!kTmaInput) {
        constexpr int kPrefillStages = kStages - (kM == 40 ? 1 : 0);
#pragma unroll
        for (int stage = 0; stage < kPrefillStages; ++stage) prefetch(stage, stage);
      }

      auto promote = [&](auto panel, int stage) {
        const float *scale = shared_scales + (kTmaInput ? stage : stage * kM);
#pragma unroll
        for (int value = 0; value < size<0>(total); ++value) {
          const int row = get<1>(coordinates(value, panel, Int<0>{}));
          total(value, panel, Int<0>{}) +=
              partial(value, Int<0>{}, Int<0>{}) * scale[row * (kTmaInput ? num_k : 1)];
        }
      };

      if constexpr (!kTmaInput && kM != 40) {
        cp_async_wait<kStages - 1>();
        __syncthreads();
      }

      int stage = 0;
      constexpr int kUnroll = (!kGather && kM == 8) ? 4 : 1;
#pragma unroll kUnroll
      for (int tile = 0; tile < num_k; ++tile) {
        if constexpr (kTmaInput) {
          Barrier::wait(ready + stage, phase);
        } else if constexpr (kM == 40) {
          cp_async_wait<kStages - 2>();
          __syncthreads();
        }
        const uint8_t *packed = shared_w + stage * Config::kPackedStageBytes;
        const uint8_t *scales = shared_relative + stage * Config::kRelativeStageBytes;
        auto a_stage = local_tile(a(_, _, stage), make_tile(Int<kMathM>{}, Int<kK>{}),
                                  make_coord(Int<0>{}, Int<0>{}));
        auto a_fragment = thread_mma.make_fragment_B(thread_mma.partition_B(a_stage));
        if constexpr (kPrefetchWeight) load_raw(packed, Int<0>{});
        cute::for_each(make_seq<Config::kPanelsPerWarpGroup>{}, [&](auto panel) {
          // Issue each K32 slice as soon as its weights are decoded. Keep
          // the weight registers live until the warpgroup wait below.
          if constexpr (kM == 40 && (kGather || (kW2K32 && kTmaInput && !kFineTail))) {
            auto issue_slice = [&](auto slice) {
              auto weights = decoded_weight(_, _, slice);
              warpgroup_fence_operand(weights);
              warpgroup_fence_operand(partial);
              warpgroup_arrive();
              mma.accumulate_ =
                  decltype(slice)::value == 0 ? GMMA::ScaleOut::Zero : GMMA::ScaleOut::One;
              gemm(mma, weights, a_fragment(_, _, slice), partial);
            };
            w4a8_detail::decode_weight_panel<Config, decltype(panel)::value, false, kW2K32,
                                             kN128Weights>(packed, scales, decoded_weight,
                                                           threadIdx.x, nullptr, issue_slice);
          } else {
            constexpr bool kUseRaw =
                kPrefetchWeight || (kPrefetchNextK32 && decltype(panel)::value == 1);
            w4a8_detail::decode_weight_panel<Config, decltype(panel)::value, kUseRaw, kW2K32,
                                             kN128Weights>(packed, scales, decoded_weight,
                                                           threadIdx.x, raw_weight.data());
            if constexpr ((kPrefetchWeight || kPrefetchNextK32) &&
                          decltype(panel)::value + 1 < Config::kPanelsPerWarpGroup) {
              load_raw(packed, Int<decltype(panel)::value + 1>{});
              warpgroup_fence_operand(raw_weight);
            }
            warpgroup_fence_operand(decoded_weight);
            warpgroup_fence_operand(partial);
            mma.accumulate_ = GMMA::ScaleOut::Zero;
            warpgroup_arrive();
            gemm(mma, decoded_weight(_, _, Int<0>{}), a_fragment(_, _, Int<0>{}), partial);
            mma.accumulate_ = GMMA::ScaleOut::One;
            gemm(mma, decoded_weight(_, _, Int<1>{}), a_fragment(_, _, Int<1>{}), partial);
            gemm(mma, decoded_weight(_, _, Int<2>{}), a_fragment(_, _, Int<2>{}), partial);
            gemm(mma, decoded_weight(_, _, Int<3>{}), a_fragment(_, _, Int<3>{}), partial);
          }
          warpgroup_commit_batch();
          constexpr bool kEarlyRefill = kGather && kM == 40;
          constexpr int kRefillPanel = kEarlyRefill ? 0 : Config::kPanelsPerWarpGroup - 1;
          if constexpr (!kTmaInput && decltype(panel)::value == kRefillPanel) {
            if constexpr (kM == 40) {
              prefetch(tile + kStages - 1, stage == 0 ? kStages - 1 : stage - 1);
            } else if (tile + 1 < num_k) {
              if constexpr (kDrainRealCopies) {
                // Tile three is the sole refill. Drain its group before reading that tile.
                if (tile == num_k - 2)
                  cp_async_wait<0>();
                else
                  cp_async_wait<kStages - 2>();
              } else {
                cp_async_wait<kStages - 2>();
              }
              __syncthreads();
            }
          }
          warpgroup_wait<0>();
          warpgroup_fence_operand(decoded_weight);
          warpgroup_fence_operand(partial);
          promote(panel, stage);
        });
        if constexpr (!kTmaInput && kM != 40) {
          if (tile + 1 < num_k) {
            __syncthreads();
            if (!kDrainRealCopies || tile + kStages < num_k) prefetch(tile + kStages, stage);
          }
        }
        stage = stage + 1 == kStages ? 0 : stage + 1;
      }
      if constexpr (kTmaInput)
        cutlass::arch::fence_view_async_shared();
      else if constexpr (!kDrainRealCopies)
        cp_async_wait<0>();
      if constexpr (!kSeparateC) __syncthreads();

      // Preserve the BF16 gate/up boundary in the existing shared epilogue layout.
      auto narrowed = make_tensor_like<Tout>(total);
      const float common = common_scale[expert];
#pragma unroll
      for (int value = 0; value < size(total); ++value)
        narrowed(value) = Tout(total(value) * common);
      using MathR2SCopyAtomC = std::conditional_t<kMathM == 8, Copy_Atom<SM90_U16x4_STSM_T, Tout>,
                                                  typename Config::R2SCopyAtomC>;
      auto copy_c = make_tiled_copy_C(MathR2SCopyAtomC{}, mma);
      auto thread_copy_c = copy_c.get_slice(threadIdx.x);
      auto register_c = thread_copy_c.retile_S(narrowed);
      auto shared_c = thread_copy_c.partition_D(math_c);
      cute::copy(copy_c, register_c, shared_c);
      if constexpr (kSeparateC)
        __syncwarp();
      else
        __syncthreads();
      if constexpr (kTmaInput) load_tma_stages(block, 0, 2);
      if constexpr (kPairedGateUp) {
        fuse_moe::w4a8_kernels::quantize_paired_gateup<kM, kN>(
            math_c, static_cast<__nv_fp8_e4m3 *>(output), output_scale, row_base,
            valid_rows - tile_m * kM, tile_n);
      } else if constexpr (kSeparateC) {
        static_assert(kMathM == 8 && Config::kThreads == 128 && kN == 128);
        const unsigned lane = threadIdx.x & 31;
        const int row = (lane & 15) / 2;
        const int row_in_expert = tile_m * kM + row;
        if (row_in_expert < valid_rows) {
          // GMMA's CLayout_64x8 and its transposed STSM copy give each warp
          // 16 adjacent columns per N64 panel for all eight logical rows.
          const int col = (threadIdx.x / 32) * 16 + (lane & 1) * 8 + (lane / 16) * 64;
          const auto *source = reinterpret_cast<const uint128_t *>(&math_c(col, row));
          auto *destination = reinterpret_cast<uint128_t *>(
              static_cast<Tout *>(output) + static_cast<int64_t>(row_base + row) * n + n_base +
              col);
          UniversalCopy<uint128_t>::copy(*source, *destination);
        }
      } else if (threadIdx.x < 128) {
        auto global_c = make_tensor(
            make_gmem_ptr(static_cast<Tout *>(output) + static_cast<int64_t>(first) * n),
            make_shape(n, valid_rows), make_stride(Int<1>{}, n));
        auto tile_c =
            local_tile(global_c, make_tile(Int<kN>{}, Int<kM>{}), make_coord(tile_n, tile_m));
        auto math_tile_c =
            local_tile(tile_c, make_tile(Int<kN>{}, Int<kMathM>{}), make_coord(Int<0>{}, Int<0>{}));
        typename Config::S2GCopyC store_c;
        auto thread_store_c = store_c.get_slice(threadIdx.x);
        auto source_c = thread_store_c.partition_S(math_c);
        auto destination_c = thread_store_c.partition_D(math_tile_c);
        auto identity_c =
            thread_store_c.partition_S(make_identity_tensor(make_shape(Int<kN>{}, Int<kMathM>{})));
        auto predicate_c = make_tensor<bool>(shape(identity_c));
#pragma unroll
        for (int value = 0; value < size(identity_c); ++value)
          predicate_c(value) = get<1>(identity_c(value)) < kMathM &&
                               tile_m * kM + get<1>(identity_c(value)) < valid_rows;
        cute::copy_if(store_c, predicate_c, source_c, destination_c);
      }
      if constexpr (!kSeparateC) {
        // Publish all C reads before the async proxy reuses the aliased stages.
        if constexpr (kTmaInput) cutlass::arch::fence_view_async_shared();
        __syncthreads();
        if constexpr (kTmaInput) load_tma_stages(block, 2, kStages);
      }
    };
    if constexpr (kFineTail) {
      // Narrow the WGMMA fragment while retaining the M40 TMA and output strides.
      const int remaining_rows = valid_rows - tile_m * kM;
      if (remaining_rows <= 8)
        run_math(Int<8>{});
      else if (remaining_rows <= 16)
        run_math(Int<16>{});
      else if (remaining_rows <= 24)
        run_math(Int<24>{});
      else if (remaining_rows <= 32)
        run_math(Int<32>{});
      else
        run_math(Int<40>{});
    } else if constexpr (kGather && kM == 40) {
      const int remaining_rows = valid_rows - tile_m * kM;
      const int tile_rows = remaining_rows < kM ? remaining_rows : kM;
      if (tile_rows <= 32)
        run_math(Int<32>{});
      else
        run_math(Int<40>{});
    } else if constexpr (kM == 16) {
      const int remaining_rows = valid_rows - tile_m * kM;
      const int tile_rows = remaining_rows < kM ? remaining_rows : kM;
      if (tile_rows <= 8)
        run_math(Int<8>{});
      else
        run_math(Int<16>{});
    } else {
      run_math(Int<kM>{});
    }
    if constexpr (std::is_base_of_v<DownPrefetch, RouteTile>) {
      static_assert(kGather && kM == 8 && (kN == 128 || kN == 256) && Config::kThreads == kN);
      // Each 64-thread group prefetches the first 8 KiB of one N128 down panel.
      constexpr unsigned kDownPanelBytes = 128 * 512 / 2;
      const unsigned panel = (kN / 64) * tile_n + threadIdx.x / 64;
      const unsigned line = (threadIdx.x % 64) * 128;
      const auto *weights = selected_tile_n.weights + (expert * 16 + panel) * kDownPanelBytes;
      asm volatile("prefetch.global.L2 [%0];" : : "l"(weights + line));
    }
    if constexpr (kTmaInput) phase ^= 1;
  }
}

}  // namespace kernels

W4A8GemmPlan group_gemm_w4a8_plan(int expanded_rows, int n, int k, bool force_m40) {
  if (expanded_rows < 0 || !((n == 1024 && k == 2048) || (n == 2048 && k == 512))) return {0, 0, 0};
  // Share one M-tile prefix while specializing N/stages to each projection.
  const int tile_m = force_m40 ? 40 : expanded_rows <= 512 ? 8 : expanded_rows <= 3392 ? 16 : 40;
  if (n == 1024) {
    if (tile_m == 40) return {40, 256, 5};
    if (tile_m == 16) return {16, 512, 3};
    if (expanded_rows <= 8) return {8, 64, 4};
    if (expanded_rows <= 88) return {8, 128, 4};
    return {8, 256, 4};
  }
  if (expanded_rows > 16 && expanded_rows <= 40) return {8, 64, 4};
  return {tile_m, tile_m == 40 ? 256 : 128, tile_m == 8 ? 3 : 4};
}

bool group_gemm_w4a8_async(void *output, const void *x, const float *x_scale, const void *w4,
                           const uint8_t *relative, const float *common_scale,
                           const int *row_indices, const int *seqlens, const int *cu_seqlens,
                           const void *task_map, int task_map_len, int source_rows, int output_rows,
                           int n, int k, cudaStream_t stream, float *output_scale,
                           W4A8W13Dispatch dispatch, bool w2_k32, bool w2_n128, bool force_m40,
                           const int *selected_m) {
  using namespace cute;  // NOLINT
  if (output_rows == 0) return true;
  W4A8GemmPlan plan = group_gemm_w4a8_plan(output_rows, n, k, force_m40);
  if (dispatch.selected_tile_n != nullptr) {
    if (n != 1024 || plan.tile_m != 8 || (dispatch.tile_n != 128 && dispatch.tile_n != 256))
      return false;
    plan.tile_n = dispatch.tile_n;
  }
  if (plan.tile_m == 0 || source_rows <= 0 || output_rows < 0 || task_map == nullptr ||
      task_map_len <= 0 || ((row_indices != nullptr) != (n == 1024)) ||
      (w2_k32 && row_indices != nullptr) || (w2_n128 && !w2_k32) ||
      ((output_scale != nullptr) != (n == 1024 && plan.tile_n >= 256)))
    return false;
  bool launched = false;
  auto launch = [&]<bool kW2K32 = false, bool kN128Weights = false>(
                    auto m_tag, auto n_tag, auto stages_tag, auto gather_tag) {
    constexpr int kM = decltype(m_tag)::value;
    constexpr int kN = decltype(n_tag)::value;
    constexpr int kStages = decltype(stages_tag)::value;
    constexpr bool kGather = decltype(gather_tag)::value;
    constexpr bool kSmallEncodedTma = kW2K32 && !kGather && kM == 8 && kN == 128 && kStages == 4;
    using Config = w4a8_detail::W4A8GemmConfig<bfloat16_t, kM, kN, 128, kStages>;
    auto enqueue = [&]<bool kFineTail = false, class RouteTile = decltype(nullptr),
                       bool kEncodedBounds = false, class TmaW = decltype(nullptr)>(
                       auto tma_a, auto tma_as, RouteTile selected_tile_n = nullptr,
                       TmaW tma_w = nullptr) {
      constexpr bool kTmaInput = !std::is_same_v<decltype(tma_a), decltype(nullptr)>;
      constexpr bool kSeparateC = kEncodedBounds && !kTmaInput && !kGather && kM == 8 && kN == 128;
      constexpr int shared = kSeparateC ? kernels::w4a8_epilogue_offset<Config>() + Config::shm_y
                                        : Config::kShmSize + kM * sizeof(int);
      auto kernel = kernels::group_gemm_w4a8_kernel<Config, kGather, decltype(tma_a),
                                                    decltype(tma_as), kFineTail, RouteTile,
                                                    kEncodedBounds, kW2K32, TmaW, kN128Weights>;
      if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared) !=
          cudaSuccess)
        return;
      // Match resident-CTA waves for the two larger native configurations.
      const int multiplier = kM == 40 ? (kGather && kFineTail ? 8 : 6)
                                      : (kGather && kM == 16 ? 4 : grid_multiplier(kM));
      int grid_multiplier_for_tile = multiplier;
      if constexpr (!kGather && kM == 8) {
        if constexpr (kN == 64) {
          grid_multiplier_for_tile = 12;
        } else {
          grid_multiplier_for_tile = output_rows <= 88 ? 5 : 10;
        }
      }
      if constexpr (kEncodedBounds && kN == 64) {
        if (output_rows == 32) grid_multiplier_for_tile = 10;
      }
      if constexpr (kEncodedBounds && kN == 128) {
        if (output_rows == 48) grid_multiplier_for_tile = 7;
      }
      if constexpr (kW2K32 && kEncodedBounds && !kGather && kM == 8 && kN == 128 &&
                    (kStages == 3 || kSmallEncodedTma)) {
        if (output_rows == 512) grid_multiplier_for_tile = 12;
      }
      // Two five-CTA waves per H20 SM for the M256 rank-four M16 down entry.
      if constexpr (!kGather && kM == 16 && kN == 128 && kW2K32 && kN128Weights &&
                    std::is_same_v<RouteTile, kernels::SelectedM>) {
        grid_multiplier_for_tile = 10;
      }
      const int full_grid = get_sm_count() * grid_multiplier_for_tile;
      dim3 grid(task_map_len < full_grid ? task_map_len : full_grid);
      if constexpr (!std::is_same_v<RouteTile, decltype(nullptr)> &&
                    !std::is_same_v<RouteTile, kernels::SelectedM> && kN == 256) {
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attribute.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t config{};
        config.gridDim = grid;
        config.blockDim = dim3(Config::kThreads);
        config.dynamicSmemBytes = shared;
        config.stream = stream;
        config.attrs = &attribute;
        config.numAttrs = 1;
        launched = cudaLaunchKernelEx(
                       &config, kernel, output, x, x_scale, static_cast<const int32_t *>(w4),
                       relative, common_scale, row_indices, seqlens, cu_seqlens,
                       static_cast<const int4 *>(task_map), task_map_len, source_rows, output_scale,
                       tma_a, tma_as, selected_tile_n, tma_w) == cudaSuccess;
      } else {
        kernel<<<grid, Config::kThreads, shared, stream>>>(
            output, x, x_scale, static_cast<const int32_t *>(w4), relative, common_scale,
            row_indices, seqlens, cu_seqlens, static_cast<const int4 *>(task_map), task_map_len,
            source_rows, output_scale, tma_a, tma_as, selected_tile_n, tma_w);
        launched = cudaGetLastError() == cudaSuccess;
      }
    };  // NOLINT(readability/braces): templated lambda.
    if constexpr (!kGather && kM == 8 && !kSmallEncodedTma) {
      if (cu_seqlens == nullptr) {
        enqueue.template operator()<false, decltype(nullptr), true>(nullptr, nullptr);
        return;
      }
    }
    if constexpr (kGather && kM == 8 && (kN == 128 || kN == 256)) {
      if (dispatch.down_prefetch_weights != nullptr && n == 1024 && k == 2048 &&
          get_sm_count() == 78) {
        kernels::DownPrefetch hint{dispatch.down_prefetch_weights};
        if (dispatch.selected_tile_n != nullptr) {
          enqueue(nullptr, nullptr, kernels::RoutedDownPrefetch{hint, dispatch.selected_tile_n});
          return;
        }
        if constexpr (kN == 128) {
          enqueue(nullptr, nullptr, hint);
          return;
        }
      }
    }
    if constexpr (kGather && kM == 8 && (kN == 128 || kN == 256)) {
      if (dispatch.selected_tile_n != nullptr) {
        enqueue(nullptr, nullptr, dispatch.selected_tile_n);
        return;
      }
    }
    if constexpr (kGather && (kM == 16 || kM == 40)) {
      if (selected_m != nullptr) {
        if constexpr (kM == 40)
          enqueue.template operator()<true>(nullptr, nullptr, kernels::SelectedM{selected_m});
        else
          enqueue(nullptr, nullptr, kernels::SelectedM{selected_m});
        return;
      }
    }
    if constexpr (!kGather && (kM >= 16 || kSmallEncodedTma) && kStages == 4) {
      auto a = make_tensor(make_gmem_ptr(static_cast<const typename Config::Tin *>(x)),
                           make_shape(source_rows, Int<512>{}), make_stride(Int<512>{}, Int<1>{}));
      auto scales = make_tensor(make_gmem_ptr(x_scale), make_shape(source_rows * 4));
      auto tma_a = make_tma_copy(SM90_TMA_LOAD{}, a, take<0, 2>(typename Config::SmemLayoutA{}));
      auto tma_as = make_tma_copy(SM90_TMA_LOAD{}, scales, make_layout(make_shape(Int<4 * kM>{})));
      static_assert(decltype(tma_a)::NumValSrc == kM * 128);
      static_assert(decltype(tma_as)::NumValSrc == kM * 4);
      auto tma_w = [] {
        if constexpr (kW2K32 && !kN128Weights)
          return TmaDescriptor{};
        else
          return nullptr;
      }();
      if constexpr (kW2K32 && !kN128Weights) {
        // Each K32 row is [N64 panel, 128 lanes, two int32 words].
        // Load four K32 slabs into the same K128 shared tile as the bulk path.
        constexpr uint32_t kWordsPerPanel = 128 * 2;
        constexpr uint64_t kDimensions[] = {kWordsPerPanel, 2048 / 64, 256 * (512 / 32)};
        constexpr uint64_t kStrides[] = {kWordsPerPanel * sizeof(int32_t),
                                         2048 * 4 * sizeof(int32_t)};
        constexpr uint32_t kBox[] = {kWordsPerPanel, kN / 64, 4};
        constexpr uint32_t kElementStrides[] = {1, 1, 1};
        if (CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
                &tma_w, CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, const_cast<void *>(w4), kDimensions,
                kStrides, kBox, kElementStrides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
          return;
      }
      if constexpr (kM >= 16) {
        if (selected_m != nullptr) {
          if constexpr (kM == 40)
            enqueue.template operator()<true>(tma_a, tma_as, kernels::SelectedM{selected_m}, tma_w);
          else
            enqueue(tma_a, tma_as, kernels::SelectedM{selected_m}, tma_w);
          return;
        }
      }
      if constexpr (kM == 40) {
        if (output_rows <= 40960) {
          enqueue.template operator()<true>(tma_a, tma_as, nullptr, tma_w);
          return;
        }
      }
      if constexpr (kSmallEncodedTma)
        enqueue.template operator()<false, decltype(nullptr), true>(tma_a, tma_as, nullptr, tma_w);
      else
        enqueue(tma_a, tma_as, nullptr, tma_w);
    } else if constexpr (kGather && kM == 40) {
      if (output_rows <= 6144)
        enqueue.template operator()<true>(nullptr, nullptr);
      else
        enqueue(nullptr, nullptr);
    } else {
      enqueue(nullptr, nullptr);
    }
  };  // NOLINT(readability/braces): templated lambda.
  if (row_indices) {
    if (plan.tile_m == 40)
      launch(Int<40>{}, Int<256>{}, Int<5>{}, std::true_type{});
    else if (plan.tile_m == 16)
      launch(Int<16>{}, Int<512>{}, Int<3>{}, std::true_type{});
    else if (plan.tile_n == 64)
      launch(Int<8>{}, Int<64>{}, Int<4>{}, std::true_type{});
    else if (plan.tile_n == 128)
      launch(Int<8>{}, Int<128>{}, Int<4>{}, std::true_type{});
    else
      launch(Int<8>{}, Int<256>{}, Int<4>{}, std::true_type{});
  } else {
    auto launch_down = [&](auto m_tag, auto n_tag, auto stages_tag) {
      if (w2_n128) {
        launch.template operator()<true, true>(m_tag, n_tag, stages_tag, std::false_type{});
      } else if (w2_k32) {
        launch.template operator()<true>(m_tag, n_tag, stages_tag, std::false_type{});
      } else {
        launch(m_tag, n_tag, stages_tag, std::false_type{});
      }
    };
    if (w2_k32 && cu_seqlens == nullptr && plan.tile_m == 8 && plan.tile_n == 128 &&
        output_rows == 512) {
      if (w2_n128)
        launch.template operator()<true, true>(Int<8>{}, Int<128>{}, Int<4>{}, std::false_type{});
      else
        launch.template operator()<true>(Int<8>{}, Int<128>{}, Int<4>{}, std::false_type{});
      return launched;
    }
    if (plan.tile_m == 40)
      launch_down(Int<40>{}, Int<256>{}, Int<4>{});
    else if (plan.tile_m == 16)
      launch_down(Int<16>{}, Int<128>{}, Int<4>{});
    else if (plan.tile_n == 64)
      launch_down(Int<8>{}, Int<64>{}, Int<4>{});
    else
      launch_down(Int<8>{}, Int<128>{}, Int<3>{});
  }
  return launched;
}

}  // namespace group_gemm_cp_async
}  // namespace hpc
