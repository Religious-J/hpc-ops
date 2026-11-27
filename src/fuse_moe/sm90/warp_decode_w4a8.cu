// Copyright (C) 2026 Tencent.
// The FP16-output MXFP4 lookup is adapted and modified from Humming's
// dequant_fused.cuh (Apache-2.0). See LICENSE.txt.

#include <cute/arch/mma_sm80.hpp>

#include "src/fuse_moe/sm90/w4a8_quant.cuh"

namespace hpc {
namespace fuse_moe {
namespace w4a8_warp_decode {
namespace {

__device__ __forceinline__ uint4 decode_half2x4(uint32_t p, uint32_t r) {
  uint32_t lo = r * 0x04040400u + 0x26242000u;
  uint32_t hi = r * 0x04040404u + 0x2e2c2a28u;
  uint32_t sel = p & 0x77777777u;
  uint32_t a = __byte_perm(lo, hi, sel) | ((p << 4) & 0x80808080u);
  uint32_t b = __byte_perm(lo, hi, sel >> 16) | (p & 0x80808080u);
  return {__byte_perm(a, 0, 0x1404), __byte_perm(a, 0, 0x3424), __byte_perm(b, 0, 0x1404),
          __byte_perm(b, 0, 0x3424)};
}

__device__ __forceinline__ void decode8(uint32_t p, uint32_t r, float (&w)[8]) {
  const uint4 half_pairs = decode_half2x4(p, r);
  const uint32_t pairs[4] = {half_pairs.x, half_pairs.y, half_pairs.z, half_pairs.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    w[j * 2] = __half2float(__ushort_as_half(uint16_t(pairs[j])));
    w[j * 2 + 1] = __half2float(__ushort_as_half(uint16_t(pairs[j] >> 16)));
  }
}

// This uses the native RS-packed weights directly. A warp computes rows n and
// n+8, and each four-lane group reads a contiguous 64-byte fragment.
__device__ __forceinline__ uint4 load_weight(const int32_t *p) {
  return *reinterpret_cast<const uint4 *>(p);
}

// K32 stores each K64 fragment's low and high halves separately. N128-major
// groups those K32 slices within a pair of N64 panels. Both K32 layouts use
// the same packed lane order and retain the K64 expert stride.
constexpr unsigned kK32PanelWords = 128u * 2u;
constexpr unsigned kN128K32SliceWords = 2u * kK32PanelWords;

template <bool W2K32, bool W2N128>
__device__ __forceinline__ unsigned down_weight_panel_offset(unsigned n64, unsigned packed_lane) {
  static_assert(!W2N128 || W2K32);
  if constexpr (W2N128)
    return (n64 >> 1) * (16u * kN128K32SliceWords) + (n64 & 1u) * kK32PanelWords +
           (packed_lane << 1);
  else if constexpr (W2K32)
    return (n64 << 8) + (packed_lane << 1);
  else
    return (n64 << 9) + (packed_lane << 2);
}

template <bool W2K32, bool W2N128>
__device__ __forceinline__ uint4 load_down_weight(const int32_t *p) {
  if constexpr (W2K32) {
    constexpr unsigned kSliceWords = W2N128 ? kN128K32SliceWords : 2048u * 4u;
    uint4 words;
    asm volatile(
        "ld.global.v2.u32 {%0, %1}, [%4];\n"
        "ld.global.v2.u32 {%2, %3}, [%5];"
        : "=r"(words.x), "=r"(words.y), "=r"(words.z), "=r"(words.w)
        : "l"(p), "l"(p + kSliceWords));
    return words;
  } else {
    return load_weight(p);
  }
}

__device__ __forceinline__ float2 unpack_pair(uint32_t packed) {
  return __half22float2(
      static_cast<__half2>(__nv_cvt_fp8x2_to_halfraw2(uint16_t(packed), __NV_E4M3)));
}

__device__ __forceinline__ void dot_rows(uint4 weight, uint32_t relative, const float *x,
                                         float (&sum)[2]) {
  const uint32_t words[4] = {weight.x, weight.y, weight.z, weight.w};
#pragma unroll
  for (int half = 0; half < 2; ++half) {
#pragma unroll
    for (int row = 0; row < 2; ++row) {
      const int i = half * 2 + row;
      float values[8];
      decode8(words[i], (relative >> (i * 8)) & 255u, values);
#pragma unroll
      for (int j = 0; j < 8; ++j) sum[row] = fmaf(x[half * 8 + j], values[j], sum[row]);
    }
  }
}

__device__ __forceinline__ void load_input(const __nv_fp8_e4m3 *x, float (&values)[16]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t packed = *reinterpret_cast<const uint32_t *>(x + i * 16);
    const float2 lo = unpack_pair(packed), hi = unpack_pair(packed >> 16);
    values[i * 4] = lo.x;
    values[i * 4 + 1] = lo.y;
    values[i * 4 + 2] = hi.x;
    values[i * 4 + 3] = hi.y;
  }
}

__device__ __forceinline__ float warp_reduce_scatter2(float lo, float hi, unsigned lane) {
  // Keep the row selected by lane bit 16 while exchanging the other row.
  const bool upper = (lane & 16u) != 0;
  const float own = upper ? hi : lo;
  const float send = upper ? lo : hi;
  float value = own + __shfl_xor_sync(0xffffffffu, send, 16);
#pragma unroll
  for (int delta = 8; delta > 0; delta /= 2) value += __shfl_xor_sync(0xffffffffu, value, delta);
  return value;
}

__global__ void gate_up_kernel(const __nv_fp8_e4m3 *x, const float *x_scale, const int32_t *w,
                               const uint8_t *s, const float *common, const int *ids,
                               __nv_bfloat16 *middle, int top_k) {
  const unsigned lane = threadIdx.x & 31u;
  const unsigned token = blockIdx.z;
  const unsigned route = token * unsigned(top_k) + blockIdx.y;
  const unsigned expert = unsigned(ids[route]);
  const unsigned pair = blockIdx.x * 4u + (threadIdx.x >> 5);
  const unsigned n = ((pair >> 3) << 4) + (pair & 7u);
  // All threads in this CTA process the same route.
  if (expert >= 256u) {
    if ((lane & 15u) == 0) {
      middle[route * 512 + n + (lane >> 4) * 8u] = __float2bfloat16_rn(0.0f);
    }
    return;
  }
  const unsigned n64 = pair >> 5;
  const unsigned local_pair = pair & 31u;
  const unsigned thread = (local_pair << 2) | (lane & 3u);
  const unsigned k64 = lane >> 2;
  // Integer addresses permit the final unused increment without forming an
  // out-of-bounds C++ pointer. Every actual load is inside the prepared tensors.
  uintptr_t weight_address =
      reinterpret_cast<uintptr_t>(w) + (expert << 20) + (k64 << 15) + (n64 << 11) + (thread << 4);
  uintptr_t relative_address = reinterpret_cast<uintptr_t>(s) + (expert << 16) +
                               ((k64 >> 1) << 12) + (n64 << 8) + (local_pair << 3) +
                               ((k64 & 1u) << 2);
  uintptr_t input_address =
      reinterpret_cast<uintptr_t>(x) + (token << 11) + (k64 << 6) + ((lane & 3u) << 2);
  uintptr_t scale_address =
      reinterpret_cast<uintptr_t>(x_scale) + (((token << 4) + (k64 >> 1)) << 2);
  float gate[2]{}, up[2]{};
#pragma unroll 1
  for (int step = 0; step < 4; ++step) {
    float values[16], local_gate[2]{}, local_up[2]{};
    load_input(reinterpret_cast<const __nv_fp8_e4m3 *>(input_address), values);
    dot_rows(load_weight(reinterpret_cast<const int32_t *>(weight_address)),
             *reinterpret_cast<const uint32_t *>(relative_address), values, local_gate);
    dot_rows(load_weight(reinterpret_cast<const int32_t *>(weight_address + 16384u)),
             *reinterpret_cast<const uint32_t *>(relative_address + 2048u), values, local_up);
    const float scale = *reinterpret_cast<const float *>(scale_address);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      gate[j] = fmaf(local_gate[j], scale, gate[j]);
      up[j] = fmaf(local_up[j], scale, up[j]);
    }
    weight_address += 262144u;
    relative_address += 16384u;
    input_address += 512u;
    scale_address += 4u * sizeof(float);
  }
  const float gate_sum = warp_reduce_scatter2(gate[0], gate[1], lane);
  const float up_sum = warp_reduce_scatter2(up[0], up[1], lane);
  if ((lane & 15u) == 0) {
    const float expert_scale = common[expert];
    const float g = __bfloat162float(__float2bfloat16_rn(gate_sum * expert_scale));
    const float u = __bfloat162float(__float2bfloat16_rn(up_sum * expert_scale));
    middle[route * 512 + n + (lane >> 4) * 8u] = __float2bfloat16_rn(silu(g) * u);
  }
}

template <bool QuantizeMiddle, unsigned WarpGroup, bool PreloadRoutes, bool W2K32, bool W2N128>
__global__ void down_kernel(const void *middle, const float *middle_scale, const int32_t *w,
                            const uint8_t *s, const float *common, const int *ids,
                            const float *weights, __nv_bfloat16 *output, int top_k) {
  const unsigned lane = threadIdx.x & 31u;
  const unsigned token = blockIdx.y;
  const unsigned warp = threadIdx.x >> 5;
  const unsigned group = warp / WarpGroup;
  const unsigned first_slot = warp % WarpGroup;
  const unsigned pair = blockIdx.x * (4u / WarpGroup) + group;
  const unsigned n = ((pair >> 3) << 4) + (pair & 7u);
  const unsigned n64 = pair >> 5;
  const unsigned local_pair = pair & 31u;
  const unsigned thread = (local_pair << 2) | (lane & 3u);
  const unsigned k64 = lane >> 2;
  const unsigned weight_offset = [&] {
    if constexpr (W2N128)
      return (k64 * 2u * kN128K32SliceWords + down_weight_panel_offset<true, true>(n64, thread))
             << 2;
    else if constexpr (W2K32)
      return (k64 << 16) + (down_weight_panel_offset<true, false>(n64, thread) << 2);
    else
      return (k64 << 16) + (n64 << 11) + (thread << 4);
  }();
  const unsigned relative_offset =
      ((k64 >> 1) << 13) + (n64 << 8) + (local_pair << 3) + ((k64 & 1u) << 2);
  static_assert(!PreloadRoutes || (!QuantizeMiddle && WarpGroup == 2));
  constexpr unsigned kFullWarp = 0xffffffffu;
  constexpr unsigned kPreloadedSlots = 8;
  const unsigned num_slots =
      QuantizeMiddle ? 1u : (PreloadRoutes ? kPreloadedSlots : unsigned(top_k));
  const unsigned first_route = token * num_slots;
  const int *route_ids = ids + first_route;
  const float *route_weights = weights + first_route;
  uintptr_t input_address, scale_address;
  float4(*input_cache)[32];
  float *scale_cache;
  unsigned first_expert;
  if constexpr (QuantizeMiddle) {
    __shared__ float4 input_storage[4][32];
    __shared__ float scale_storage[4];
    input_cache = input_storage;
    scale_cache = scale_storage;
    first_expert = unsigned(*route_ids);
    // All lanes in this CTA use the same route; each warp quantizes one g128 group.
    if (first_expert < 256u) {
      const unsigned group128 = threadIdx.x >> 5;
      const unsigned col = group128 * 128u + lane * 4u;
      const auto *source = static_cast<const __nv_bfloat16 *>(middle) + (first_route << 9) + col;
      const auto values = to<float>(load<__nv_bfloat162, 2>(source));
      __nv_fp8x4_e4m3 packed;
      w4a8_kernels::quantize_w4a8_group(values, reinterpret_cast<__nv_fp8_e4m3 *>(&packed),
                                        &scale_cache[group128]);
      const float2 lo = unpack_pair(packed.__x);
      const float2 hi = unpack_pair(packed.__x >> 16);

      // Invert the output warp's 64-column groups and four K chunks.
      const unsigned math_lane = group128 * 8u + (lane >> 4) * 4u + (lane & 3u);
      const unsigned chunk = (lane >> 2) & 3u;
      const auto address =
          static_cast<uint32_t>(__cvta_generic_to_shared(&input_cache[chunk][math_lane]));
      asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};"
                   :
                   : "r"(address), "f"(lo.x), "f"(lo.y), "f"(hi.x), "f"(hi.y)
                   : "memory");
    }
    __syncthreads();
  } else {
    const unsigned route = first_route + first_slot;
    input_address =
        reinterpret_cast<uintptr_t>(middle) + (route << 9) + (k64 << 6) + ((lane & 3u) << 2);
    scale_address = reinterpret_cast<uintptr_t>(middle_scale) + (((route << 2) + (k64 >> 1)) << 2);
  }
  float (*route_y)[2][8], *route_prob;
  if constexpr (WarpGroup == 2) {
    __shared__ __align__(16) float y_storage[2][2][8], prob_storage[8];
    route_y = y_storage;
    route_prob = prob_storage;
  }
  unsigned lane_expert = 256u, valid_slots = 0;
  if constexpr (PreloadRoutes) {
    // Each full warp reads one contiguous row of IDs before the slot loop.
    lane_expert = lane < kPreloadedSlots ? unsigned(route_ids[lane]) : 256u;
    valid_slots = __ballot_sync(kFullWarp, lane_expert < 256u);
    // The existing epilogue barrier also orders these writes.
    if (warp == 0 && lane < kPreloadedSlots)
      route_prob[lane] = lane_expert < 256u ? route_weights[lane] : 0.0f;
  }
  unsigned prefetched_expert = 256u;
  uint4 prefetched_weight{};
  uint32_t prefetched_relative = 0;
  // Reuse the next route's loaded registers on the following iteration.
  // The slot branch is warp-uniform and the shuffle keeps all lanes active.
  const auto prefetch = [&](unsigned slot) {
    prefetched_expert = __shfl_sync(kFullWarp, lane_expert, slot);
    if (prefetched_expert < 256u) {
      const auto *weight_address = reinterpret_cast<const int32_t *>(
          reinterpret_cast<uintptr_t>(w) + (prefetched_expert << 19) + weight_offset);
      const auto *relative_address = reinterpret_cast<const uint32_t *>(
          reinterpret_cast<uintptr_t>(s) + (prefetched_expert << 15) + relative_offset);
      if constexpr (W2K32) {
        prefetched_weight = load_down_weight<true, W2N128>(weight_address);
      } else {
        asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(prefetched_weight.x), "=r"(prefetched_weight.y),
                       "=r"(prefetched_weight.z), "=r"(prefetched_weight.w)
                     : "l"(weight_address));
      }
      prefetched_relative = *relative_address;
    }
  };
  if constexpr (PreloadRoutes) prefetch(first_slot);
  float result = 0.0f;
#pragma unroll 1
  for (unsigned slot = first_slot; slot < num_slots; slot += WarpGroup) {
    unsigned expert;
    uint4 current_weight;
    uint32_t current_relative;
    if constexpr (PreloadRoutes) {
      expert = prefetched_expert;
      current_weight = prefetched_weight;
      current_relative = prefetched_relative;
      const unsigned next_slot = slot + WarpGroup;
      if (next_slot < kPreloadedSlots) prefetch(next_slot);
    } else {
      expert = QuantizeMiddle ? first_expert : unsigned(route_ids[WarpGroup == 2 ? slot : 0u]);
    }
    float y = 0.0f;
    if (expert < 256u) {
      const uintptr_t weight_address =
          reinterpret_cast<uintptr_t>(w) + (expert << 19) + weight_offset;
      const uintptr_t relative_address =
          reinterpret_cast<uintptr_t>(s) + (expert << 15) + relative_offset;
      float values[16], dot[2]{};
      if constexpr (QuantizeMiddle) {
#pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
          const auto address =
              static_cast<uint32_t>(__cvta_generic_to_shared(&input_cache[chunk][lane]));
          asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
                       : "=f"(values[chunk * 4]), "=f"(values[chunk * 4 + 1]),
                         "=f"(values[chunk * 4 + 2]), "=f"(values[chunk * 4 + 3])
                       : "r"(address)
                       : "memory");
        }
      } else {
        load_input(reinterpret_cast<const __nv_fp8_e4m3 *>(input_address), values);
      }
      if constexpr (PreloadRoutes) {
        dot_rows(current_weight, current_relative, values, dot);
      } else if constexpr (W2K32) {
        dot_rows(load_down_weight<true, W2N128>(reinterpret_cast<const int32_t *>(weight_address)),
                 *reinterpret_cast<const uint32_t *>(relative_address), values, dot);
      } else {
        dot_rows(load_weight(reinterpret_cast<const int32_t *>(weight_address)),
                 *reinterpret_cast<const uint32_t *>(relative_address), values, dot);
      }
      const float scale =
          QuantizeMiddle ? scale_cache[k64 >> 1] : *reinterpret_cast<const float *>(scale_address);
      const float scaled = warp_reduce_scatter2(dot[0] * scale, dot[1] * scale, lane);
      // Match the native down GEMM's BF16 result before weighting each expert.
      y = __bfloat162float(__float2bfloat16_rn(scaled * common[expert]));
      if constexpr (WarpGroup == 1) result += y * *route_weights;
    }
    if constexpr (WarpGroup == 2) {
      if ((lane & 15u) == 0) route_y[group][lane >> 4][slot] = y;
      if constexpr (!PreloadRoutes) {
        if (group == 0 && lane == 0) route_prob[slot] = expert < 256u ? route_weights[slot] : 0.0f;
      }
    }
    if constexpr (!QuantizeMiddle) {
      if constexpr (WarpGroup == 1) {
        ++route_ids;
        ++route_weights;
      }
      input_address += 512u * WarpGroup;
      scale_address += 4u * sizeof(float) * WarpGroup;
    }
  }
  if constexpr (WarpGroup == 2) __syncthreads();
  if (first_slot == 0 && (lane & 15u) == 0) {
    if constexpr (PreloadRoutes) {
#pragma unroll
      for (unsigned base = 0; base < kPreloadedSlots; base += 4) {
        const auto y = load<float, 4>(route_y[group][lane >> 4] + base);
        const auto probability = load<float, 4>(route_prob + base);
#pragma unroll
        for (unsigned index = 0; index < 4; ++index) {
          if ((valid_slots & (1u << (base + index))) != 0)
            result = fmaf(y[index], probability[index], result);
        }
      }
    } else if constexpr (WarpGroup == 2) {
#pragma unroll 1
      for (unsigned slot = 0; slot < num_slots; ++slot) {
        // Skip invalid routes even after zeroing their shared data.
        if (unsigned(route_ids[slot]) < 256u)
          result = fmaf(route_y[group][lane >> 4][slot], route_prob[slot], result);
      }
    }
    output[token * 2048 + n + (lane >> 4) * 8u] = __float2bfloat16_rn(result);
  }
}

__device__ __forceinline__ uint32_t input_half2(uint32_t packed) {
  const __half2_raw half = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(packed), __NV_E4M3);
  return uint32_t(half.x) | (uint32_t(half.y) << 16);
}

template <bool W2K32, bool W2N128>
__device__ __forceinline__ void down_hmma_k128(const __nv_fp8_e4m3 *input, const int32_t *weights,
                                               const uint8_t *relative, unsigned lane,
                                               float (&sum)[4]) {
  constexpr unsigned kK64Words = W2N128 ? 2u * kN128K32SliceWords : 16384u;
#pragma unroll
  for (unsigned k64 = 0; k64 < 2; ++k64) {
    const uint4 packed = load_down_weight<W2K32, W2N128>(weights + k64 * kK64Words);
    const uint32_t exponent = *reinterpret_cast<const uint32_t *>(relative + k64 * 4u);
    const uint32_t weight_words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (unsigned half = 0; half < 2; ++half) {
      const uint4 lo = decode_half2x4(weight_words[2u * half], (exponent >> (half * 16u)) & 255u);
      const uint4 hi =
          decode_half2x4(weight_words[2u * half + 1u], exponent >> (half * 16u + 8u) & 255u);
      const auto *x = input + k64 * 64u + half * 32u + (lane & 3u) * 4u;
      const uint32_t x0 = *reinterpret_cast<const uint32_t *>(x);
      const uint32_t x1 = *reinterpret_cast<const uint32_t *>(x + 16);
      using MMA = cute::SM80_16x8x16_F32F16F16F32_TN;
      MMA::fma(sum[0], sum[1], sum[2], sum[3], lo.x, hi.x, lo.z, hi.z, input_half2(x0),
               input_half2(x1), sum[0], sum[1], sum[2], sum[3]);
      MMA::fma(sum[0], sum[1], sum[2], sum[3], lo.y, hi.y, lo.w, hi.w, input_half2(x0 >> 16),
               input_half2(x1 >> 16), sum[0], sum[1], sum[2], sum[3]);
    }
  }
}

// Each warp owns one expert and 16 outputs. The eight MMA columns
// receive identical activations, and only the first column is stored.
template <bool W2K32, bool W2N128>
__global__ __launch_bounds__(256) void down_hmma_kernel(const __nv_fp8_e4m3 *middle,
                                                        const float *middle_scale, const int32_t *w,
                                                        const uint8_t *relative,
                                                        const float *common, const int *ids,
                                                        const float *weights,
                                                        __nv_bfloat16 *output) {
  constexpr unsigned kTop = 8;
  const unsigned token = blockIdx.y;
  const unsigned n = blockIdx.x * 16u;
  const unsigned n64 = n / 64u;
  const unsigned n16_in_n64 = (n % 64u) / 16u;
  const unsigned slot = threadIdx.x / 32u;
  const unsigned lane = threadIdx.x % 32u;
  const unsigned packed_thread = n16_in_n64 * 32u + lane;
  const unsigned relative_pair = n16_in_n64 * 8u + lane / 4u;
  __shared__ float expert_output[kTop][16];
  __shared__ float route_weights[kTop];
  __shared__ bool valid_slots[kTop];
  const unsigned route = token * kTop + slot;
  const unsigned expert = unsigned(ids[route]);
  float low = 0.0f, high = 0.0f;
  if (expert < 256u) {
    constexpr unsigned kK128Words = W2N128 ? 4u * kN128K32SliceWords : 32768u;
    const int32_t *weights_for_tile =
        w + (expert << 17) + down_weight_panel_offset<W2K32, W2N128>(n64, packed_thread);
    const uint8_t *relative_for_tile =
        relative + (expert << 15) + (n64 << 8) + (relative_pair << 3);
#pragma unroll 4
    for (unsigned k128 = 0; k128 < 4; ++k128) {
      float dot[4]{};
      down_hmma_k128<W2K32, W2N128>(middle + (route << 9) + (k128 << 7),
                                    weights_for_tile + k128 * kK128Words,
                                    relative_for_tile + (k128 << 13), lane, dot);
      const float activation_scale = middle_scale[route * 4u + k128];
      low = fmaf(dot[0], activation_scale, low);
      high = fmaf(dot[2], activation_scale, high);
    }
    const float expert_scale = common[expert];
    low = __bfloat162float(__float2bfloat16_rn(low * expert_scale));
    high = __bfloat162float(__float2bfloat16_rn(high * expert_scale));
  }
  if ((lane & 3u) == 0) {
    expert_output[slot][lane >> 2] = low;
    expert_output[slot][(lane >> 2) + 8u] = high;
  }
  if (lane == 0) {
    valid_slots[slot] = expert < 256u;
    route_weights[slot] = weights[route];
  }
  __syncthreads();
  if (threadIdx.x < 16u) {
    float result = 0.0f;
#pragma unroll
    for (unsigned slot = 0; slot < kTop; ++slot) {
      if (valid_slots[slot])
        result = fmaf(expert_output[slot][threadIdx.x], route_weights[slot], result);
    }
    output[token * 2048u + n + threadIdx.x] = __float2bfloat16_rn(result);
  }
}

}  // namespace
}  // namespace w4a8_warp_decode

bool fuse_moe_w4a8_warp_decode_async(void *output, const void *x, const float *x_scale,
                                     const void *w13, const uint8_t *s13, const float *ss13,
                                     const void *w2, const uint8_t *s2, const float *ss2,
                                     const int *ids, const float *weights, void *middle_bf16,
                                     void *middle_fp8, float *middle_scale, int num_seq, int top_k,
                                     cudaStream_t stream, bool w2_k32, bool w2_n128) {
  w4a8_warp_decode::gate_up_kernel<<<dim3(64, top_k, num_seq), 128, 0, stream>>>(
      static_cast<const __nv_fp8_e4m3 *>(x), x_scale, static_cast<const int32_t *>(w13), s13, ss13,
      ids, static_cast<__nv_bfloat16 *>(middle_bf16), top_k);
  const auto launch_down = [&]<bool W2K32, bool W2N128>() {
    if (top_k == 1) {
      w4a8_warp_decode::down_kernel<true, 1, false, W2K32, W2N128>
          <<<dim3(256, num_seq), 128, 0, stream>>>(
              middle_bf16, nullptr, static_cast<const int32_t *>(w2), s2, ss2, ids, weights,
              static_cast<__nv_bfloat16 *>(output), top_k);
    } else {
      w4a8_quantize_async<512, false>(middle_bf16, middle_fp8, middle_scale, num_seq * top_k,
                                      stream);
      if (num_seq == 2 && top_k == 8) {
        w4a8_warp_decode::down_hmma_kernel<W2K32, W2N128><<<dim3(128, num_seq), 256, 0, stream>>>(
            static_cast<const __nv_fp8_e4m3 *>(middle_fp8), middle_scale,
            static_cast<const int32_t *>(w2), s2, ss2, ids, weights,
            static_cast<__nv_bfloat16 *>(output));
      } else if (num_seq == 1 && top_k == 8) {
        w4a8_warp_decode::down_kernel<false, 2, true, W2K32, W2N128>
            <<<dim3(512, num_seq), 128, 0, stream>>>(
                middle_fp8, middle_scale, static_cast<const int32_t *>(w2), s2, ss2, ids, weights,
                static_cast<__nv_bfloat16 *>(output), top_k);
      } else {
        w4a8_warp_decode::down_kernel<false, 1, false, W2K32, W2N128>
            <<<dim3(256, num_seq), 128, 0, stream>>>(
                middle_fp8, middle_scale, static_cast<const int32_t *>(w2), s2, ss2, ids, weights,
                static_cast<__nv_bfloat16 *>(output), top_k);
      }
    }
  };  // NOLINT(readability/braces): templated lambda.
  if (w2_n128)
    launch_down.template operator()<true, true>();
  else if (w2_k32)
    launch_down.template operator()<true, false>();
  else
    launch_down.template operator()<false, false>();
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace fuse_moe
}  // namespace hpc
