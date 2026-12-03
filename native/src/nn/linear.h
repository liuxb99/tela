#pragma once

#include "kernels/linear/blas.h"
#include "kernels/linear/linear.h"
#include "lora/lora.h"
#include "nn/ctx.h"
#include "nn/norm.h"
#include "nn/tensor.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <span>

namespace h3::nn {

struct LinearHooks {
  int tap_slot = 0;
  PostChunkFn post = nullptr;
  void* post_ctx = nullptr;
  int post_begin = 0;
  int post_end = 0;
  bool post_needs_input = false;
};

struct Linear {
  linear::Weight w{};
  linear::Format format = linear::Format::bf16;
  linear::Path path = linear::Path::base;
  std::span<const lora::Factors> branch{};
  int chunk_rows = 4096;

  constexpr int out_features() const noexcept { return w.rows; }
  constexpr int in_features() const noexcept { return w.cols; }
  constexpr bool has_branch() const noexcept { return !branch.empty(); }

  Tensor<__nv_bfloat16> operator()(Ctx& c, Tensor<const __nv_bfloat16> x,
                                   const LinearHooks& hooks = {}) const {
    auto y = c.alloc<__nv_bfloat16>(x.rows, out_features());
    forward(c, x, y, hooks);
    return y;
  }
  void forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y,
               const LinearHooks& hooks = {}) const;

  Tensor<__nv_bfloat16> operator()(Ctx& c, const AdaNorm& norm, Tensor<__nv_bfloat16> h,
                                   const LinearHooks& hooks = {}) const {
    auto y = c.alloc<__nv_bfloat16>(h.rows, out_features());
    forward(c, norm, h, y, hooks);
    return y;
  }
  void forward(Ctx& c, const AdaNorm& norm, Tensor<__nv_bfloat16> h, Tensor<__nv_bfloat16> y,
               const LinearHooks& hooks = {}) const;

  void forward_slice(Ctx& c, const AdaNorm& norm, Tensor<__nv_bfloat16> h, int r0, int n,
                     Tensor<__nv_bfloat16> y, const LinearHooks& hooks = {}) const;

  Tensor<__nv_bfloat16> operator()(Ctx& c, const RmsNorm<__nv_bfloat16>& norm,
                                   Tensor<const __nv_bfloat16> x,
                                   const LinearHooks& hooks = {}) const {
    auto y = c.alloc<__nv_bfloat16>(x.rows, out_features());
    forward(c, norm, x, y, hooks);
    return y;
  }
  void forward(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<const __nv_bfloat16> x,
               Tensor<__nv_bfloat16> y, const LinearHooks& hooks = {}) const;

  void add_to(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> h,
              const LinearHooks& hooks = {}) const;
  void add_to(Ctx& c, Tensor<const __nv_bfloat16> x, const Gate& gate,
              const LinearHooks& hooks = {}) const;

  CodedTensor quantize(Ctx& c, Tensor<const __nv_bfloat16> x,
                       linear::Input input = linear::Input::plain) const;
  void forward_coded(Ctx& c, const CodedTensor& x, Tensor<__nv_bfloat16> y) const;
  void add_coded_to(Ctx& c, const CodedTensor& x, const Gate& gate) const;
};

static_assert(std::is_trivially_copyable_v<Linear>);

inline void dense_gemm(Ctx& c, const linear::DenseGemm& args) {
  if (c.is_measuring()) return;
  linear::dense_gemm(args, c.stream);
}

namespace detail {
std::size_t coded_bytes_for(linear::Format format, linear::Path path, linear::Input input, int rows, int cols,
                            const linear::Weight& w);
bool is_fused_int4_qnorm(linear::Format format, linear::Path path, const linear::Weight& w) noexcept;
bool needs_qnorm_tmp(linear::Format format, linear::Path path, const linear::Weight& w) noexcept;
linear::Coded run_quantize_norm(linear::Format format, linear::Path path, const AdaNorm& norm,
                                Tensor<__nv_bfloat16> h, int r0, int n, const linear::Weight& w, void* ws_mem,
                                __nv_bfloat16* norm_tmp, cudaStream_t stream);
}

}
