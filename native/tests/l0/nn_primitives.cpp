#include "check.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"
#include "nn/ctx.h"
#include "nn/flash.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"
#include "nn/tensor.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace h3;
using check::require;

template <class T>
struct DevVec {
  T* ptr = nullptr;
  std::size_t n = 0;

  DevVec() = default;
  explicit DevVec(std::size_t count) : n(count) {
    if (n > 0) CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
  }
  explicit DevVec(const std::vector<T>& host) : DevVec(host.size()) {
    if (n > 0) CUDA_CHECK(cudaMemcpy(ptr, host.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  }
  ~DevVec() {
    if (ptr) cudaFree(ptr);
  }
  DevVec(const DevVec&) = delete;
  DevVec& operator=(const DevVec&) = delete;
  DevVec(DevVec&& o) noexcept : ptr(o.ptr), n(o.n) { o.ptr = nullptr; o.n = 0; }
  DevVec& operator=(DevVec&& o) noexcept {
    if (this != &o) {
      if (ptr) cudaFree(ptr);
      ptr = o.ptr;
      n = o.n;
      o.ptr = nullptr;
      o.n = 0;
    }
    return *this;
  }

  std::vector<T> download() const {
    std::vector<T> out(n);
    if (n > 0) CUDA_CHECK(cudaMemcpy(out.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
  }
};

std::vector<__nv_bfloat16> rand_bf16(std::mt19937& rng, std::size_t n, float scale = 0.5f) {
  std::normal_distribution<float> dist(0.f, scale);
  std::vector<__nv_bfloat16> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = __float2bfloat16_rn(dist(rng));
  return out;
}

std::vector<__half> rand_f16(std::mt19937& rng, std::size_t n, float scale = 0.5f) {
  std::normal_distribution<float> dist(0.f, scale);
  std::vector<__half> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = __float2half_rn(dist(rng));
  return out;
}

std::vector<float> rand_f32(std::mt19937& rng, std::size_t n, float scale = 0.5f) {
  std::normal_distribution<float> dist(0.f, scale);
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = dist(rng);
  return out;
}

float max_abs_diff_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<float>& ref) {
  require(a.size() == ref.size(), "size mismatch");
  float m = 0.f;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(__bfloat162float(a[i]) - ref[i]));
  return m;
}

float max_abs_diff_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
  require(a.size() == b.size(), "size mismatch");
  float m = 0.f;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(__bfloat162float(a[i]) - __bfloat162float(b[i])));
  return m;
}

float max_abs_diff_f16(const std::vector<__half>& a, const std::vector<float>& ref) {
  require(a.size() == ref.size(), "size mismatch");
  float m = 0.f;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(__half2float(a[i]) - ref[i]));
  return m;
}

float max_abs_diff_f32(const std::vector<float>& a, const std::vector<float>& b) {
  require(a.size() == b.size(), "size mismatch");
  float m = 0.f;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

void test_tensor_and_scope() {
  nn::Tensor<__nv_bfloat16> empty_t{nullptr, 16, 64};
  require(!empty_t.empty() && !empty_t.has_data(), "measure tensor empty vs has_data");
  auto sl = empty_t.slice(4, 8);
  require(sl.data == nullptr && sl.rows == 8 && sl.cols == 64, "measure-safe slice");

  bool threw = false;
  try {
    (void)empty_t.slice(12, 8);
  } catch (const std::out_of_range&) {
    threw = true;
  }
  require(threw, "Tensor::slice OOB must throw");

  auto v = empty_t.view_as<float>(16, 32);
  require(v.rows == 16 && v.cols == 32 && v.bytes() == empty_t.bytes(), "view_as exact bytes");
  threw = false;
  try {
    (void)empty_t.view_as<float>(16, 33);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "view_as bad bytes must throw");

  nn::Ctx mc = nn::Ctx::measure();
  require(mc.is_measuring(), "Ctx::measure must be measuring");
  {
    auto s1 = mc.scope();
    auto a = mc.alloc<__nv_bfloat16>(16, 64);
    require(a.data == nullptr && a.rows == 16 && a.cols == 64, "measure alloc returns null data with shape");
    {
      auto s2 = mc.scope();
      (void)mc.alloc<float>(32, 64);
      require(mc.peak_bytes > 0, "peak_bytes advances");
    }
    require(mc.scratch.offset == 16u * 64u * 2u, "inner scope rewinds");
  }
  require(mc.scratch.offset == 0 && mc.total_bytes() >= 16u * 64u * 2u + 32u * 64u * 4u, "outer scope keeps peak");

  {
    auto s1 = mc.scope();
    (void)mc.alloc<__nv_bfloat16>(8, 64);
    auto s2 = mc.scope();
    (void)mc.alloc<__nv_bfloat16>(8, 64);
    s1.rewind();
    threw = false;
    try {
      s2.rewind();
    } catch (const std::logic_error&) {
      threw = true;
    }
    require(threw, "out-of-order Scope::rewind must throw");
  }
}

void test_coded_tensor_metadata() {
  std::vector<std::byte> dummy(1 << 20);
  auto c_int4 = nn::CodedTensor::at(linear::Format::int4, linear::Path::base, dummy.data(), 32, 256, 256, 32, 0);
  require(c_int4.scale_stride == 32 && c_int4.group_size == 256 && c_int4.rank == 32, "int4 CodedTensor::at");
  auto s_int4 = c_int4.slice(8, 16);
  require(s_int4.rows == 16 &&
              static_cast<std::uint8_t*>(s_int4.codes) == static_cast<std::uint8_t*>(c_int4.codes) + 8 * 128 &&
              s_int4.group_scale == c_int4.group_scale + 8 && s_int4.lora_t == c_int4.lora_t + 8 * 32,
          "int4 CodedTensor::slice offsets");

  bool threw = false;
  try {
    (void)c_int4.slice(4, 8);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "int4 CodedTensor::slice misaligned r0 must throw");

  auto c_w4a8 = nn::CodedTensor::at(linear::Format::int4, linear::Path::w4a8, dummy.data(), 32, 256, 256, 32, 0);
  auto s_w4a8 = c_w4a8.slice(16, 8);
  require(static_cast<std::int8_t*>(s_w4a8.codes) == static_cast<std::int8_t*>(c_w4a8.codes) + 16 * 256,
          "w4a8 CodedTensor::slice uses r0 * cols");

  auto c_nvfp4 = nn::CodedTensor::at(linear::Format::nvfp4, linear::Path::base, dummy.data(), 32, 256, 16, 32, 16);
  require(c_nvfp4.hadamard == 16 && c_nvfp4.view().hadamard == 16 && c_nvfp4.block_scale != nullptr &&
              c_nvfp4.lora_t != nullptr,
          "nvfp4 CodedTensor preserves hadamard and pointers");
  threw = false;
  try {
    (void)c_nvfp4.slice(0, 16);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "nvfp4 CodedTensor::slice must throw");

  linear::Weight w_nvfp4{};
  w_nvfp4.rows = 256;
  w_nvfp4.cols = 256;
  w_nvfp4.rank = 32;
  w_nvfp4.hadamard = 16;
  require(nn::detail::needs_qnorm_tmp(linear::Format::nvfp4, linear::Path::base, w_nvfp4),
          "nvfp4 rank>0 needs norm_tmp");
  w_nvfp4.rank = 0;
  require(!nn::detail::needs_qnorm_tmp(linear::Format::nvfp4, linear::Path::base, w_nvfp4),
          "nvfp4 rank==0 skips norm_tmp");

  linear::Weight w_r0{};
  w_r0.rows = 256;
  w_r0.cols = 256;
  w_r0.group_size = 256;
  w_r0.rank = 0;
  require(!nn::detail::is_fused_int4_qnorm(linear::Format::int4, linear::Path::base, w_r0) &&
              nn::detail::needs_qnorm_tmp(linear::Format::int4, linear::Path::base, w_r0),
          "w4a4 rank==0 must allocate norm_tmp");
}

void test_norms_and_adds(std::mt19937& rng, cudaStream_t stream) {
  constexpr int R = 17, C = 192;
  constexpr float eps = 1e-5f;

  const auto x_bf = rand_bf16(rng, R * C);
  const auto w_bf = rand_bf16(rng, C, 0.8f);
  const auto b_bf = rand_bf16(rng, C, 0.2f);
  const auto w_f32 = rand_f32(rng, C, 0.8f);
  const auto b_f32 = rand_f32(rng, C, 0.2f);
  const auto x_f16 = rand_f16(rng, R * C);
  const auto w_f16 = rand_f16(rng, C, 0.8f);
  const auto b_f16 = rand_f16(rng, C, 0.2f);
  const auto x_f32 = rand_f32(rng, R * C);

  DevVec<__nv_bfloat16> d_x_bf(x_bf), d_w_bf(w_bf), d_b_bf(b_bf);
  DevVec<float> d_w_f32(w_f32), d_b_f32(b_f32), d_x_f32(x_f32);
  DevVec<__half> d_x_f16(x_f16), d_w_f16(w_f16), d_b_f16(b_f16);
  Arena scratch; scratch.resize(4 << 20);

  auto run_rms_ref = [&](const auto& xv, const auto& wv, bool has_w) {
    std::vector<float> ref(R * C);
    for (int r = 0; r < R; ++r) {
      float ss = 0.f;
      for (int c = 0; c < C; ++c) {
        float v = 0.f;
        if constexpr (std::is_same_v<std::decay_t<decltype(xv[0])>, __nv_bfloat16>) v = __bfloat162float(xv[r * C + c]);
        else v = __half2float(xv[r * C + c]);
        ss += v * v;
      }
      const float inv = 1.f / std::sqrt(ss / float(C) + eps);
      for (int c = 0; c < C; ++c) {
        float v = 0.f, w = 1.f;
        if constexpr (std::is_same_v<std::decay_t<decltype(xv[0])>, __nv_bfloat16>) v = __bfloat162float(xv[r * C + c]);
        else v = __half2float(xv[r * C + c]);
        if (has_w) {
          if constexpr (std::is_same_v<std::decay_t<decltype(wv[0])>, __nv_bfloat16>) w = __bfloat162float(wv[c]);
          else if constexpr (std::is_same_v<std::decay_t<decltype(wv[0])>, __half>) w = __half2float(wv[c]);
          else w = wv[c];
        }
        ref[r * C + c] = v * inv * w;
      }
    }
    return ref;
  };

  nn::Ctx c = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
  {
    auto sc = c.scope();
    nn::RmsNorm<__nv_bfloat16, __nv_bfloat16> rn{d_w_bf.ptr, eps};
    auto out = rn(c, {d_x_bf.ptr, R, C});
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> got(R * C);
    CUDA_CHECK(cudaMemcpy(got.data(), out.data, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    require(max_abs_diff_bf16(got, run_rms_ref(x_bf, w_bf, true)) < 2e-2f, "RmsNorm<bf16,bf16>");

    DevVec<__nv_bfloat16> d_inplace(x_bf);
    nn::RmsNorm<__nv_bfloat16, float> rnf{d_w_f32.ptr, eps};
    rnf.forward(c, {d_inplace.ptr, R, C}, {d_inplace.ptr, R, C});
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(max_abs_diff_bf16(d_inplace.download(), run_rms_ref(x_bf, w_f32, true)) < 2e-2f, "RmsNorm<bf16,float> inplace");

    nn::RmsNorm<__half, float> rnhf{d_w_f32.ptr, eps};
    auto out_h = rnhf(c, {d_x_f16.ptr, R, C});
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__half> got_h(R * C);
    CUDA_CHECK(cudaMemcpy(got_h.data(), out_h.data, got_h.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    require(max_abs_diff_f16(got_h, run_rms_ref(x_f16, w_f32, true)) < 5e-3f, "RmsNorm<half,float>");

    nn::RmsNorm<__half, __half> rnhh{nullptr, eps};
    auto out_h2 = rnhh(c, {d_x_f16.ptr, R, C});
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(got_h.data(), out_h2.data, got_h.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    require(max_abs_diff_f16(got_h, run_rms_ref(x_f16, w_f16, false)) < 5e-3f, "RmsNorm<half,half> non-affine");
  }

  {
    auto sc = c.scope();
    nn::LayerNorm<float, __nv_bfloat16> ln_fb{d_w_bf.ptr, d_b_bf.ptr, eps};
    auto out = ln_fb(c, {d_x_f32.ptr, R, C});
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> got(R * C), ref(R * C);
    CUDA_CHECK(cudaMemcpy(got.data(), out.data, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int r = 0; r < R; ++r) {
      float mean = 0.f;
      for (int j = 0; j < C; ++j) mean += x_f32[r * C + j];
      mean /= float(C);
      float var = 0.f;
      for (int j = 0; j < C; ++j) {
        const float d = x_f32[r * C + j] - mean;
        var += d * d;
      }
      const float inv = 1.f / std::sqrt(var / float(C) + eps);
      for (int j = 0; j < C; ++j)
        ref[r * C + j] = (x_f32[r * C + j] - mean) * inv * __bfloat162float(w_bf[j]) + __bfloat162float(b_bf[j]);
    }
    require(max_abs_diff_f32(got, ref) < 1e-4f, "LayerNorm<float,bf16>");

    nn::LayerNorm<__nv_bfloat16, float> ln_bf{d_w_f32.ptr, nullptr, eps};
    auto out_bf = ln_bf(c, {d_x_bf.ptr, R, C});
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> got_bf(R * C);
    CUDA_CHECK(cudaMemcpy(got_bf.data(), out_bf.data, got_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    for (int r = 0; r < R; ++r) {
      float mean = 0.f;
      for (int j = 0; j < C; ++j) mean += __bfloat162float(x_bf[r * C + j]);
      mean /= float(C);
      float var = 0.f;
      for (int j = 0; j < C; ++j) {
        const float d = __bfloat162float(x_bf[r * C + j]) - mean;
        var += d * d;
      }
      const float inv = 1.f / std::sqrt(var / float(C) + eps);
      for (int j = 0; j < C; ++j) ref[r * C + j] = (__bfloat162float(x_bf[r * C + j]) - mean) * inv * w_f32[j];
    }
    require(max_abs_diff_bf16(got_bf, ref) < 3e-2f, "LayerNorm<bf16,float> no bias");

    nn::LayerNorm<__half, __half> ln_hh{d_w_f16.ptr, d_b_f16.ptr, eps};
    auto out_hh = ln_hh(c, {d_x_f16.ptr, R, C});
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(out_hh.rows == R && out_hh.cols == C, "LayerNorm<half,half>");
  }

  {
    const auto shift = rand_f32(rng, C, 0.2f);
    const auto scale = rand_f32(rng, C, 0.2f);
    DevVec<float> d_shift(shift), d_scale(scale);
    auto sc = c.scope();
    nn::AdaNorm ada_ln = nn::AdaNorm::layer(nullptr, eps, d_shift.ptr, d_scale.ptr);
    require(!ada_ln.can_fuse_quant(), "AdaNorm::layer weight==nullptr cannot fuse");
    auto out = ada_ln(c, {d_x_bf.ptr, R, C});
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> got(R * C);
    CUDA_CHECK(cudaMemcpy(got.data(), out.data, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> ref(R * C);
    for (int r = 0; r < R; ++r) {
      float mean = 0.f;
      for (int j = 0; j < C; ++j) mean += __bfloat162float(x_bf[r * C + j]);
      mean /= float(C);
      float var = 0.f;
      for (int j = 0; j < C; ++j) {
        const float d = __bfloat162float(x_bf[r * C + j]) - mean;
        var += d * d;
      }
      const float inv = 1.f / std::sqrt(var / float(C) + eps);
      for (int j = 0; j < C; ++j) ref[r * C + j] = ((__bfloat162float(x_bf[r * C + j]) - mean) * inv) * (1.f + scale[j]) + shift[j];
    }
    require(max_abs_diff_bf16(got, ref) < 3e-2f, "AdaNorm::layer weight==nullptr");

    auto ada_res = ada_ln;
    ada_res.residual = linear::Residual{d_x_bf.ptr, d_scale.ptr};
    bool threw = false;
    try {
      (void)ada_res(c, {d_x_bf.ptr, R, C});
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "AdaNorm::forward with residual must throw");
  }

  {
    const auto y_bf = rand_bf16(rng, R * C);
    const auto g_f32 = rand_f32(rng, C, 0.5f);
    DevVec<__nv_bfloat16> d_dst(x_bf), d_src(y_bf);
    DevVec<float> d_g(g_f32);
    nn::add_inplace(c, {d_dst.ptr, R, C}, {d_src.ptr, R, C});
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> ref(R * C);
    for (int i = 0; i < R * C; ++i) ref[i] = __bfloat162float(x_bf[i]) + __bfloat162float(y_bf[i]);
    require(max_abs_diff_bf16(d_dst.download(), ref) < 2e-2f, "nn::add_inplace");

    DevVec<__nv_bfloat16> d_h(x_bf);
    nn::Gate g = nn::Gate::make({d_h.ptr, R, C}, d_g.ptr);
    nn::add_gated(c, g, {d_src.ptr, R, C});
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int r = 0; r < R; ++r)
      for (int j = 0; j < C; ++j)
        ref[r * C + j] = __bfloat162float(x_bf[r * C + j]) + __bfloat162float(y_bf[r * C + j]) * g_f32[j];
    require(max_abs_diff_bf16(d_h.download(), ref) < 2e-2f, "nn::add_gated broadcast");
  }
}

struct OwnedInt4Weight {
  DevVec<std::uint8_t> mem;
  linear::Weight w{};
};

OwnedInt4Weight make_int4_weight(std::mt19937& rng, int rows, int cols, int rank, int group, cudaStream_t stream) {
  OwnedInt4Weight ow;
  ow.mem = DevVec<std::uint8_t>(linear::int4::weight_bytes(rows, cols, rank, group));
  CUDA_CHECK(cudaMemsetAsync(ow.mem.ptr, 0, ow.mem.n, stream));
  ow.w = linear::int4::place_weight(ow.mem.ptr, rows, cols, rank, group);
  const auto wf = rand_f32(rng, std::size_t(rows) * cols, 0.1f);
  DevVec<float> d_wf(wf);
  const auto smooth = std::vector<__nv_bfloat16>(cols, __float2bfloat16_rn(1.f));
  DevVec<__nv_bfloat16> d_smooth(smooth);
  const int groups = cols / group;
  DevVec<__half> d_wscale(std::size_t(rows) * groups);
  linear::int4::quantize_residual_weight(d_wf.ptr, rows, cols, 1.0f, static_cast<std::uint8_t*>(ow.w.codes),
                                         d_wscale.ptr, stream, group);
  const auto ld = rank > 0 ? rand_bf16(rng, std::size_t(rank) * cols, 0.05f) : std::vector<__nv_bfloat16>{};
  const auto lu = rank > 0 ? rand_bf16(rng, std::size_t(rows) * rank, 0.05f) : std::vector<__nv_bfloat16>{};
  DevVec<__nv_bfloat16> d_ld(ld);
  if (rank > 0) CUDA_CHECK(cudaMemcpyAsync(const_cast<__nv_bfloat16*>(ow.w.lora_up), lu.data(), lu.size() * 2, cudaMemcpyHostToDevice, stream));
  linear::int4::prepare_weight(d_wscale.ptr, rank > 0 ? d_ld.ptr : nullptr, d_smooth.ptr, ow.w, stream);
  if (rank == 0) ow.w.lora_down = nullptr;
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return ow;
}

void test_linear_mlp_hooks_and_formats(std::mt19937& rng, cudaStream_t stream) {
  constexpr int R = 48, H = 256, F = 512;
  constexpr float eps = 1e-5f;

  const auto h_host = rand_bf16(rng, R * H, 0.4f);
  const auto w_norm = rand_bf16(rng, H, 0.9f);
  const auto table_host = rand_f32(rng, 2 * 6 * H, 0.15f);
  const std::vector<norm::Range> ranges_host = {{0, 20, 0}, {20, R, 1}};

  DevVec<__nv_bfloat16> d_wnorm(w_norm);
  DevVec<float> d_table(table_host);
  DevVec<norm::Range> d_ranges(ranges_host);

  nn::AdaNorm ada_ranged{d_wnorm.ptr, eps, d_table.ptr, d_table.ptr + H, 6 * H, d_ranges.ptr, 2, false, std::nullopt};
  nn::RmsNorm<__nv_bfloat16> rms{d_wnorm.ptr, eps};

  auto check_format = [&](linear::Format fmt, linear::Path path, const linear::Weight& w_lin,
                          const linear::Weight& w_fc1, const linear::Weight& w_fc2, int fused_chunk,
                          const char* label) {
    nn::Linear lin{.w = w_lin, .format = fmt, .path = path, .branch = {}, .chunk_rows = 24};
    nn::Mlp mlp{.fc1 = {.w = w_fc1, .format = fmt, .path = path, .branch = {}, .chunk_rows = 24},
                .fc2 = {.w = w_fc2, .format = fmt, .path = path, .branch = {}, .chunk_rows = 24},
                .act = nn::Activation::swiglu,
                .chunk_rows = 24,
                .fused_chunk_rows = fused_chunk};

    nn::Ctx mc = nn::Ctx::measure();
    nn::Tensor<__nv_bfloat16> mh{nullptr, R, H};
    auto m_gate = nn::Gate::ranged(mh, d_table.ptr + 2 * H, 6 * H, d_ranges.ptr, 2);
    {
      auto s = mc.scope();
      auto y = lin(mc, ada_ranged, mh);
      lin.add_to(mc, y, m_gate);
      mlp.add_to(mc, ada_ranged, m_gate);
    }
    const std::size_t measured_bytes = mc.total_bytes();
    require(measured_bytes > 0, std::string(label) + ": measure bytes must be positive");

    Arena arena; arena.resize(measured_bytes);
    DevVec<__nv_bfloat16> d_h(h_host);
    nn::Tensor<__nv_bfloat16> h{d_h.ptr, R, H};
    auto gate = nn::Gate::ranged(h, d_table.ptr + 2 * H, 6 * H, d_ranges.ptr, 2);

    nn::Ctx c = nn::Ctx::over(arena.at(0), measured_bytes, stream, {}, true);
    {
      auto s = c.scope();
      auto y = lin(c, ada_ranged, h);
      lin.add_to(c, y, gate);
      mlp.add_to(c, ada_ranged, gate);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(c.total_bytes() == measured_bytes, std::string(label) + ": Ctx::over peak != Ctx::measure peak");

    const auto out_h = d_h.download();
    for (const auto& v : out_h) require(std::isfinite(__bfloat162float(v)), std::string(label) + ": non-finite output");
  };

  {
    const auto wf1 = rand_f32(rng, H * H, 0.1f);
    const auto wfc1 = rand_f32(rng, (2 * F) * H, 0.1f);
    const auto wfc2 = rand_f32(rng, H * F, 0.1f);
    DevVec<float> dw1(wf1), dwfc1(wfc1), dwfc2(wfc2);
    DevVec<__nv_bfloat16> b1(H * H), bfc1(2 * F * H), bfc2(H * F);
    linear::Weight w1{b1.ptr, nullptr, nullptr, H, H};
    linear::Weight wf1w{bfc1.ptr, nullptr, nullptr, 2 * F, H};
    linear::Weight wf2w{bfc2.ptr, nullptr, nullptr, H, F};
    linear::quantize_weight(linear::Format::bf16, dw1.ptr, std::nullopt, w1, stream);
    linear::quantize_weight(linear::Format::bf16, dwfc1.ptr, std::nullopt, wf1w, stream);
    linear::quantize_weight(linear::Format::bf16, dwfc2.ptr, std::nullopt, wf2w, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    check_format(linear::Format::bf16, linear::Path::base, w1, wf1w, wf2w, 0, "BF16");

    nn::Mlp gelu_mlp{.fc1 = {.w = w1, .format = linear::Format::bf16, .path = linear::Path::base, .branch = {}, .chunk_rows = 24},
                     .fc2 = {.w = w1, .format = linear::Format::bf16, .path = linear::Path::base, .branch = {}, .chunk_rows = 24},
                     .act = nn::Activation::gelu_tanh,
                     .chunk_rows = 24};
    Arena a; a.resize(2 << 20);
    DevVec<__nv_bfloat16> dh(h_host);
    nn::Ctx c = nn::Ctx::over(a.at(0), a.capacity(), stream);
    gelu_mlp.add_to(c, rms, {dh.ptr, R, H});
    gelu_mlp.act = nn::Activation::gelu_exact;
    gelu_mlp.add_to(c, rms, {dh.ptr, R, H});
    gelu_mlp.act = nn::Activation::silu;
    gelu_mlp.add_to(c, rms, {dh.ptr, R, H});
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (const auto& v : dh.download()) require(std::isfinite(__bfloat162float(v)), "gelu/silu finite");
  }

  {
    const auto wf1 = rand_f32(rng, H * H, 0.1f);
    const auto wfc1 = rand_f32(rng, (2 * F) * H, 0.1f);
    const auto wfc2 = rand_f32(rng, H * F, 0.1f);
    DevVec<float> dw1(wf1), dwfc1(wfc1), dwfc2(wfc2);
    auto make_i8 = [&](DevVec<std::uint8_t>& buf, const float* src, int rows, int cols) {
      buf = DevVec<std::uint8_t>(linear::weight_bytes(linear::Format::int8, rows, cols));
      linear::Weight w{};
      w.codes = buf.ptr;
      w.scale = reinterpret_cast<float*>(buf.ptr + round_up(std::size_t(rows) * cols, std::size_t(256)));
      w.rows = rows;
      w.cols = cols;
      linear::quantize_weight(linear::Format::int8, src, std::nullopt, w, stream);
      return w;
    };
    DevVec<std::uint8_t> m1, mfc1, mfc2;
    linear::Weight w1 = make_i8(m1, dw1.ptr, H, H);
    linear::Weight wf1w = make_i8(mfc1, dwfc1.ptr, 2 * F, H);
    linear::Weight wf2w = make_i8(mfc2, dwfc2.ptr, H, F);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    check_format(linear::Format::int8, linear::Path::base, w1, wf1w, wf2w, 32, "INT8");

    Arena a; a.resize(4 << 20);
    DevVec<__nv_bfloat16> d_h(h_host);
    nn::Tensor<__nv_bfloat16> h{d_h.ptr, R, H};
    auto gate = nn::Gate::ranged(h, d_table.ptr + 2 * H, 6 * H, d_ranges.ptr, 2);

    struct HookRec {
      int post_fc1_rows = 0;
      int post_fc2_rows = 0;
      int post_fc2_gate_calls = 0;
      int tap_calls = 0;
      int tap_rows = 0;
    } rec;

    auto post_fc1 = [](void* ctx, int, nn::Tensor<__nv_bfloat16> out_chunk, const nn::Gate* g,
                       nn::Tensor<const __nv_bfloat16>, linear::Input, cudaStream_t) {
      auto* r = static_cast<HookRec*>(ctx);
      require(g == nullptr && !out_chunk.empty(), "post_fc1 receives non-empty out_chunk and null gate");
      r->post_fc1_rows += out_chunk.rows;
    };
    auto post_fc2 = [](void* ctx, int row_begin, nn::Tensor<__nv_bfloat16> out_chunk, const nn::Gate* g,
                       nn::Tensor<const __nv_bfloat16> in_chunk, linear::Input, cudaStream_t) {
      auto* r = static_cast<HookRec*>(ctx);
      require(out_chunk.empty() && g != nullptr && g->begin == row_begin && !in_chunk.empty(),
              "post_fc2 on gated add_to receives Gate* sliced to row_begin and non-empty in_chunk");
      r->post_fc2_rows += in_chunk.rows;
      r->post_fc2_gate_calls += 1;
    };
    auto tap_fn = [](void* ctx, int, const __nv_bfloat16* x, int rows, int, cudaStream_t) {
      auto* r = static_cast<HookRec*>(ctx);
      require(x != nullptr && rows > 0, "tap receives live tensor");
      r->tap_calls += 1;
      r->tap_rows += rows;
    };

    nn::Mlp mlp{.fc1 = {.w = wf1w, .format = linear::Format::int8, .path = linear::Path::base, .branch = {}, .chunk_rows = 16},
                .fc2 = {.w = wf2w, .format = linear::Format::int8, .path = linear::Path::base, .branch = {}, .chunk_rows = 16},
                .act = nn::Activation::swiglu,
                .chunk_rows = 16,
                .fused_chunk_rows = 32};
    nn::MlpHooks hooks{.tap_fc1_slot = 2, .post_fc1_pre_act = post_fc1, .post_fc2 = post_fc2,
                       .post_ctx = &rec, .post_begin = 30, .post_end = 44};

    nn::Ctx mc = nn::Ctx::measure();
    mc.tap = {tap_fn, &rec, 0};
    mlp.add_to(mc, ada_ranged, nn::Gate::ranged({nullptr, R, H}, d_table.ptr + 2 * H, 6 * H, d_ranges.ptr, 2), hooks);
    require(rec.tap_calls == 0 && rec.post_fc1_rows == 0 && rec.post_fc2_rows == 0,
            "Ctx::measure must NOT invoke Tap or PostChunkFn");

    nn::Ctx c = nn::Ctx::over(a.at(0), a.capacity(), stream, {tap_fn, &rec, 0}, false);
    mlp.add_to(c, ada_ranged, gate, hooks);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(rec.post_fc1_rows == 14 && rec.post_fc2_rows == 14 && rec.post_fc2_gate_calls >= 1 && rec.tap_rows == 2 * R,
            "PostChunkFn clipped range and Tap counts exact");

    nn::Linear lin_i8{.w = w1, .format = linear::Format::int8, .path = linear::Path::base, .branch = {}, .chunk_rows = 16};
    DevVec<__nv_bfloat16> d_h2(h_host);
    auto gate_bcast = nn::Gate::make({d_h2.ptr, R, H}, d_table.ptr + 2 * H);
    nn::Ctx c2 = nn::Ctx::over(a.at(0), a.capacity(), stream);
    lin_i8.add_to(c2, {d_h.ptr, R, H}, gate_bcast);
    auto ct = lin_i8.quantize(c2, {d_h.ptr, R, H});
    auto ct_half = ct.slice(16, 16);
    DevVec<__nv_bfloat16> d_y_sub(16 * H);
    lin_i8.forward_coded(c2, ct_half, {d_y_sub.ptr, 16, H});
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (const auto& v : d_y_sub.download()) require(std::isfinite(__bfloat162float(v)), "CodedTensor::slice INT8 GEMM");
  }

  {
    auto ow1 = make_int4_weight(rng, H, H, 32, 256, stream);
    auto owfc1 = make_int4_weight(rng, 2 * F, H, 32, 256, stream);
    auto owfc2 = make_int4_weight(rng, H, F, 32, 256, stream);
    check_format(linear::Format::int4, linear::Path::base, ow1.w, owfc1.w, owfc2.w, 32, "W4A4-g256-r32");
    check_format(linear::Format::int4, linear::Path::w4a8, ow1.w, owfc1.w, owfc2.w, 32, "W4A8-g256-r32");

    auto ow_r0 = make_int4_weight(rng, H, H, 0, 256, stream);
    check_format(linear::Format::int4, linear::Path::base, ow_r0.w, owfc1.w, owfc2.w, 32, "W4A4-r0");
  }
}

void test_flash_and_cuda_graph(std::mt19937& rng, cudaStream_t stream) {
  constexpr int R = 32, H = 256, F = 512;
  constexpr int QH = 4, KVH = 4, HD = 64;
  constexpr float eps = 1e-5f;

  const auto qkv_host = rand_bf16(rng, R * (QH + 2 * KVH) * HD, 0.3f);
  const auto qn_host = rand_bf16(rng, HD, 1.f);
  const auto kn_host = rand_bf16(rng, HD, 1.f);
  DevVec<__nv_bfloat16> d_qkv(qkv_host), d_qn(qn_host), d_kn(kn_host), d_out(R * QH * HD);

  {
    nn::Ctx mc = nn::Ctx::measure();
    auto a = nn::packed_qkv({nullptr, R, (QH + 2 * KVH) * HD}, {nullptr, R, QH * HD}, QH, KVH, HD)
                 .causal()
                 .qk_norm(d_qn.ptr, d_kn.ptr, eps);
    nn::attend(mc, a);
  }
  {
    Arena ar; ar.resize(1 << 20);
    nn::Ctx c = nn::Ctx::over(ar.at(0), ar.capacity(), stream);
    auto a = nn::packed_qkv({d_qkv.ptr, R, (QH + 2 * KVH) * HD}, {d_out.ptr, R, QH * HD}, QH, KVH, HD)
                 .full()
                 .qk_norm(d_qn.ptr, d_kn.ptr, eps);
    nn::attend(c, a);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (const auto& v : d_out.download()) require(std::isfinite(__bfloat162float(v)), "nn::attend finite");
  }

  const auto h_host = rand_bf16(rng, R * H, 0.4f);
  const auto wn_host = rand_bf16(rng, H, 0.9f);
  const auto table_host = rand_f32(rng, 6 * H, 0.15f);
  const std::vector<norm::Range> ranges_host = {{0, R, 0}};
  DevVec<__nv_bfloat16> d_wn(wn_host);
  DevVec<float> d_table(table_host);
  DevVec<norm::Range> d_ranges(ranges_host);

  auto ow1 = make_int4_weight(rng, H, H, 32, 256, stream);
  auto owfc1 = make_int4_weight(rng, 2 * F, H, 32, 256, stream);
  auto owfc2 = make_int4_weight(rng, H, F, 32, 256, stream);

  nn::AdaNorm ada{d_wn.ptr, eps, d_table.ptr, d_table.ptr + H, 6 * H, d_ranges.ptr, 1, false, std::nullopt};
  nn::Linear lin{.w = ow1.w, .format = linear::Format::int4, .path = linear::Path::base, .branch = {}, .chunk_rows = 32};
  nn::Mlp mlp{.fc1 = {.w = owfc1.w, .format = linear::Format::int4, .path = linear::Path::base, .branch = {}, .chunk_rows = 32},
              .fc2 = {.w = owfc2.w, .format = linear::Format::int4, .path = linear::Path::base, .branch = {}, .chunk_rows = 32},
              .act = nn::Activation::swiglu,
              .chunk_rows = 32,
              .fused_chunk_rows = 32};

  nn::Ctx mc = nn::Ctx::measure();
  {
    auto s = mc.scope();
    nn::Tensor<__nv_bfloat16> mh{nullptr, R, H};
    auto mg = nn::Gate::ranged(mh, d_table.ptr + 2 * H, 6 * H, d_ranges.ptr, 1);
    auto y = lin(mc, ada, mh);
    lin.add_to(mc, y, mg);
    mlp.add_to(mc, ada, mg);
  }
  const std::size_t ws_bytes = mc.total_bytes();
  Arena arena; arena.resize(ws_bytes);

  DevVec<__nv_bfloat16> d_eager(h_host), d_graph(h_host);
  auto run_body = [&](__nv_bfloat16* h_ptr, cudaStream_t s) {
    nn::Ctx c = nn::Ctx::over(arena.at(0), ws_bytes, s);
    auto sc = c.scope();
    nn::Tensor<__nv_bfloat16> h{h_ptr, R, H};
    auto g = nn::Gate::ranged(h, d_table.ptr + 2 * H, 6 * H, d_ranges.ptr, 1);
    auto y = lin(c, ada, h);
    lin.add_to(c, y, g);
    mlp.add_to(c, ada, g);
  };

  run_body(d_eager.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto eager_out = d_eager.download();

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  {
    gpu::StreamSyncGuard guard(stream);
    run_body(d_graph.ptr, stream);
  }
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  CUDA_CHECK(cudaGraphLaunch(exec, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);

  const auto graph_out = d_graph.download();
  require(max_abs_diff_bf16(eager_out, graph_out) == 0.f, "CUDA Graph replay must be bit-exact with eager");
}

void test_core_raii_and_ring_lease(cudaStream_t stream) {
  auto s = gpu::Stream::create(true, true);
  auto e = gpu::Event::create();
  require(bool(s) && bool(e), "gpu::Stream and gpu::Event create");
  e.record(s);
  e.wait_on(stream);

  constexpr std::size_t k_piece = 4096;
  constexpr int k_count = 4;
  auto host = std::make_unique<Pinned>(k_piece * k_count);
  for (int i = 0; i < k_count; ++i) std::memset(host->data() + i * k_piece, 0x11 * (i + 1), k_piece);
  Pieces pieces = Pieces::uniform(host->data(), k_piece, k_count);
  require(pieces.copies.size() == k_count && pieces.slot_bytes == k_piece, "Pieces::uniform");

  Arena dev; dev.resize(k_piece * 2);
  Ring ring(pieces, 2, static_cast<std::byte*>(dev.at(0)), stream);
  ring.prefetch();
  for (int i = 0; i < k_count; ++i) {
    auto g = ring.lease(i);
    require(g.ptr != nullptr, "Ring::lease ptr");
    std::vector<std::byte> got(k_piece);
    CUDA_CHECK(cudaMemcpyAsync(got.data(), g.ptr, k_piece, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(got[0] == std::byte(0x11 * (i + 1)), "Ring::lease data intact");
    if (i == 0) g.release();
  }

  PinnedUploader uploader("test_uploader", std::size_t(4) << 20, 2);
  std::vector<std::uint32_t> src(1 << 18, 0xCAFEBABEu);
  DevVec<std::uint32_t> dst(src.size());
  uploader.upload(dst.ptr, src.data(), src.size() * sizeof(std::uint32_t), stream);
  uploader.drain();
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto got = dst.download();
  require(got.front() == 0xCAFEBABEu && got.back() == 0xCAFEBABEu, "PinnedUploader upload parity");
}

}

int main() {
  return check::run("nn_primitives", [] {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};
    std::mt19937 rng(20261203);
    auto stream = gpu::Stream::create(true, true);
    test_tensor_and_scope();
    test_coded_tensor_metadata();
    test_norms_and_adds(rng, stream);
    test_linear_mlp_hooks_and_formats(rng, stream);
    test_flash_and_cuda_graph(rng, stream);
    test_core_raii_and_ring_lease(stream);
  });
}
