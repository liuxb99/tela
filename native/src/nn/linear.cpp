#include "nn/linear.h"

#include "core/math.h"
#include "core/perf.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"

#include <algorithm>
#include <stdexcept>

namespace h3::nn {
namespace {

int effective_chunk(int rows, int chunk_rows) noexcept {
  return (chunk_rows > 0 && chunk_rows < rows) ? chunk_rows : rows;
}

void emit_post(const LinearHooks& hooks, int r0, int n, Tensor<__nv_bfloat16> out_chunk, const Gate* chunk_gate,
               Tensor<const __nv_bfloat16> in_chunk, linear::Input in_kind, cudaStream_t stream) {
  if (!hooks.post) return;
  const int lo = std::max(hooks.post_begin, r0);
  const int hi = std::min(hooks.post_end, r0 + n);
  if (hi <= lo) return;
  const int off = lo - r0;
  const int len = hi - lo;
  const Tensor<__nv_bfloat16> clipped_out = out_chunk.empty() ? Tensor<__nv_bfloat16>{} : out_chunk.slice(off, len);
  const Tensor<const __nv_bfloat16> clipped_in =
      in_chunk.empty() ? Tensor<const __nv_bfloat16>{} : in_chunk.slice(off, len);
  if (chunk_gate) {
    const Gate g = chunk_gate->slice(off, len);
    hooks.post(hooks.post_ctx, lo, clipped_out, &g, clipped_in, in_kind, stream);
  } else {
    hooks.post(hooks.post_ctx, lo, clipped_out, nullptr, clipped_in, in_kind, stream);
  }
}

}

namespace detail {

std::size_t coded_bytes_for(linear::Format format, linear::Path path, linear::Input input, int rows, int cols,
                            const linear::Weight& w) {
  if (rows <= 0 || cols <= 0) return 0;
  if (format == linear::Format::int4) {
    const int grp = (w.group_size == 256 || w.group_size == 128 || w.group_size == 64) ? w.group_size : 64;
    return path == linear::Path::w4a8 ? linear::w4a8::coded_bytes(input, rows, cols, w.rank, grp)
                                      : linear::int4::coded_bytes(input, rows, cols, w.rank, grp);
  }
  if (format == linear::Format::nvfp4)
    return linear::nvfp4::coded_bytes(input, rows, cols, path, w.rank);
  return linear::coded_bytes(format, input, rows, cols, path);
}

bool is_fused_int4_qnorm(linear::Format format, linear::Path path, const linear::Weight& w) noexcept {
  if (format != linear::Format::int4 || w.lora_down == nullptr) return false;
  return (w.group_size == 256 && w.rank == 32) ||
         (path != linear::Path::w4a8 && w.group_size == 128 && w.rank == 64);
}

bool needs_qnorm_tmp(linear::Format format, linear::Path path, const linear::Weight& w) noexcept {
  return (format == linear::Format::int4 && !is_fused_int4_qnorm(format, path, w)) ||
         (format == linear::Format::nvfp4 && w.rank > 0);
}

linear::Coded run_quantize_norm(linear::Format format, linear::Path path, const AdaNorm& norm,
                                Tensor<__nv_bfloat16> h, int r0, int n, const linear::Weight& w, void* ws_mem,
                                __nv_bfloat16* norm_tmp, cudaStream_t stream) {
  const linear::Norm raw = norm.raw();
  if (is_fused_int4_qnorm(format, path, w)) {
    return path == linear::Path::w4a8
               ? linear::w4a8::quantize_norm(raw, h.data, r0, n, h.cols, w, ws_mem, nullptr, stream)
               : linear::int4::quantize_norm(raw, h.data, r0, n, h.cols, w, ws_mem, nullptr, stream);
  }
  return linear::quantize_norm(format, path, raw, h.data, r0, n, h.cols, ws_mem, stream, &w, norm_tmp);
}

}

linear::Coded CodedTensor::view() const noexcept {
  return linear::Coded{
      .codes = codes,
      .scale = scale,
      .rows = rows,
      .cols = cols,
      .group_scale = group_scale,
      .lora_t = lora_t,
      .scale_stride = scale_stride,
      .rank = rank,
      .group_size = group_size,
      .block_scale = block_scale,
      .hadamard = hadamard,
  };
}

CodedTensor CodedTensor::at(linear::Format fmt, linear::Path p, void* mem, int r, int c, int group, int rnk, int had) {
  CodedTensor out{};
  out.format = fmt;
  out.path = p;
  out.rows = r;
  out.cols = c;
  out.rank = rnk;
  out.hadamard = had;
  auto* base = static_cast<std::uint8_t*>(mem);
  switch (fmt) {
    case linear::Format::bf16:
      out.codes = base;
      if (base) out.plain = {reinterpret_cast<const __nv_bfloat16*>(base), r, c};
      return out;
    case linear::Format::int8:
      out.codes = base;
      if (base) out.scale = reinterpret_cast<float*>(base + round_up(std::size_t(r) * std::size_t(c), std::size_t(256)));
      return out;
    case linear::Format::int4: {
      const int grp = (group == 256) ? 256 : ((group == 128) ? 128 : 64);
      const int stride = round_up(r, 8);
      const bool is_w4a8 = (p == linear::Path::w4a8);
      const std::size_t code_bytes = is_w4a8 ? (std::size_t(r) * std::size_t(c)) : (std::size_t(r) * std::size_t(c / 2));
      std::size_t off = round_up(code_bytes, std::size_t(128));
      out.codes = base;
      out.group_scale = base ? reinterpret_cast<__half*>(base + off) : nullptr;
      off = round_up(off + std::size_t(c / grp) * std::size_t(stride) * sizeof(__half), std::size_t(128));
      out.lora_t = (base && rnk > 0) ? reinterpret_cast<__nv_bfloat16*>(base + off) : nullptr;
      out.scale_stride = stride;
      out.group_size = grp;
      return out;
    }
    case linear::Format::nvfp4: {
      const bool is_a8 = (p == linear::Path::w4a8);
      const int s_stride = is_a8 ? linear::nvfp4::mxfp8_scale_stride(r) : linear::nvfp4::scale_row_stride(r);
      const std::size_t code_bytes = round_up(std::size_t(r) * std::size_t(is_a8 ? c : c / 2), std::size_t(256));
      const std::size_t scale_bytes =
          round_up(std::size_t(linear::nvfp4::scale_k64_count(c)) * std::size_t(s_stride) *
                       (is_a8 ? sizeof(std::uint16_t) : sizeof(std::uint32_t)),
                   std::size_t(256));
      const std::size_t row_s2_bytes = is_a8 ? 0 : round_up(std::size_t(r) * sizeof(float), std::size_t(256));
      out.codes = base;
      out.block_scale = base ? (base + code_bytes) : nullptr;
      out.scale = (!is_a8 && base) ? reinterpret_cast<float*>(base + code_bytes + scale_bytes) : nullptr;
      out.lora_t =
          (rnk > 0 && base) ? reinterpret_cast<__nv_bfloat16*>(base + code_bytes + scale_bytes + row_s2_bytes) : nullptr;
      out.scale_stride = s_stride;
      out.group_size = is_a8 ? linear::nvfp4::k_mxfp8_block : linear::nvfp4::k_block_elems;
      return out;
    }
  }
  return out;
}

CodedTensor CodedTensor::slice(int r0, int n) const {
  if (r0 < 0 || n < 0 || r0 > rows || n > rows - r0) [[unlikely]]
    detail::throw_oob("CodedTensor::slice", r0, n, rows);
  if (format == linear::Format::nvfp4)
    detail::throw_bad_slice("CodedTensor::slice: nvfp4 packed block scales cannot be row-sliced");
  CodedTensor out = *this;
  out.rows = n;
  if (!plain.empty()) out.plain = plain.slice(r0, n);
  if (codes == nullptr || n == 0) {
    out.codes = nullptr;
    out.scale = nullptr;
    out.group_scale = nullptr;
    out.lora_t = nullptr;
    return out;
  }
  if (format == linear::Format::bf16) {
    out.codes = static_cast<__nv_bfloat16*>(codes) + std::size_t(r0) * std::size_t(cols);
    return out;
  }
  if (format == linear::Format::int8) {
    out.codes = static_cast<std::int8_t*>(codes) + std::size_t(r0) * std::size_t(cols);
    out.scale = scale ? (scale + r0) : nullptr;
    return out;
  }
  if ((r0 % 8) != 0)
    detail::throw_bad_slice("CodedTensor::slice: int4/w4a8 row offset must be a multiple of 8");
  if (path == linear::Path::w4a8)
    out.codes = static_cast<std::int8_t*>(codes) + std::size_t(r0) * std::size_t(cols);
  else
    out.codes = static_cast<std::uint8_t*>(codes) + std::size_t(r0) * std::size_t(cols / 2);
  out.group_scale = group_scale ? (group_scale + r0) : nullptr;
  out.lora_t = (lora_t && rank > 0) ? (lora_t + std::size_t(r0) * std::size_t(rank)) : nullptr;
  return out;
}

void Linear::forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y, const LinearHooks& hooks) const {
  if (x.rows != y.rows || x.cols != in_features() || y.cols != out_features())
    throw std::invalid_argument("Linear::forward: shape mismatch");
  if (x.empty()) return;
  const int step = effective_chunk(x.rows, chunk_rows);
  for (int r0 = 0; r0 < x.rows; r0 += step) {
    auto tmp = c.scope();
    const int n = std::min(step, x.rows - r0);
    auto ws = c.alloc_ws(detail::coded_bytes_for(format, path, linear::Input::plain, n, x.cols, w));
    auto br_ws = has_branch() ? c.alloc_ws(lora::branch_scratch_bytes(branch, n, x.cols, linear::Input::plain, false))
                              : Workspace{};
    if (c.is_measuring()) continue;
    const auto x_chunk = x.slice(r0, n);
    auto y_chunk = y.slice(r0, n);
    if (c.tap.active()) c.tap.emit(hooks.tap_slot, x_chunk, r0, c.stream);
    const linear::Coded coded =
        linear::quantize(format, path, linear::Input::plain, x_chunk.data, n, x.cols, ws.data, c.stream, &w);
    linear::multiply(format, path, coded, w, y_chunk.data, c.stream);
    if (has_branch())
      lora::branch(branch, linear::Input::plain, x_chunk.data, n, x.cols, y_chunk.data, br_ws.data, c.stream);
    emit_post(hooks, r0, n, y_chunk, nullptr, x_chunk, linear::Input::plain, c.stream);
  }
}

void Linear::forward(Ctx& c, const AdaNorm& norm, Tensor<__nv_bfloat16> h, Tensor<__nv_bfloat16> y,
                     const LinearHooks& hooks) const {
  forward_slice(c, norm, h, 0, h.rows, y, hooks);
}

void Linear::forward_slice(Ctx& c, const AdaNorm& norm, Tensor<__nv_bfloat16> h, int r0_base, int total_n,
                           Tensor<__nv_bfloat16> y, const LinearHooks& hooks) const {
  if (r0_base < 0 || total_n < 0 || r0_base > h.rows || total_n > h.rows - r0_base || y.rows != total_n ||
      h.cols != in_features() || y.cols != out_features())
    throw std::invalid_argument("Linear::forward_slice: shape or range mismatch");
  if (total_n == 0 || h.cols == 0) return;
  const bool fuse_qnorm = norm.can_fuse_quant() && linear::is_quantized(format) && !has_branch() && !c.tap.active() &&
                          !(hooks.post && hooks.post_needs_input);
  const bool need_tmp = !fuse_qnorm || detail::needs_qnorm_tmp(format, path, w);
  const int step = effective_chunk(total_n, chunk_rows);
  for (int local = 0; local < total_n; local += step) {
    auto tmp = c.scope();
    const int n = std::min(step, total_n - local);
    const int r0 = r0_base + local;
    auto norm_tmp = need_tmp ? c.alloc<__nv_bfloat16>(n, h.cols) : Tensor<__nv_bfloat16>{};
    auto ws = c.alloc_ws(detail::coded_bytes_for(format, path, linear::Input::plain, n, h.cols, w));
    auto br_ws = has_branch() ? c.alloc_ws(lora::branch_scratch_bytes(branch, n, h.cols, linear::Input::plain, false))
                              : Workspace{};
    if (c.is_measuring()) continue;
    if (c.record_perf) {
      const char* reason = !linear::is_quantized(format) ? "bf16"
                           : !norm.can_fuse_quant()      ? "norm"
                           : c.tap.active()              ? "hessian_capture"
                           : has_branch()                ? "branch_lora"
                                                         : "post_input";
      perf::state().quant_norm.hit(fuse_qnorm, reason, !linear::is_quantized(format));
    }
    linear::Coded coded;
    if (fuse_qnorm) {
      coded = detail::run_quantize_norm(format, path, norm, h, r0, n, w, ws.data, norm_tmp.data, c.stream);
    } else {
      detail::ada_norm_chunk(c, norm, h, r0, n, norm_tmp);
      if (c.tap.active()) c.tap.emit(hooks.tap_slot, norm_tmp, r0, c.stream);
      coded = linear::quantize(format, path, linear::Input::plain, norm_tmp.data, n, h.cols, ws.data, c.stream, &w);
    }
    auto y_chunk = y.slice(local, n);
    linear::multiply(format, path, coded, w, y_chunk.data, c.stream);
    if (has_branch())
      lora::branch(branch, linear::Input::plain, norm_tmp.data, n, h.cols, y_chunk.data, br_ws.data, c.stream);
    emit_post(hooks, r0, n, y_chunk, nullptr,
              fuse_qnorm ? Tensor<const __nv_bfloat16>{} : Tensor<const __nv_bfloat16>(norm_tmp),
              linear::Input::plain, c.stream);
  }
}

void Linear::forward(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<const __nv_bfloat16> x,
                     Tensor<__nv_bfloat16> y, const LinearHooks& hooks) const {
  if (x.rows != y.rows || x.cols != in_features() || y.cols != out_features())
    throw std::invalid_argument("Linear::forward(RmsNorm): shape mismatch");
  if (x.empty()) return;
  const int step = effective_chunk(x.rows, chunk_rows);
  for (int r0 = 0; r0 < x.rows; r0 += step) {
    auto tmp = c.scope();
    const int n = std::min(step, x.rows - r0);
    auto norm_tmp = c.alloc<__nv_bfloat16>(n, x.cols);
    auto ws = c.alloc_ws(detail::coded_bytes_for(format, path, linear::Input::plain, n, x.cols, w));
    auto br_ws = has_branch() ? c.alloc_ws(lora::branch_scratch_bytes(branch, n, x.cols, linear::Input::plain, false))
                              : Workspace{};
    if (c.is_measuring()) continue;
    norm.forward(c, x.slice(r0, n), norm_tmp);
    if (c.tap.active()) c.tap.emit(hooks.tap_slot, norm_tmp, r0, c.stream);
    const linear::Coded coded =
        linear::quantize(format, path, linear::Input::plain, norm_tmp.data, n, x.cols, ws.data, c.stream, &w);
    auto y_chunk = y.slice(r0, n);
    linear::multiply(format, path, coded, w, y_chunk.data, c.stream);
    if (has_branch())
      lora::branch(branch, linear::Input::plain, norm_tmp.data, n, x.cols, y_chunk.data, br_ws.data, c.stream);
    emit_post(hooks, r0, n, y_chunk, nullptr, norm_tmp, linear::Input::plain, c.stream);
  }
}

void Linear::add_to(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> h, const LinearHooks& hooks) const {
  if (x.rows != h.rows || x.cols != in_features() || h.cols != out_features())
    throw std::invalid_argument("Linear::add_to: shape mismatch");
  if (x.empty()) return;
  const int step = effective_chunk(x.rows, chunk_rows);
  for (int r0 = 0; r0 < x.rows; r0 += step) {
    auto tmp = c.scope();
    const int n = std::min(step, x.rows - r0);
    auto y_tmp = c.alloc<__nv_bfloat16>(n, out_features());
    auto ws = c.alloc_ws(detail::coded_bytes_for(format, path, linear::Input::plain, n, x.cols, w));
    auto br_ws = has_branch() ? c.alloc_ws(lora::branch_scratch_bytes(branch, n, x.cols, linear::Input::plain, false))
                              : Workspace{};
    if (c.is_measuring()) continue;
    const auto x_chunk = x.slice(r0, n);
    if (c.tap.active()) c.tap.emit(hooks.tap_slot, x_chunk, r0, c.stream);
    const linear::Coded coded =
        linear::quantize(format, path, linear::Input::plain, x_chunk.data, n, x.cols, ws.data, c.stream, &w);
    linear::multiply(format, path, coded, w, y_tmp.data, c.stream);
    if (has_branch())
      lora::branch(branch, linear::Input::plain, x_chunk.data, n, x.cols, y_tmp.data, br_ws.data, c.stream);
    emit_post(hooks, r0, n, y_tmp, nullptr, x_chunk, linear::Input::plain, c.stream);
    add_inplace(c, h.slice(r0, n), y_tmp);
  }
}

void Linear::add_to(Ctx& c, Tensor<const __nv_bfloat16> x, const Gate& gate, const LinearHooks& hooks) const {
  if (x.cols != in_features() || gate.h.cols != out_features() || gate.begin < 0 || gate.begin > gate.h.rows ||
      x.rows > gate.h.rows - gate.begin)
    throw std::invalid_argument("Linear::add_to(Gate): shape or range mismatch");
  if (x.empty()) return;
  const bool fuse_gate = linear::is_quantized(format) && gate.is_ranged();
  const int step = effective_chunk(x.rows, chunk_rows);
  for (int r0 = 0; r0 < x.rows; r0 += step) {
    auto tmp = c.scope();
    const int n = std::min(step, x.rows - r0);
    auto ws = c.alloc_ws(detail::coded_bytes_for(format, path, linear::Input::plain, n, x.cols, w));
    auto bf16_y = fuse_gate ? Tensor<__nv_bfloat16>{} : c.alloc<__nv_bfloat16>(n, out_features());
    auto br_ws =
        has_branch() ? c.alloc_ws(lora::branch_scratch_bytes(branch, n, x.cols, linear::Input::plain, fuse_gate))
                     : Workspace{};
    if (c.is_measuring()) continue;
    const auto x_chunk = x.slice(r0, n);
    const Gate cg = gate.slice(r0, n);
    if (c.tap.active()) c.tap.emit(hooks.tap_slot, x_chunk, gate.begin + r0, c.stream);
    const linear::Coded coded =
        linear::quantize(format, path, linear::Input::plain, x_chunk.data, n, x.cols, ws.data, c.stream, &w);
    if (fuse_gate) {
      linear::multiply_gate(format, path, coded, w, cg.raw(), c.stream);
      if (has_branch())
        lora::branch_gate(branch, linear::Input::plain, x_chunk.data, n, x.cols, cg.raw(), br_ws.data, c.stream);
    } else {
      linear::multiply(format, path, coded, w, bf16_y.data, c.stream);
      if (has_branch())
        lora::branch(branch, linear::Input::plain, x_chunk.data, n, x.cols, bf16_y.data, br_ws.data, c.stream);
      add_gated(c, cg, bf16_y);
    }
    emit_post(hooks, gate.begin + r0, n, {}, &cg, x_chunk, linear::Input::plain, c.stream);
  }
}

CodedTensor Linear::quantize(Ctx& c, Tensor<const __nv_bfloat16> x, linear::Input input) const {
  const int cols = (input == linear::Input::swiglu) ? (x.cols / 2) : x.cols;
  if (input == linear::Input::swiglu && (x.cols % 2 != 0))
    throw std::invalid_argument("Linear::quantize: swiglu input cols must be even");
  auto ws = c.alloc_ws(detail::coded_bytes_for(format, path, input, x.rows, cols, w));
  const int grp = (w.group_size == 256 || w.group_size == 128 || w.group_size == 64) ? w.group_size : 64;
  CodedTensor ct = CodedTensor::at(format, path, ws.data, x.rows, cols, grp, w.rank, w.hadamard);
  ct.plain = x;
  ct.plain_kind = input;
  if (x.empty() || c.is_measuring()) {
    if (format == linear::Format::bf16 && input == linear::Input::plain)
      ct.codes = const_cast<__nv_bfloat16*>(x.data);
    return ct;
  }
  const linear::Coded raw = linear::quantize(format, path, input, x.data, x.rows, cols, ws.data, c.stream, &w);
  ct.codes = const_cast<void*>(raw.codes);
  ct.scale = const_cast<float*>(raw.scale);
  ct.group_scale = const_cast<__half*>(raw.group_scale);
  ct.lora_t = const_cast<__nv_bfloat16*>(raw.lora_t);
  ct.block_scale = const_cast<std::uint8_t*>(raw.block_scale);
  ct.scale_stride = raw.scale_stride;
  ct.rank = raw.rank;
  ct.group_size = raw.group_size;
  ct.hadamard = raw.hadamard;
  return ct;
}

void Linear::forward_coded(Ctx& c, const CodedTensor& x, Tensor<__nv_bfloat16> y) const {
  if (x.rows != y.rows || x.cols != in_features() || y.cols != out_features())
    throw std::invalid_argument("Linear::forward_coded: shape mismatch");
  if (x.rows <= 0) return;
  auto tmp = c.scope();
  auto br_ws =
      has_branch() ? c.alloc_ws(lora::branch_scratch_bytes(branch, x.rows, x.cols, x.plain_kind, false)) : Workspace{};
  if (c.is_measuring()) return;
  linear::multiply(format, path, x.view(), w, y.data, c.stream);
  if (has_branch()) {
    if (!x.plain.has_data())
      throw std::invalid_argument("Linear::forward_coded: branch LoRA requires CodedTensor::plain");
    lora::branch(branch, x.plain_kind, x.plain.data, x.rows, x.cols, y.data, br_ws.data, c.stream);
  }
}

void Linear::add_coded_to(Ctx& c, const CodedTensor& x, const Gate& gate) const {
  if (x.cols != in_features() || gate.h.cols != out_features() || gate.begin < 0 || gate.begin > gate.h.rows ||
      x.rows > gate.h.rows - gate.begin)
    throw std::invalid_argument("Linear::add_coded_to: shape or range mismatch");
  if (x.rows <= 0) return;
  const bool fuse_gate = linear::is_quantized(format) && gate.is_ranged();
  auto tmp = c.scope();
  auto bf16_y = fuse_gate ? Tensor<__nv_bfloat16>{} : c.alloc<__nv_bfloat16>(x.rows, out_features());
  auto br_ws = has_branch()
                   ? c.alloc_ws(lora::branch_scratch_bytes(branch, x.rows, x.cols, x.plain_kind, fuse_gate))
                   : Workspace{};
  if (c.is_measuring()) return;
  if (fuse_gate) {
    linear::multiply_gate(format, path, x.view(), w, gate.raw(), c.stream);
    if (has_branch()) {
      if (!x.plain.has_data())
        throw std::invalid_argument("Linear::add_coded_to: branch LoRA requires CodedTensor::plain");
      lora::branch_gate(branch, x.plain_kind, x.plain.data, x.rows, x.cols, gate.raw(), br_ws.data, c.stream);
    }
  } else {
    linear::multiply(format, path, x.view(), w, bf16_y.data, c.stream);
    if (has_branch()) {
      if (!x.plain.has_data())
        throw std::invalid_argument("Linear::add_coded_to: branch LoRA requires CodedTensor::plain");
      lora::branch(branch, x.plain_kind, x.plain.data, x.rows, x.cols, bf16_y.data, br_ws.data, c.stream);
    }
    add_gated(c, gate, bf16_y);
  }
}

}
