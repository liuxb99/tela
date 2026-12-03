#include "nn/mlp.h"

#include "core/perf.h"
#include "kernels/norm/norm.h"
#include "lora/lora.h"

#include <algorithm>
#include <stdexcept>

namespace h3::nn {
namespace {

enum class NormMode : std::uint8_t { none, rms, ada };
enum class OutMode : std::uint8_t { write_y, add_h, add_gate };

int next_chunk_rows(int r0, int end_row, int base_chunk, int fused_step, const MlpHooks& hooks) noexcept {
  const int rem = end_row - r0;
  if (!hooks.post_fc1_pre_act || hooks.post_end <= hooks.post_begin) return std::min(fused_step, rem);
  if (r0 >= hooks.post_end) return std::min(fused_step, rem);
  if (r0 < hooks.post_begin) {
    if (r0 + fused_step <= hooks.post_begin) return std::min(fused_step, rem);
    return std::min({fused_step, hooks.post_begin - r0, rem});
  }
  return std::min({base_chunk, hooks.post_end - r0, rem});
}

void emit_mlp_post(PostChunkFn fn, void* post_ctx, int post_begin, int post_end, int r0, int n,
                   Tensor<__nv_bfloat16> out_chunk, const Gate* chunk_gate, Tensor<const __nv_bfloat16> in_chunk,
                   linear::Input in_kind, cudaStream_t stream) {
  if (!fn) return;
  const int lo = std::max(post_begin, r0);
  const int hi = std::min(post_end, r0 + n);
  if (hi <= lo) return;
  const int off = lo - r0;
  const int len = hi - lo;
  const Tensor<__nv_bfloat16> clipped_out = out_chunk.empty() ? Tensor<__nv_bfloat16>{} : out_chunk.slice(off, len);
  const Tensor<const __nv_bfloat16> clipped_in =
      in_chunk.empty() ? Tensor<const __nv_bfloat16>{} : in_chunk.slice(off, len);
  if (chunk_gate) {
    const Gate g = chunk_gate->slice(off, len);
    fn(post_ctx, lo, clipped_out, &g, clipped_in, in_kind, stream);
  } else {
    fn(post_ctx, lo, clipped_out, nullptr, clipped_in, in_kind, stream);
  }
}

void run_activation_inplace(Activation act, Tensor<__nv_bfloat16> buf, cudaStream_t stream) {
  if (act == Activation::gelu_tanh) norm::gelu_tanh(buf.data, buf.numel(), stream);
  else if (act == Activation::gelu_exact) norm::gelu_exact(buf.data, buf.numel(), stream);
  else if (act == Activation::silu) norm::silu(buf.data, buf.numel(), stream);
}

void run_mlp_impl(const Mlp& mlp, Ctx& c, NormMode norm_mode, const RmsNorm<__nv_bfloat16>* rms_norm,
                  const AdaNorm* ada_norm, Tensor<const __nv_bfloat16> x_in, Tensor<__nv_bfloat16> h_mut,
                  OutMode out_mode, Tensor<__nv_bfloat16> y_out, const Gate* gate_out, const MlpHooks& hooks) {
  const Linear& fc1 = mlp.fc1;
  const Linear& fc2 = mlp.fc2;
  const int in_cols = (norm_mode == NormMode::none) ? x_in.cols : h_mut.cols;
  const int r0_base = (out_mode == OutMode::add_gate) ? gate_out->begin : 0;
  const int total_rows =
      (norm_mode == NormMode::none) ? x_in.rows : (out_mode == OutMode::add_gate ? (h_mut.rows - r0_base) : h_mut.rows);

  if (in_cols != fc1.in_features()) throw std::invalid_argument("Mlp: input cols != fc1.in_features()");
  if (mlp.act == Activation::swiglu) {
    if (fc1.out_features() != 2 * fc2.in_features())
      throw std::invalid_argument("Mlp(swiglu): fc1.out_features() must equal 2 * fc2.in_features()");
  } else if (fc1.out_features() != fc2.in_features()) {
    throw std::invalid_argument("Mlp: fc1.out_features() must equal fc2.in_features()");
  }
  if (out_mode == OutMode::write_y && (y_out.rows != total_rows || y_out.cols != fc2.out_features()))
    throw std::invalid_argument("Mlp::forward: output shape mismatch");
  if (out_mode == OutMode::add_h && h_mut.cols != fc2.out_features())
    throw std::invalid_argument("Mlp::add_to(RmsNorm): hidden cols != fc2.out_features()");
  if (out_mode == OutMode::add_gate &&
      (gate_out->h.cols != fc2.out_features() || gate_out->begin < 0 || gate_out->begin > gate_out->h.rows))
    throw std::invalid_argument("Mlp::add_to(Gate): shape or range mismatch");
  if (total_rows <= 0 || in_cols <= 0) return;

  const bool swiglu_shape_ok =
      mlp.act == Activation::swiglu && linear::is_quantized(fc1.format) && fc1.format == fc2.format &&
      fc1.path == fc2.path && fc1.out_features() == 2 * fc2.in_features() && (fc2.in_features() % 128 == 0);
  const bool swiglu_ok = swiglu_shape_ok && !fc1.has_branch();

  const bool sq_128 = fc1.path != linear::Path::w4a8 && fc2.w.group_size == 128 && fc2.w.rank == 64 &&
                      (fc1.w.rank == 0 || fc1.w.rank == 64);
  const bool sq_256 = fc2.w.group_size == 256 && fc2.w.rank == 32 && (fc1.w.rank == 0 || fc1.w.rank == 32) &&
                      (fc2.w.cols % 256 == 0) && (fc1.w.cols % 256 == 0);
  const bool sq_capable = swiglu_ok && fc1.format == linear::Format::int4 && fc1.w.group_size == fc2.w.group_size &&
                          fc2.w.lora_down != nullptr && fc1.w.bias == nullptr && (sq_128 || sq_256);

  const int base_chunk = (mlp.chunk_rows > 0 && mlp.chunk_rows < total_rows) ? mlp.chunk_rows : total_rows;
  const int fused_step = (swiglu_ok && mlp.fused_chunk_rows > 0) ? std::min(mlp.fused_chunk_rows, total_rows) : base_chunk;

  const bool fuse_qnorm = norm_mode == NormMode::ada && ada_norm->can_fuse_quant() &&
                          linear::is_quantized(fc1.format) && !fc1.has_branch() && !c.tap.active();
  const bool need_norm_tmp = (norm_mode == NormMode::rms) ||
                             (norm_mode == NormMode::ada &&
                              (!fuse_qnorm || detail::needs_qnorm_tmp(fc1.format, fc1.path, fc1.w)));
  const bool fuse_fc2_gate =
      (out_mode == OutMode::add_gate) && linear::is_quantized(fc2.format) && gate_out->is_ranged();

  const int end_row = r0_base + total_rows;
  for (int r0 = r0_base; r0 < end_row;) {
    const int n = next_chunk_rows(r0, end_row, base_chunk, fused_step, hooks);
    const int local = r0 - r0_base;
    auto tmp = c.scope();

    const bool chunk_post_fc1 = hooks.post_fc1_pre_act != nullptr && r0 < hooks.post_end && (r0 + n) > hooks.post_begin;
    const bool chunk_post_fc2 = hooks.post_fc2 != nullptr && r0 < hooks.post_end && (r0 + n) > hooks.post_begin;
    const bool use_fused_swiglu = swiglu_ok && !chunk_post_fc1;
    const bool use_fused_sq = use_fused_swiglu && sq_capable && !fc2.has_branch() && !chunk_post_fc2 && !c.tap.active();
    const bool need_sw_strip =
        mlp.act == Activation::swiglu && !use_fused_swiglu &&
        (c.tap.active() || fc2.format == linear::Format::int4 ||
         (fc2.format == linear::Format::nvfp4 && (fc2.has_branch() || chunk_post_fc2)));
    const linear::Input fc2_in_kind =
        (mlp.act == Activation::swiglu && !use_fused_swiglu && !need_sw_strip) ? linear::Input::swiglu
                                                                               : linear::Input::plain;

    auto norm_tmp = need_norm_tmp ? c.alloc<__nv_bfloat16>(n, in_cols) : Tensor<__nv_bfloat16>{};
    auto fc1_ws = c.alloc_ws(detail::coded_bytes_for(fc1.format, fc1.path, linear::Input::plain, n, in_cols, fc1.w));
    auto fc1_br_ws = fc1.has_branch()
                         ? c.alloc_ws(lora::branch_scratch_bytes(fc1.branch, n, in_cols, linear::Input::plain, false))
                         : Workspace{};

    Tensor<__nv_bfloat16> fc1_out{};
    Tensor<__nv_bfloat16> act_buf{};
    Workspace sq_f32_ws{};
    Workspace fc2_ws{};

    if (use_fused_sq) {
      const std::size_t sq_floats =
          sq_128 ? (std::size_t(n) * std::size_t(fc2.w.rank))
                 : (std::size_t(fc2.in_features() / 256) * std::size_t(n) * std::size_t(fc2.w.rank));
      sq_f32_ws = c.alloc_ws(sq_floats * sizeof(float));
      fc2_ws = c.alloc_ws(detail::coded_bytes_for(fc2.format, fc2.path, linear::Input::plain, n, fc2.in_features(), fc2.w));
    } else if (use_fused_swiglu) {
      act_buf = c.alloc<__nv_bfloat16>(n, fc2.in_features());
      fc2_ws = c.alloc_ws(detail::coded_bytes_for(fc2.format, fc2.path, linear::Input::plain, n, fc2.in_features(), fc2.w));
    } else if (mlp.act == Activation::swiglu) {
      fc1_out = c.alloc<__nv_bfloat16>(n, fc1.out_features());
      if (need_sw_strip) act_buf = c.alloc<__nv_bfloat16>(n, fc2.in_features());
      fc2_ws = c.alloc_ws(detail::coded_bytes_for(fc2.format, fc2.path, fc2_in_kind, n, fc2.in_features(), fc2.w));
    } else {
      fc1_out = c.alloc<__nv_bfloat16>(n, fc1.out_features());
      fc2_ws = c.alloc_ws(detail::coded_bytes_for(fc2.format, fc2.path, linear::Input::plain, n, fc2.in_features(), fc2.w));
    }

    auto fc2_y_tmp = (out_mode == OutMode::add_h || (out_mode == OutMode::add_gate && !fuse_fc2_gate))
                         ? c.alloc<__nv_bfloat16>(n, fc2.out_features())
                         : Tensor<__nv_bfloat16>{};
    auto fc2_br_ws =
        fc2.has_branch()
            ? c.alloc_ws(lora::branch_scratch_bytes(fc2.branch, n, fc2.in_features(), fc2_in_kind, fuse_fc2_gate))
            : Workspace{};

    r0 += n;
    if (c.is_measuring()) continue;
    const int chunk_r0 = r0 - n;

    linear::Coded fc1_in{};
    Tensor<const __nv_bfloat16> fc1_plain{};
    if (norm_mode == NormMode::none) {
      fc1_plain = x_in.slice(local, n);
      if (c.tap.active()) c.tap.emit(hooks.tap_fc1_slot, fc1_plain, chunk_r0, c.stream);
      fc1_in = linear::quantize(fc1.format, fc1.path, linear::Input::plain, fc1_plain.data, n, in_cols, fc1_ws.data,
                                c.stream, &fc1.w);
    } else if (norm_mode == NormMode::rms) {
      rms_norm->forward(c, Tensor<const __nv_bfloat16>(h_mut).slice(chunk_r0, n), norm_tmp);
      fc1_plain = norm_tmp;
      if (c.tap.active()) c.tap.emit(hooks.tap_fc1_slot, fc1_plain, chunk_r0, c.stream);
      fc1_in = linear::quantize(fc1.format, fc1.path, linear::Input::plain, fc1_plain.data, n, in_cols, fc1_ws.data,
                                c.stream, &fc1.w);
    } else {
      if (c.record_perf) {
        const char* qn_reason = !linear::is_quantized(fc1.format) ? "bf16"
                                : !ada_norm->can_fuse_quant()     ? "norm"
                                : c.tap.active()                  ? "hessian_capture"
                                                                  : "branch_lora";
        perf::state().quant_norm.hit(fuse_qnorm, qn_reason, !linear::is_quantized(fc1.format));
      }
      if (fuse_qnorm) {
        fc1_in = detail::run_quantize_norm(fc1.format, fc1.path, *ada_norm, h_mut, chunk_r0, n, fc1.w, fc1_ws.data,
                                           norm_tmp.data, c.stream);
      } else {
        detail::ada_norm_chunk(c, *ada_norm, h_mut, chunk_r0, n, norm_tmp);
        fc1_plain = norm_tmp;
        if (c.tap.active()) c.tap.emit(hooks.tap_fc1_slot, fc1_plain, chunk_r0, c.stream);
        fc1_in = linear::quantize(fc1.format, fc1.path, linear::Input::plain, fc1_plain.data, n, in_cols, fc1_ws.data,
                                  c.stream, &fc1.w);
      }
    }

    linear::Coded fc2_in{};
    Tensor<const __nv_bfloat16> fc2_plain{};
    if (use_fused_sq) {
      if (c.record_perf) perf::state().swiglu_quant.hit(true);
      fc2_in = (fc1.path == linear::Path::w4a8)
                   ? linear::w4a8::multiply_swiglu_quantize(fc1_in, fc1.w, fc2.w, fc2_ws.data, sq_f32_ws.data, c.stream)
                   : linear::int4::multiply_swiglu_quantize(fc1_in, fc1.w, fc2.w, fc2_ws.data, sq_f32_ws.data, c.stream);
    } else if (use_fused_swiglu) {
      if (c.record_perf) {
        const char* sq_reason = c.tap.active()                       ? "hessian_capture"
                                : fc2.has_branch()                   ? "branch_lora"
                                : chunk_post_fc2                     ? "ref_lora"
                                : (fc1.format != linear::Format::int4) ? "mode"
                                                                     : "group_rank";
        const bool is_warn = (fc1.format == linear::Format::int4) && !c.tap.active() && !fc2.has_branch() &&
                             !chunk_post_fc2;
        perf::state().swiglu_quant.hit(false, sq_reason, is_warn);
      }
      linear::multiply_swiglu(fc1.format, fc1.path, fc1_in, fc1.w, act_buf.data, c.stream);
      if (c.tap.active()) c.tap.emit(hooks.tap_fc1_slot + 1, act_buf, chunk_r0, c.stream);
      fc2_in = linear::quantize(fc2.format, fc2.path, linear::Input::plain, act_buf.data, n, fc2.in_features(),
                                fc2_ws.data, c.stream, &fc2.w);
      fc2_plain = act_buf;
    } else if (mlp.act == Activation::swiglu) {
      if (c.record_perf) {
        const char* sq_reason = !linear::is_quantized(fc1.format) ? "bf16"
                                : !swiglu_shape_ok                ? "shape"
                                : fc1.has_branch()                ? "branch_lora"
                                                                  : "ref_lora";
        perf::state().swiglu_quant.hit(false, sq_reason, !fc1.has_branch() && !chunk_post_fc1);
      }
      linear::multiply(fc1.format, fc1.path, fc1_in, fc1.w, fc1_out.data, c.stream);
      if (fc1.has_branch())
        lora::branch(fc1.branch, linear::Input::plain, fc1_plain.data, n, in_cols, fc1_out.data, fc1_br_ws.data,
                     c.stream);
      if (chunk_post_fc1)
        emit_mlp_post(hooks.post_fc1_pre_act, hooks.post_ctx, hooks.post_begin, hooks.post_end, chunk_r0, n, fc1_out,
                      nullptr, fc1_plain, linear::Input::plain, c.stream);
      if (need_sw_strip) {
        lora::swiglu_strip(fc1_out.data, 0, n, fc2.in_features(), act_buf.data, c.stream);
        if (c.tap.active()) c.tap.emit(hooks.tap_fc1_slot + 1, act_buf, chunk_r0, c.stream);
        fc2_in = linear::quantize(fc2.format, fc2.path, linear::Input::plain, act_buf.data, n, fc2.in_features(),
                                  fc2_ws.data, c.stream, &fc2.w);
        fc2_plain = act_buf;
      } else {
        fc2_in = linear::quantize(fc2.format, fc2.path, linear::Input::swiglu, fc1_out.data, n, fc2.in_features(),
                                  fc2_ws.data, c.stream, &fc2.w);
        fc2_plain = fc1_out;
      }
    } else {
      linear::multiply(fc1.format, fc1.path, fc1_in, fc1.w, fc1_out.data, c.stream);
      if (fc1.has_branch())
        lora::branch(fc1.branch, linear::Input::plain, fc1_plain.data, n, in_cols, fc1_out.data, fc1_br_ws.data,
                     c.stream);
      if (chunk_post_fc1)
        emit_mlp_post(hooks.post_fc1_pre_act, hooks.post_ctx, hooks.post_begin, hooks.post_end, chunk_r0, n, fc1_out,
                      nullptr, fc1_plain, linear::Input::plain, c.stream);
      run_activation_inplace(mlp.act, fc1_out, c.stream);
      if (c.tap.active()) c.tap.emit(hooks.tap_fc1_slot + 1, fc1_out, chunk_r0, c.stream);
      fc2_in = linear::quantize(fc2.format, fc2.path, linear::Input::plain, fc1_out.data, n, fc2.in_features(),
                                fc2_ws.data, c.stream, &fc2.w);
      fc2_plain = fc1_out;
    }

    if (out_mode == OutMode::write_y) {
      auto y_chunk = y_out.slice(local, n);
      linear::multiply(fc2.format, fc2.path, fc2_in, fc2.w, y_chunk.data, c.stream);
      if (fc2.has_branch())
        lora::branch(fc2.branch, fc2_in_kind, fc2_plain.data, n, fc2.in_features(), y_chunk.data, fc2_br_ws.data,
                     c.stream);
      if (chunk_post_fc2)
        emit_mlp_post(hooks.post_fc2, hooks.post_ctx, hooks.post_begin, hooks.post_end, chunk_r0, n, y_chunk, nullptr,
                      fc2_plain, fc2_in_kind, c.stream);
    } else if (out_mode == OutMode::add_h) {
      linear::multiply(fc2.format, fc2.path, fc2_in, fc2.w, fc2_y_tmp.data, c.stream);
      if (fc2.has_branch())
        lora::branch(fc2.branch, fc2_in_kind, fc2_plain.data, n, fc2.in_features(), fc2_y_tmp.data, fc2_br_ws.data,
                     c.stream);
      if (chunk_post_fc2)
        emit_mlp_post(hooks.post_fc2, hooks.post_ctx, hooks.post_begin, hooks.post_end, chunk_r0, n, fc2_y_tmp, nullptr,
                      fc2_plain, fc2_in_kind, c.stream);
      add_inplace(c, h_mut.slice(chunk_r0, n), fc2_y_tmp);
    } else {
      const Gate cg = gate_out->slice(local, n);
      if (fuse_fc2_gate) {
        linear::multiply_gate(fc2.format, fc2.path, fc2_in, fc2.w, cg.raw(), c.stream);
        if (fc2.has_branch())
          lora::branch_gate(fc2.branch, fc2_in_kind, fc2_plain.data, n, fc2.in_features(), cg.raw(), fc2_br_ws.data,
                            c.stream);
      } else {
        linear::multiply(fc2.format, fc2.path, fc2_in, fc2.w, fc2_y_tmp.data, c.stream);
        if (fc2.has_branch())
          lora::branch(fc2.branch, fc2_in_kind, fc2_plain.data, n, fc2.in_features(), fc2_y_tmp.data, fc2_br_ws.data,
                       c.stream);
        add_gated(c, cg, fc2_y_tmp);
      }
      if (chunk_post_fc2)
        emit_mlp_post(hooks.post_fc2, hooks.post_ctx, hooks.post_begin, hooks.post_end, chunk_r0, n, {}, &cg, fc2_plain,
                      fc2_in_kind, c.stream);
    }
  }
}

}

void Mlp::forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y, const MlpHooks& hooks) const {
  run_mlp_impl(*this, c, NormMode::none, nullptr, nullptr, x, {}, OutMode::write_y, y, nullptr, hooks);
}

void Mlp::forward(Ctx& c, const AdaNorm& norm, Tensor<__nv_bfloat16> h, Tensor<__nv_bfloat16> y,
                  const MlpHooks& hooks) const {
  run_mlp_impl(*this, c, NormMode::ada, nullptr, &norm, {}, h, OutMode::write_y, y, nullptr, hooks);
}

void Mlp::add_to(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<__nv_bfloat16> h, const MlpHooks& hooks) const {
  run_mlp_impl(*this, c, NormMode::rms, &norm, nullptr, {}, h, OutMode::add_h, {}, nullptr, hooks);
}

void Mlp::add_to(Ctx& c, const AdaNorm& norm, const Gate& gate, const MlpHooks& hooks) const {
  run_mlp_impl(*this, c, NormMode::ada, nullptr, &norm, {}, gate.h, OutMode::add_gate, {}, &gate, hooks);
}

}
