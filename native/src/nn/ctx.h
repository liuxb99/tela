#pragma once

#include "core/bump.h"
#include "nn/tensor.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>

namespace h3::nn {

struct Gate;

namespace detail {
[[noreturn]] void throw_bad_scope(std::size_t off, std::size_t cur);
}

struct Tap {
  using Fn = void (*)(void* ctx, int slot, const __nv_bfloat16* x, int rows, int row_begin,
                      cudaStream_t stream);
  Fn fn = nullptr;
  void* ctx = nullptr;
  int slot_base = 0;

  constexpr bool active() const noexcept { return fn != nullptr; }
  constexpr Tap shift(int delta) const noexcept { return {fn, ctx, slot_base + delta}; }
  void emit(int slot_offset, Tensor<const __nv_bfloat16> x, int row_begin,
            cudaStream_t stream) const {
    if (fn) fn(ctx, slot_base + slot_offset, x.data, x.rows, row_begin, stream);
  }
};

using PostChunkFn = void (*)(void* ctx, int row_begin, Tensor<__nv_bfloat16> out_chunk,
                             const Gate* gate, Tensor<const __nv_bfloat16> in_chunk,
                             linear::Input in_kind, cudaStream_t stream);

struct Workspace {
  void* data = nullptr;
  std::size_t bytes = 0;
};

struct Ctx {
  Bump scratch{};
  std::size_t peak_bytes = 0;
  cudaStream_t stream = nullptr;
  Tap tap{};
  bool record_perf = false;

  Ctx() = default;
  Ctx(Bump b, std::size_t peak, cudaStream_t s, Tap t, bool perf) noexcept
      : scratch(b), peak_bytes(peak), stream(s), tap(t), record_perf(perf) {}
  Ctx(const Ctx&) = delete;
  Ctx& operator=(const Ctx&) = delete;
  Ctx(Ctx&&) noexcept = default;
  Ctx& operator=(Ctx&&) noexcept = default;

  static Ctx measure() noexcept { return {Bump::measure(), 0, nullptr, {}, false}; }
  static Ctx over(void* mem, std::size_t bytes, cudaStream_t s, Tap t = {}, bool perf = false) {
    return {Bump::over(mem, bytes), 0, s, t, perf};
  }

  constexpr bool is_measuring() const noexcept { return scratch.base == nullptr; }

  template <class T>
  Tensor<T> alloc(int rows, int cols, std::size_t align = 256) {
    if (rows <= 0 || cols <= 0) return {};
    T* ptr = scratch.alloc<T>(std::size_t(rows) * std::size_t(cols), align);
    if (scratch.offset > peak_bytes) peak_bytes = scratch.offset;
    return {ptr, rows, cols};
  }

  Workspace alloc_ws(std::size_t bytes, std::size_t align = 256) {
    if (bytes == 0) return {};
    void* ptr = scratch.alloc<std::byte>(bytes, align);
    if (scratch.offset > peak_bytes) peak_bytes = scratch.offset;
    return {ptr, bytes};
  }

  struct Scope {
    Ctx* ctx = nullptr;
    std::size_t saved = 0;

    Scope() = default;
    Scope(Ctx* c, std::size_t off) noexcept : ctx(c), saved(off) {}
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    Scope(Scope&& o) noexcept : ctx(o.ctx), saved(o.saved) { o.ctx = nullptr; }
    Scope& operator=(Scope&& o) noexcept {
      if (this != &o) {
        if (ctx && saved <= ctx->scratch.offset) ctx->rewind_to(saved);
        ctx = o.ctx;
        saved = o.saved;
        o.ctx = nullptr;
      }
      return *this;
    }
    void rewind() {
      if (ctx) {
        Ctx* c = ctx;
        ctx = nullptr;
        c->rewind_to(saved);
      }
    }
    ~Scope() noexcept {
      if (ctx) {
        if (saved <= ctx->scratch.offset) ctx->rewind_to(saved);
        ctx = nullptr;
      }
    }
  };

  [[nodiscard]] Scope scope() noexcept { return {this, scratch.offset}; }
  void rewind_to(std::size_t off) {
    if (off > scratch.offset) [[unlikely]] detail::throw_bad_scope(off, scratch.offset);
    if (scratch.offset > peak_bytes) peak_bytes = scratch.offset;
    scratch.offset = off;
  }
  std::size_t total_bytes(std::size_t align = 256) const noexcept {
    const std::size_t hi = scratch.offset > peak_bytes ? scratch.offset : peak_bytes;
    return round_up(hi, align);
  }
};

}
