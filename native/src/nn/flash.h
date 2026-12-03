#pragma once

#include "kernels/flash/flash.h"
#include "nn/ctx.h"
#include "nn/tensor.h"

#include <cstddef>

namespace h3::nn {

inline flash::Args packed_qkv(Tensor<__nv_bfloat16> qkv, Tensor<__nv_bfloat16> out,
                              int q_heads, int kv_heads, int head_dim,
                              const float2* rope = nullptr, int rope_pairs = -1) noexcept {
  flash::Args a{};
  const int stride = (q_heads + 2 * kv_heads) * head_dim;
  a.q = qkv.data;
  a.k = qkv.data ? qkv.data + std::size_t(q_heads) * std::size_t(head_dim) : nullptr;
  a.v = qkv.data ? qkv.data + std::size_t(q_heads + kv_heads) * std::size_t(head_dim) : nullptr;
  a.row_stride = stride;
  a.head_stride = head_dim;
  a.rows = qkv.rows;
  a.q_heads = q_heads;
  a.kv_heads = kv_heads;
  a.head_dim = head_dim;
  a.rope = rope;
  a.rope_pairs = (rope && rope_pairs < 0) ? (head_dim / 2) : (rope ? rope_pairs : 0);
  a.mask = flash::Mask::full;
  a.out = out.data;
  return a;
}

inline flash::Args interleaved_qkv(Tensor<__nv_bfloat16> qkv, Tensor<__nv_bfloat16> out,
                                   int heads, int head_dim,
                                   const float2* rope = nullptr, int rope_pairs = -1) noexcept {
  flash::Args a{};
  a.q = qkv.data;
  a.k = qkv.data ? qkv.data + head_dim : nullptr;
  a.v = qkv.data ? qkv.data + 2 * head_dim : nullptr;
  a.row_stride = heads * 3 * head_dim;
  a.head_stride = 3 * head_dim;
  a.rows = qkv.rows;
  a.q_heads = heads;
  a.kv_heads = heads;
  a.head_dim = head_dim;
  a.rope = rope;
  a.rope_pairs = (rope && rope_pairs < 0) ? (head_dim / 2) : (rope ? rope_pairs : 0);
  a.mask = flash::Mask::full;
  a.out = out.data;
  return a;
}

inline void attend(Ctx& c, const flash::Args& args) {
  if (!c.is_measuring()) flash::attend(args, c.stream);
}

}
