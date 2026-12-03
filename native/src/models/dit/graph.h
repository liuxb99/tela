#pragma once

#include "core/check.h"
#include "core/perf.h"
#include "models/dit/model.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <utility>
#include <variant>
#include <vector>

namespace h3::model {

inline constexpr std::size_t k_max_graph_entries = 4;
inline constexpr std::size_t k_max_warm_shapes = 16;
inline constexpr int k_auto_max_tokens = 16384;

enum class GraphReplay : std::uint8_t { hit, captured, fallback };

struct GraphCaptureResult {
  GraphReplay status = GraphReplay::fallback;
  const char* error = nullptr;
};

namespace detail {

bool is_capture_exception(const std::exception& e) noexcept;

struct CaptureGuard {
  cudaStream_t stream = nullptr;
  bool active = false;

  explicit CaptureGuard(cudaStream_t s) noexcept : stream(s), active(true) {}
  ~CaptureGuard() noexcept {
    if (!active) return;
    cudaGraph_t discarded = nullptr;
    (void)cudaStreamEndCapture(stream, &discarded);
    if (discarded) cudaGraphDestroy(discarded);
    (void)cudaGetLastError();
  }
  CaptureGuard(const CaptureGuard&) = delete;
  CaptureGuard& operator=(const CaptureGuard&) = delete;
  void disarm() noexcept { active = false; }
};

struct GraphHandle {
  cudaGraph_t graph = nullptr;
  GraphHandle() = default;
  ~GraphHandle() noexcept {
    if (graph) cudaGraphDestroy(graph);
  }
  GraphHandle(const GraphHandle&) = delete;
  GraphHandle& operator=(const GraphHandle&) = delete;
};

}

template <class Key, class Payload = std::monostate>
struct GraphCacheEntry {
  Key key{};
  cudaGraphExec_t exec = nullptr;
  Payload payload{};
  std::uint64_t last_use = 0;
};

template <class Key, class Payload = std::monostate, std::size_t MaxEntries = k_max_graph_entries>
struct GraphCache {
  std::vector<GraphCacheEntry<Key, Payload>> entries;
  std::uint64_t clock = 0;

  GraphCache() = default;
  ~GraphCache() noexcept { clear(); }
  GraphCache(const GraphCache&) = delete;
  GraphCache& operator=(const GraphCache&) = delete;

  bool contains(const Key& key) const {
    return std::any_of(entries.begin(), entries.end(), [&](const auto& e) { return e.key == key; });
  }

  GraphCacheEntry<Key, Payload>* find(const Key& key) {
    for (auto& entry : entries) {
      if (entry.key == key) {
        entry.last_use = ++clock;
        return &entry;
      }
    }
    return nullptr;
  }

  GraphCacheEntry<Key, Payload>& insert(const Key& key, cudaGraphExec_t exec, Payload payload = {}) {
    if (entries.size() >= MaxEntries) {
      auto victim = std::min_element(entries.begin(), entries.end(),
                                     [](const auto& a, const auto& b) { return a.last_use < b.last_use; });
      if (victim->exec) cudaGraphExecDestroy(victim->exec);
      entries.erase(victim);
    }
    entries.push_back(GraphCacheEntry<Key, Payload>{key, exec, std::move(payload), ++clock});
    return entries.back();
  }

  template <class Pred>
  void evict_if(Pred&& pred) noexcept {
    for (auto it = entries.begin(); it != entries.end();) {
      if (pred(*it)) {
        if (it->exec) cudaGraphExecDestroy(it->exec);
        it = entries.erase(it);
      } else {
        ++it;
      }
    }
  }

  void clear() noexcept {
    for (auto& entry : entries) {
      if (entry.exec) {
        cudaGraphExecDestroy(entry.exec);
        entry.exec = nullptr;
      }
    }
    entries.clear();
  }
};

template <class Key, class Payload, std::size_t MaxEntries, class RunFn, class MakePayloadFn>
GraphCaptureResult capture_or_replay(GraphCache<Key, Payload, MaxEntries>& cache, const Key& key,
                                     cudaStream_t stream, RunFn&& run_capture, MakePayloadFn&& make_payload,
                                     GraphCacheEntry<Key, Payload>** out_entry = nullptr) {
  if (auto* hit = cache.find(key)) {
    CUDA_CHECK(cudaGraphLaunch(hit->exec, stream));
    if (out_entry) *out_entry = hit;
    return {GraphReplay::hit, nullptr};
  }
  const cudaError_t begin_err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
  if (begin_err != cudaSuccess) return {GraphReplay::fallback, cudaGetErrorName(begin_err)};

  detail::GraphHandle captured;
  cudaError_t end_err = cudaSuccess;
  {
    detail::CaptureGuard cap_guard(stream);
    try {
      run_capture();
    } catch (const std::exception& e) {
      cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
      (void)cudaStreamGetCaptureInfo(stream, &cap_status, nullptr);
      if (cap_status != cudaStreamCaptureStatusInvalidated && !detail::is_capture_exception(e)) throw;
      cap_guard.disarm();
      cudaGraph_t discarded = nullptr;
      end_err = cudaStreamEndCapture(stream, &discarded);
      if (discarded) cudaGraphDestroy(discarded);
      return {GraphReplay::fallback, end_err != cudaSuccess ? cudaGetErrorName(end_err) : "capture_error"};
    }
    cap_guard.disarm();
    end_err = cudaStreamEndCapture(stream, &captured.graph);
  }
  if (end_err != cudaSuccess || captured.graph == nullptr) return {GraphReplay::fallback, cudaGetErrorName(end_err)};

  cudaGraphExec_t exec = nullptr;
  const cudaError_t inst_err = cudaGraphInstantiate(&exec, captured.graph, 0);
  if (inst_err != cudaSuccess || exec == nullptr) return {GraphReplay::fallback, cudaGetErrorName(inst_err)};

  auto& inserted = cache.insert(key, exec, make_payload());
  CUDA_CHECK(cudaGraphLaunch(exec, stream));
  if (out_entry) *out_entry = &inserted;
  return {GraphReplay::captured, nullptr};
}

template <class Key, class Payload, std::size_t MaxEntries, class RunFn>
GraphCaptureResult capture_or_replay(GraphCache<Key, Payload, MaxEntries>& cache, const Key& key,
                                     cudaStream_t stream, RunFn&& run_capture) {
  return capture_or_replay(cache, key, stream, std::forward<RunFn>(run_capture), [] { return Payload{}; });
}

struct WarmShapeKey {
  int rows = 0;
  int qkv_chunk = 0;
  int swiglu_chunk = 0;
  linear::Format weights = linear::Format::int8;
  linear::Path linear = linear::Path::base;
  attn::Path dense = attn::Path::mma_int8;
  attn::Path sparse = attn::Path::mma_int8;
  bool operator==(const WarmShapeKey&) const = default;
};

struct GraphKey {
  int rows = 0;
  int qkv_chunk = 0;
  int swiglu_chunk = 0;
  int timesteps = 0;
  int range_count = 0;
  int cfg_branch = 0;
  bool has_lagged = false;
  bool is_dense = true;
  linear::Format weights = linear::Format::int8;
  linear::Path linear = linear::Path::base;
  attn::Path dense = attn::Path::mma_int8;
  attn::Path sparse = attn::Path::mma_int8;
  std::uintptr_t stream = 0;
  std::uintptr_t h_ptr = 0;
  std::uintptr_t attn_ptr = 0;
  std::uintptr_t y_ptr = 0;
  std::uintptr_t attn_scratch_ptr = 0;
  std::uintptr_t out_scratch_ptr = 0;
  std::uintptr_t mlp_scratch_ptr = 0;
  std::size_t attn_scratch_bytes = 0;
  std::size_t out_scratch_bytes = 0;
  std::size_t mlp_scratch_bytes = 0;
  std::uintptr_t rope_ptr = 0;
  std::uintptr_t plan_state_ptr = 0;
  std::uintptr_t step_curve_ptr = 0;
  std::uintptr_t step_ranges_ptr = 0;
  std::uintptr_t qkv_stats_ptr = 0;
  std::uint64_t weights_hash = 0;
  bool operator==(const GraphKey&) const = default;
};

struct GraphPerfSnapshot {
  perf::Fusion qkv_chunk;
  perf::Fusion quant_norm;
  perf::Fusion attn_gate;
  perf::Fusion swiglu_quant;
  perf::Fusion mlp_gate;
};

using GraphEntry = GraphCacheEntry<GraphKey, GraphPerfSnapshot>;

struct DitGraphCache : GraphCache<GraphKey, GraphPerfSnapshot, k_max_graph_entries> {
  std::vector<WarmShapeKey> warmed_shapes;

  bool is_warmed(const WarmShapeKey& shape) const;
  void mark_warmed(const WarmShapeKey& shape);
  void evict_branch(int cfg_branch) noexcept;
};

struct GraphGate {
  bool eligible = false;
  const char* reason = nullptr;
};

GraphGate check_graph_gate(const Model& model, const Request& request, int step, int steps,
                           const plan::Settings& attention, cudaStream_t stream);

using EagerBlocksFn = void (*)(void* ctx, bool allow_block_progress);

void dispatch_dit_blocks(Model& model, const Request& request, int step, int steps, const plan::Settings& attention,
                         cudaStream_t stream, EagerBlocksFn run_eager, void* ctx);

}
