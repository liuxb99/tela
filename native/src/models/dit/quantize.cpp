#include "models/dit/quantize.h"

#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/sha256.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/hessian_gptq.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"
#include "models/dit/weights_internal.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <cerrno>
#  include <csignal>
#  include <sys/types.h>
#endif

namespace h3::quant {
namespace {

constexpr std::string_view k_image_act_scales_file = "h3-image-act-scales.safetensors";

bool is_readable_file(const std::filesystem::path& path) {
  std::error_code ec;
  return std::filesystem::is_regular_file(path, ec) && !ec && bool(std::ifstream(path, std::ios::binary));
}

std::optional<std::filesystem::path> probe_image_act_scales(const std::filesystem::path& checkpoint,
                                                            const std::filesystem::path& ref2va_dir) {
  std::optional<std::filesystem::path> hit;
  auto check = [&](const std::filesystem::path& dir) {
    if (!hit && !dir.empty() && is_readable_file(dir / k_image_act_scales_file)) hit = dir / k_image_act_scales_file;
  };
  if (!checkpoint.empty()) check(checkpoint.parent_path());
  if (const auto models_dir = parse::resolve_models_dir(); !models_dir.empty()) {
    check(models_dir);
    check(models_dir / "diffusion_models");
  }
  if (const auto exe_dir = os::executable_dir(); !exe_dir.empty()) {
    for (const char* rel : {"assets", "../assets", "../../assets", "../../../assets"}) check(exe_dir / rel);
  }
  check(ref2va_dir);
  check("native/assets");
  check("assets");
  return hit;
}

std::string read_interior_probes(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("nvfp4: cannot open checkpoint " + path.string());
  f.seekg(0, std::ios::end);
  const std::streampos end_pos = f.tellg();
  if (end_pos < 0) throw std::runtime_error("nvfp4: cannot stat checkpoint " + path.string());
  const std::uint64_t size_bytes = static_cast<std::uint64_t>(end_pos);
  constexpr std::uint64_t k_head_tail_bytes = 65536;
  constexpr std::size_t k_probe_count = 4, k_probe_bytes = 16384;
  if (size_bytes <= 2 * k_head_tail_bytes) return {};
  const std::uint64_t interior_bytes = size_bytes - 2 * k_head_tail_bytes;
  const std::size_t chunk_bytes = static_cast<std::size_t>(std::min<std::uint64_t>(k_probe_bytes, interior_bytes));
  const std::uint64_t span_bytes = interior_bytes > chunk_bytes ? (interior_bytes - chunk_bytes) : 0;
  std::string out, buf(chunk_bytes, '\0');
  out.reserve(k_probe_count * chunk_bytes);
  for (std::size_t i = 0; i < k_probe_count; ++i) {
    const std::uint64_t off = k_head_tail_bytes + (span_bytes * i) / (k_probe_count - 1);
    f.seekg(static_cast<std::streamoff>(off), std::ios::beg);
    if (!f.read(buf.data(), static_cast<std::streamsize>(chunk_bytes)))
      throw std::runtime_error("nvfp4: interior probe read failed on " + path.string());
    out.append(buf);
  }
  return out;
}

bool parse_u64(std::string_view sv, std::uint64_t& out) {
  if (sv.empty()) return false;
  const auto [end, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), out);
  return ec == std::errc{} && end == sv.data() + sv.size();
}

std::optional<std::uint64_t> parse_tmp_pid(std::string_view filename) {
  constexpr std::string_view k_marker = ".tmp.";
  const std::size_t pos = filename.rfind(k_marker);
  if (pos == std::string_view::npos) return std::nullopt;
  const std::string_view rest = filename.substr(pos + k_marker.size());
  const std::size_t dot = rest.find('.');
  std::uint64_t pid = 0, seq = 0;
  if (dot != std::string_view::npos && !parse_u64(rest.substr(dot + 1), seq)) return std::nullopt;
  if (!parse_u64(dot == std::string_view::npos ? rest : rest.substr(0, dot), pid) || pid == 0) return std::nullopt;
  return pid;
}

bool is_process_alive(std::uint64_t pid) noexcept {
  if (pid == 0 || pid == os::process_id()) return true;
#ifdef _WIN32
  if (pid > std::numeric_limits<DWORD>::max()) return false;
  HANDLE h = ::OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
  if (!h) return ::GetLastError() == ERROR_ACCESS_DENIED;
  DWORD code = 0;
  const bool alive = ::GetExitCodeProcess(h, &code) != 0 && code == STILL_ACTIVE;
  ::CloseHandle(h);
  return alive;
#else
  if (pid > static_cast<std::uint64_t>(std::numeric_limits<pid_t>::max())) return false;
  return ::kill(static_cast<pid_t>(pid), 0) == 0 || errno != ESRCH;
#endif
}

bool matches_probe_layer(const Safetensors& file, Format format, std::string_view root, std::string_view probe_layer) {
  const std::string base = std::string(root) + std::string(probe_layer);
  if (format == Format::w4a4) return file.has(base + ".q_weight");
  return file.has(base + ".weight") && file.has(base + ".weight_scale") && file.has(base + ".weight_scale_2") &&
         file.at(base + ".weight").dtype == Dtype::u8 && file.at(base + ".weight_scale").dtype == Dtype::f8_e4m3 &&
         file.at(base + ".weight_scale_2").dtype == Dtype::f32;
}

}

namespace detail {

void unlink_corrupt_cache(std::string_view tag, const std::filesystem::path& cache_path,
                          std::string_view reason) noexcept {
  log(tag, std::format("warning: removing corrupt/stale cache {} ({}); recalibrating",
                       cache_path.filename().string(), reason));
  std::error_code ec;
  std::filesystem::remove(cache_path, ec);
}

int parse_nvfp4_hadamard(const Safetensors& file, const std::filesystem::path& path) {
  const auto it = file.metadata().find("hadamard");
  if (it == file.metadata().end() || it->second.empty() || it->second == "none" || it->second == "0" ||
      it->second == "false")
    return 0;
  if (it->second == "16") return linear::nvfp4::k_block_elems;
  throw std::runtime_error(path.string() + ": unsupported NVFP4 hadamard metadata '" + it->second +
                           "' (expected '16' or 'none')");
}

std::string hash_hessian_manifests(const std::filesystem::path& dir) {
  Sha256 sha;
  bool hashed = false;
  for (auto [pfx, rel] : std::array<std::pair<std::string_view, const char*>, 3>{
           {{"f=", "manifest.json"}, {"|v=", "video/manifest.json"}, {"|a=", "audio/manifest.json"}}}) {
    std::ifstream f(dir / rel, std::ios::binary);
    if (!f) continue;
    sha.update_str(pfx);
    char buf[16384];
    while (f.read(buf, sizeof(buf)) || f.gcount() > 0)
      sha.update(reinterpret_cast<const std::uint8_t*>(buf), static_cast<std::size_t>(f.gcount()));
    hashed = true;
  }
  return hashed ? sha.hex16() : dir.string();
}

}

LayerBounds layer_bounds(std::span<const LinearSpec> specs) {
  LayerBounds out;
  for (const LinearSpec& sp : specs) {
    out.max_rows = std::max(out.max_rows, sp.rows);
    out.max_cols = std::max(out.max_cols, sp.cols);
    out.max_rank = std::max(out.max_rank, sp.rank);
  }
  return out;
}

std::optional<std::string_view> detect_block_prefix(const Safetensors& file, Format format,
                                                    std::string_view probe_layer,
                                                    std::span<const std::string_view> candidate_roots) {
  for (std::string_view root : candidate_roots) {
    if (matches_probe_layer(file, format, root, probe_layer)) return root;
  }
  return std::nullopt;
}

bool has_quant_blocks(const Safetensors& file, Format format, std::string_view probe_layer,
                      std::span<const std::string_view> candidate_roots) {
  return detect_block_prefix(file, format, probe_layer, candidate_roots).has_value();
}

std::filesystem::path resolve_act_scales(const std::filesystem::path& explicit_path,
                                         const std::filesystem::path& checkpoint, bool is_image_model,
                                         bool* used_fallback) {
  if (used_fallback) *used_fallback = false;
  if (!explicit_path.empty()) {
    if (!is_readable_file(explicit_path))
      throw std::runtime_error("nvfp4: explicit --act-scales file not found or unreadable: " + explicit_path.string());
    return explicit_path;
  }
  if (is_image_model) {
    if (const auto found = probe_image_act_scales(checkpoint, {}); found) return *found;
    std::filesystem::path ref2va;
    try {
      ref2va = linear::int4::find_act_scales({});
    } catch (const std::exception&) {
      throw std::runtime_error(
          "nvfp4 auto-calibration for H3-Image requires h3-image-act-scales.safetensors or h3-act-scales.safetensors "
          "(pass --act-scales <path>)");
    }
    if (const auto found = probe_image_act_scales({}, ref2va.parent_path()); found) return *found;
    if (used_fallback) *used_fallback = true;
    log("nvfp4", std::format("warning: H3-Image checkpoint has no {}; falling back to Ref2VA {} (pass --act-scales <path>)",
                             k_image_act_scales_file, ref2va.filename().string()));
    return ref2va;
  }
  try {
    return linear::int4::find_act_scales({});
  } catch (const std::exception&) {
    throw std::runtime_error("nvfp4 auto-calibration requires h3-act-scales.safetensors (pass --act-scales <path>)");
  }
}

std::string build_cache_key(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                            const std::filesystem::path& act_scales_path,
                            const std::filesystem::path& adapter_overlay, std::string_view tag_override,
                            const linear::int4::CalibrateOptions* opts_override) {
  linear::int4::CacheKeyInputs kin{
      .checkpoint = checkpoint, .fold_loras = {}, .act_scales = act_scales_path, .adapter_overlay = adapter_overlay};
  for (const lora::File& lf : stack.files) {
    if (lf.apply != lora::Apply::fold) continue;
    const std::uint64_t fsz = std::filesystem::exists(lf.path) ? std::filesystem::file_size(lf.path) : 0;
    kin.fold_loras.push_back({lf.path.filename().string(), lf.strength, fsz, lf.path});
  }
  return linear::int4::compute_cache_key(kin, tag_override, opts_override);
}

std::string nvfp4_cache_tag(int hadamard, int svd_rank, int schema_version, std::string_view calibration) {
  return std::format("{}v{}|blk={}|svd_rank={}|cal={}|", linear::nvfp4::calib_cache_tag(hadamard), schema_version,
                     linear::nvfp4::k_block_elems, svd_rank, calibration);
}

std::string build_nvfp4_cache_key(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                  const std::filesystem::path& act_scales_path,
                                  const std::filesystem::path& adapter_overlay, int hadamard, int svd_rank,
                                  int schema_version, std::string_view calibration) {
  std::string tag = nvfp4_cache_tag(hadamard, svd_rank, schema_version, calibration);
  if (const std::string probes = read_interior_probes(checkpoint); !probes.empty())
    tag += "interior=" + probes + "|";
  return build_cache_key(checkpoint, stack, act_scales_path, adapter_overlay, tag);
}

std::optional<Safetensors> try_open_nvfp4_cache(const std::filesystem::path& cache_path, int expected_hadamard,
                                                std::string_view expected_cache_tag, std::size_t expected_tensors,
                                                std::string_view probe_layer,
                                                std::span<const std::string_view> candidate_roots) {
  if (!std::filesystem::exists(cache_path)) return std::nullopt;
  std::optional<Safetensors> cached;
  try {
    cached.emplace(cache_path);
    const auto& meta = cached->metadata();
    if (const auto it = meta.find("format"); it == meta.end() || it->second != "nvfp4")
      throw std::runtime_error("metadata format mismatch (expected 'nvfp4')");
    if (const auto it = meta.find("cache_tag"); it == meta.end() || it->second != expected_cache_tag)
      throw std::runtime_error("metadata cache_tag mismatch");
    if (detail::parse_nvfp4_hadamard(*cached, cache_path) != expected_hadamard)
      throw std::runtime_error("metadata hadamard mismatch");
    if (cached->names().size() != expected_tensors)
      throw std::runtime_error(
          std::format("tensor count mismatch (got {}, expected {})", cached->names().size(), expected_tensors));
    if (expected_tensors >= 4 && !has_quant_blocks(*cached, Format::nvfp4, probe_layer, candidate_roots))
      throw std::runtime_error("missing NVFP4 probe tensors");
    return cached;
  } catch (const std::exception& err) {
    cached.reset();
    detail::unlink_corrupt_cache("nvfp4", cache_path, err.what());
    return std::nullopt;
  }
}

std::size_t sweep_stale_temps(const std::filesystem::path& cache_dir, std::string_view log_tag) noexcept {
  std::error_code ec;
  if (cache_dir.empty() || !std::filesystem::is_directory(cache_dir, ec) || ec) return 0;
  std::size_t removed = 0;
  for (const auto& entry : std::filesystem::directory_iterator(cache_dir, ec)) {
    if (ec) break;
    std::error_code file_ec;
    if (!entry.is_regular_file(file_ec) || file_ec) continue;
    const auto pid_opt = parse_tmp_pid(entry.path().filename().string());
    if (!pid_opt || is_process_alive(*pid_opt)) continue;
    if (std::filesystem::remove(entry.path(), file_ec) && !file_ec) ++removed;
  }
  if (removed > 0) log(log_tag, std::format("swept {} stale orphan .tmp file(s) from {}", removed, cache_dir.string()));
  return removed;
}

}

namespace h3::model {
namespace {

using bf16 = __nv_bfloat16;
using Clock = std::chrono::steady_clock;

constexpr std::string_view k_h3_probe_layer = "blocks.0.attn.qkv_proj";
constexpr std::array<std::string_view, 2> k_h3_roots = {detail::root, ""};
constexpr int k_nvfp4_cache_schema_version = 4;
constexpr std::string_view k_nvfp4_calib_name = linear::nvfp4::k_calib_name_v2;
constexpr std::string_view k_nvfp4_hess_calib_name = "hessian_nvfp4_schur_r32";

template <class T>
std::span<const std::byte> vec_bytes(const std::vector<T>& v) {
  return std::as_bytes(std::span<const T>(v));
}

std::span<const std::byte> view_bytes(const TensorView& v) { return {v.data, v.bytes}; }

const TensorView& expect_view(const Safetensors& file, const std::filesystem::path& path, const std::string& name,
                              Dtype dtype, std::initializer_list<std::int64_t> shape) {
  const TensorView& v = file.at(name);
  if (v.dtype != dtype) throw std::runtime_error(path.string() + ": unexpected dtype on " + name);
  if (v.shape.size() != shape.size() || !std::equal(v.shape.begin(), v.shape.end(), shape.begin()))
    throw std::runtime_error(path.string() + ": tensor shape mismatch on " + name);
  return v;
}

struct QuantConfig {
  quant::Format format = quant::Format::w4a4;
  linear::int4::CalibrateOptions int4_opts{};
  int group_size = linear::int4::default_group_size;
  int max_rank = 0;
  int hadamard = 0;
  bool use_hess = false;
  std::string_view tag = "w4a4";
  std::string_view cal_name = {};

  static QuantConfig make(quant::Format fmt, const W4A4LoadOptions& opts) {
    QuantConfig cfg;
    cfg.format = fmt;
    cfg.use_hess = !opts.hessians_dir.empty();
    if (fmt == quant::Format::w4a4) {
      cfg.int4_opts = linear::int4::default_calibrate_options();
      if (cfg.use_hess) cfg.int4_opts.hessians_dir = opts.hessians_dir;
      cfg.group_size = cfg.int4_opts.group_size;
    } else {
      cfg.hadamard = opts.nvfp4_hadamard ? linear::nvfp4::k_block_elems : 0;
      cfg.max_rank = linear::nvfp4::k_default_rank;
      cfg.tag = "nvfp4";
      cfg.cal_name = cfg.use_hess ? k_nvfp4_hess_calib_name : k_nvfp4_calib_name;
    }
    return cfg;
  }

  bool is_nvfp4() const { return format == quant::Format::nvfp4; }
  const char* hadamard_label() const { return hadamard == linear::nvfp4::k_block_elems ? "16" : "none"; }
  std::string nvfp4_schema_tag(std::string_view hess_id) const {
    std::string tag = quant::nvfp4_cache_tag(hadamard, max_rank, k_nvfp4_cache_schema_version, cal_name);
    if (use_hess) tag += "hess=" + std::string(hess_id) + "|";
    return tag;
  }
};

struct LayerPayload {
  std::span<const std::byte> weight, scale, scale2, smooth, lora_up, lora_down;
  int rank = 0;
  int group_size = 0;
};

struct StagingBufs {
  std::size_t ws_bytes = 0, ld_bytes = 0, sm_bytes = 0;
  void* d_ws = nullptr;
  bf16 *d_ld = nullptr, *d_sm = nullptr;

  std::size_t total_bytes() const {
    return round_up(ws_bytes, std::size_t(256)) + round_up(ld_bytes, std::size_t(256)) +
           round_up(sm_bytes, std::size_t(256));
  }

  void alloc(Heap& scratch) {
    if (ws_bytes > 0) d_ws = scratch.alloc(ws_bytes, 256);
    if (ld_bytes > 0) d_ld = static_cast<bf16*>(scratch.alloc(ld_bytes, 256));
    if (sm_bytes > 0) d_sm = static_cast<bf16*>(scratch.alloc(sm_bytes, 256));
  }
};

struct CachePlan {
  std::string key;
  std::filesystem::path path;
  std::string schema_tag;
};

void report_progress(const CalibrateProgress& cb, std::string_view tag, std::string_view verb, int done, int total,
                     Clock::time_point t0, std::string_view key, bool log_periodic) {
  const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  if (cb) cb(done, total, elapsed_ms, key);
  else if (log_periodic && done % 10 == 0)
    log(tag, std::format("{} [{}/{}] ({:.1f} s)", verb, done, total, elapsed_ms / 1000.0));
}

void log_load_summary(const QuantConfig& cfg, std::string_view label, const std::filesystem::path& path,
                      std::string_view cache_key, std::span<const LayerPayload> views, double gb, double secs,
                      int resident) {
  if (cfg.is_nvfp4()) {
    const bool smoothed = !views.empty() && !views[0].smooth.empty();
    const int rank = views.empty() ? 0 : views[0].rank;
    log(cfg.tag, std::format("{} ({:.2f} GB · {:.2f} s · r={} · hadamard={} · smooth={} · resident={}/{} · {})", label,
                             gb, secs, rank, cfg.hadamard_label(),
                             smoothed ? "on" : "off", resident, block_count, path.filename().string()));
  } else if (cache_key.empty()) {
    log(cfg.tag, std::format("{} ({:.1f} GB · loaded in {:.2f} s · {})", label, gb, secs, path.filename().string()));
  } else {
    log(cfg.tag, std::format("{} (key={} · {:.1f} GB · loaded in {:.2f} s · {})", label, cache_key, gb, secs,
                             path.filename().string()));
  }
}

void log_cache_miss(const QuantConfig& cfg, std::string_view cache_key, int resident) {
  if (cfg.is_nvfp4()) {
    log(cfg.tag, std::format("cache miss (key={}) · calibrating {} blocks ({} · r={} · hadamard={} · resident={}/{})...",
                             cache_key, block_count, cfg.cal_name, cfg.max_rank,
                             cfg.hadamard_label(), resident, block_count));
  } else {
    log(cfg.tag, std::format("cache miss (key={}) · calibrating {} blocks ({} r={} + Walsh-Had H_{} + group-{} INT4 · resident={}/{})...",
                             cache_key, block_count, cfg.use_hess ? "Full-Hessian GPTQ" : "HSVDQuant DiagGPTQ",
                             cfg.max_rank, cfg.group_size, cfg.group_size, resident, block_count));
  }
}

void log_export_summary(const QuantConfig& cfg, const std::filesystem::path& out_path,
                        const std::filesystem::path& act_scales_path, const lora::Stack& stack, double gb,
                        double secs) {
  if (cfg.is_nvfp4()) {
    const std::size_t folded_loras = static_cast<std::size_t>(std::count_if(
        stack.files.begin(), stack.files.end(), [](const lora::File& lf) { return lf.apply == lora::Apply::fold; }));
    log(cfg.tag,
        std::format("exported self-contained ({:.2f} GB · {} · r={} · hadamard={} · act_scales={} · folded_loras={} · {:.2f} s · {})",
                    gb, cfg.cal_name, cfg.max_rank, cfg.hadamard_label(),
                    act_scales_path.filename().string(), folded_loras, secs, out_path.string()));
  } else {
    log(cfg.tag, std::format("exported self-contained ({:.2f} GB · g={} · r={} · {:.2f} s · {})", gb, cfg.group_size,
                             cfg.max_rank, secs, out_path.string()));
  }
}

std::vector<quant::LinearSpec> build_block_specs(const std::vector<lora::Linear>& linears, QuantConfig& cfg) {
  const std::size_t count = std::size_t(block_count) * 4;
  std::vector<quant::LinearSpec> specs;
  specs.reserve(count);
  for (std::size_t idx = 0; idx < count; ++idx) {
    const int blk = static_cast<int>(idx / 4);
    const int r =
        cfg.is_nvfp4() ? linear::nvfp4::k_default_rank : linear::int4::calibration_rank_for_block(blk, block_count);
    specs.push_back({detail::strip_diffusion_prefix(linears[idx].key), linears[idx].key, linears[idx].rows,
                     linears[idx].cols, blk, r});
  }
  cfg.max_rank = quant::layer_bounds(specs).max_rank;
  return specs;
}

std::size_t layer_weight_bytes(const QuantConfig& cfg, const quant::LinearSpec& sp, int rank, int grp, bool has_smooth) {
  return cfg.is_nvfp4() ? linear::nvfp4::weight_bytes(sp.rows, sp.cols, has_smooth, rank)
                        : linear::int4::weight_bytes(sp.rows, sp.cols, rank, grp);
}

LayerPayload inspect_w4a4_layer(const Safetensors& file, const std::filesystem::path& path, const std::string& pfx,
                                const quant::LinearSpec& sp) {
  const TensorView& lu = file.at(pfx + ".lora_up");
  const TensorView& ws = file.at(pfx + ".w_scale");
  if (lu.shape.size() != 2 || ws.shape.size() != 2)
    throw std::runtime_error(path.string() + ": unexpected tensor rank on " + pfx);
  const std::int64_t r64 = lu.shape[1];
  if (r64 <= 0 || r64 > linear::int4::max_rank || (r64 % 8) != 0)
    throw std::runtime_error(path.string() + ": invalid W4A4 rank " + std::to_string(r64) + " on " + pfx +
                             " (must be 8..64, multiple of 8)");
  const int rank = static_cast<int>(r64);
  const int grp = (ws.shape[1] > 0 && sp.cols % ws.shape[1] == 0) ? static_cast<int>(sp.cols / ws.shape[1]) : 0;
  if (grp != 64 && grp != 128 && grp != 256)
    throw std::runtime_error(path.string() + ": unsupported w_scale group size on " + pfx);
  const TensorView& qw = expect_view(file, path, pfx + ".q_weight", Dtype::u8, {sp.rows, sp.cols / 2});
  expect_view(file, path, pfx + ".w_scale", Dtype::f16, {sp.rows, sp.cols / grp});
  expect_view(file, path, pfx + ".lora_up", Dtype::bf16, {sp.rows, rank});
  const TensorView& ld = expect_view(file, path, pfx + ".lora_down", Dtype::bf16, {rank, sp.cols});
  const TensorView& sm = expect_view(file, path, pfx + ".smooth_scale", Dtype::bf16, {sp.cols});
  return {view_bytes(qw), view_bytes(ws), {}, view_bytes(sm), view_bytes(lu), view_bytes(ld), rank, grp};
}

LayerPayload inspect_nvfp4_layer(const Safetensors& file, const std::filesystem::path& path, const std::string& pfx,
                                 const quant::LinearSpec& sp) {
  if (file.has(pfx + ".comfy_quant")) {
    const TensorView& cq = file.at(pfx + ".comfy_quant");
    if (std::string_view(reinterpret_cast<const char*>(cq.data), cq.bytes).find("nvfp4") != std::string_view::npos) {
      throw std::runtime_error(path.string() + ": unsupported ComfyUI NVFP4 checkpoint (" + pfx +
                               ".comfy_quant uses CUTLASS 128x4 swizzled scales; export linear ModelOpt scales via "
                               "`tela quantize --format nvfp4`)");
    }
  }
  const TensorView& w = expect_view(file, path, pfx + ".weight", Dtype::u8, {sp.rows, sp.cols / 2});
  const TensorView& ws =
      expect_view(file, path, pfx + ".weight_scale", Dtype::f8_e4m3, {sp.rows, sp.cols / linear::nvfp4::k_block_elems});
  const TensorView& ws2 = file.at(pfx + ".weight_scale_2");
  const bool valid_s2 = ws2.shape.empty() || (ws2.shape.size() == 1 && ws2.shape[0] == 1);
  if (ws2.dtype != Dtype::f32 || !valid_s2 || ws2.bytes != sizeof(float))
    throw std::runtime_error(path.string() + ": NVFP4 weight_scale_2 mismatch on " + pfx);
  LayerPayload out{view_bytes(w), view_bytes(ws), view_bytes(ws2), {}, {}, {}, 0, linear::nvfp4::k_block_elems};
  if (file.has(pfx + ".smooth_scale"))
    out.smooth = view_bytes(expect_view(file, path, pfx + ".smooth_scale", Dtype::bf16, {sp.cols}));
  const bool has_lu = file.has(pfx + ".lora_up");
  if (has_lu != file.has(pfx + ".lora_down"))
    throw std::runtime_error(path.string() + ": partial NVFP4 SVDQuant factors on " + pfx);
  if (has_lu) {
    const TensorView& lu = expect_view(file, path, pfx + ".lora_up", Dtype::bf16, {sp.rows, linear::nvfp4::k_default_rank});
    const TensorView& ld =
        expect_view(file, path, pfx + ".lora_down", Dtype::bf16, {linear::nvfp4::k_default_rank, sp.cols});
    out.lora_up = view_bytes(lu);
    out.lora_down = view_bytes(ld);
    out.rank = linear::nvfp4::k_default_rank;
  }
  return out;
}

std::vector<LayerPayload> inspect_layers(QuantConfig& cfg, const Safetensors& file, const std::filesystem::path& path,
                                         std::span<const quant::LinearSpec> specs) {
  if (cfg.is_nvfp4()) cfg.hadamard = quant::detail::parse_nvfp4_hadamard(file, path);
  const auto pfx_opt = quant::detect_block_prefix(file, cfg.format, k_h3_probe_layer, k_h3_roots);
  if (!pfx_opt) {
    throw std::runtime_error(path.string() +
                             (cfg.is_nvfp4() ? ": missing NVFP4 block tensors (blocks.0.attn.qkv_proj.weight_scale_2)"
                                             : ": missing W4A4 block tensors (blocks.0.attn.qkv_proj.q_weight)"));
  }
  std::vector<LayerPayload> views;
  views.reserve(specs.size());
  for (const quant::LinearSpec& sp : specs) {
    const std::string pfx = std::string(*pfx_opt) + sp.key;
    views.push_back(cfg.is_nvfp4() ? inspect_nvfp4_layer(file, path, pfx, sp) : inspect_w4a4_layer(file, path, pfx, sp));
  }
  return views;
}

linear::Weight upload_layer(detail::Load& l, const QuantConfig& cfg, const quant::LinearSpec& sp, const LayerPayload& p,
                            const StagingBufs& stage, void* out_mem) {
  if (!cfg.is_nvfp4()) {
    linear::Weight out = linear::int4::place_weight(out_mem, sp.rows, sp.cols, p.rank, p.group_size);
    detail::upload(l, out.codes, p.weight.data(), p.weight.size());
    detail::upload(l, const_cast<bf16*>(out.lora_up), p.lora_up.data(), p.lora_up.size());
    detail::upload(l, stage.d_ws, p.scale.data(), p.scale.size());
    detail::upload(l, stage.d_ld, p.lora_down.data(), p.lora_down.size());
    detail::upload(l, stage.d_sm, p.smooth.data(), p.smooth.size());
    linear::int4::prepare_weight(static_cast<const __half*>(stage.d_ws), stage.d_ld, stage.d_sm, out, l.stream);
    return out;
  }
  const bool has_sm = !p.smooth.empty();
  linear::Weight out = linear::nvfp4::place_weight(out_mem, sp.rows, sp.cols, cfg.hadamard, has_sm, p.rank);
  detail::upload(l, out.codes, p.weight.data(), p.weight.size());
  detail::upload(l, stage.d_ws, p.scale.data(), p.scale.size());
  linear::nvfp4::pack_weight_scales(static_cast<const std::uint8_t*>(stage.d_ws),
                                    const_cast<std::uint8_t*>(out.block_scale), sp.rows, sp.cols, l.stream);
  detail::upload(l, out.scale, p.scale2.data(), p.scale2.size());
  if (has_sm) detail::upload(l, const_cast<bf16*>(out.smooth_scale), p.smooth.data(), p.smooth.size());
  if (p.rank > 0) {
    detail::upload(l, const_cast<bf16*>(out.lora_up), p.lora_up.data(), p.lora_up.size());
    detail::upload(l, stage.d_ld, p.lora_down.data(), p.lora_down.size());
    linear::nvfp4::fold_smooth_lora_down(stage.d_ld, out.smooth_scale, const_cast<bf16*>(out.lora_down), p.rank, sp.cols,
                                         l.stream);
  }
  return out;
}

void write_host_payload(SafetensorsStreamWriter& writer, quant::Format fmt, const LayerPayload& p) {
  writer.write_host(p.weight.data(), p.weight.size());
  writer.write_host(p.scale.data(), p.scale.size());
  if (fmt == quant::Format::nvfp4) {
    writer.write_host(p.scale2.data(), p.scale2.size());
    writer.write_host(p.smooth.data(), p.smooth.size());
    if (!p.lora_up.empty()) {
      writer.write_host(p.lora_up.data(), p.lora_up.size());
      writer.write_host(p.lora_down.data(), p.lora_down.size());
    }
  } else {
    writer.write_host(p.lora_up.data(), p.lora_up.size());
    writer.write_host(p.lora_down.data(), p.lora_down.size());
    writer.write_host(p.smooth.data(), p.smooth.size());
  }
}

void append_layer_specs(const QuantConfig& cfg, std::span<const quant::LinearSpec> specs, std::vector<TensorSpec>& out) {
  if (!cfg.is_nvfp4()) {
    if (cfg.group_size != 64 && cfg.group_size != 128 && cfg.group_size != 256)
      throw std::runtime_error("w4a4 writer: unsupported group_size " + std::to_string(cfg.group_size));
    out.reserve(out.size() + specs.size() * 5);
    for (const quant::LinearSpec& sp : specs) {
      if (sp.cols % cfg.group_size != 0)
        throw std::runtime_error("w4a4 writer: k (" + std::to_string(sp.cols) + ") not divisible by group_size " +
                                 std::to_string(cfg.group_size));
      const int lr = sp.rank > 0 ? sp.rank : cfg.max_rank;
      out.push_back({sp.key + ".q_weight", "U8", {sp.rows, sp.cols / 2}, std::uint64_t(sp.rows) * (sp.cols / 2)});
      out.push_back({sp.key + ".w_scale", "F16", {sp.rows, sp.cols / cfg.group_size},
                     std::uint64_t(sp.rows) * (sp.cols / cfg.group_size) * 2});
      out.push_back({sp.key + ".lora_up", "BF16", {sp.rows, lr}, std::uint64_t(sp.rows) * lr * 2});
      out.push_back({sp.key + ".lora_down", "BF16", {lr, sp.cols}, std::uint64_t(lr) * sp.cols * 2});
      out.push_back({sp.key + ".smooth_scale", "BF16", {sp.cols}, std::uint64_t(sp.cols) * 2});
    }
    return;
  }
  out.reserve(out.size() + specs.size() * (cfg.max_rank > 0 ? 6 : 4));
  for (const quant::LinearSpec& sp : specs) {
    const std::string base = "model." + sp.full_key;
    out.push_back({base + ".weight", "U8", {sp.rows, sp.cols / 2}, std::uint64_t(sp.rows) * (sp.cols / 2)});
    out.push_back({base + ".weight_scale", "F8_E4M3", {sp.rows, sp.cols / linear::nvfp4::k_block_elems},
                   std::uint64_t(sp.rows) * (sp.cols / linear::nvfp4::k_block_elems)});
    out.push_back({base + ".weight_scale_2", "F32", {1}, sizeof(float)});
    out.push_back({base + ".smooth_scale", "BF16", {sp.cols}, std::uint64_t(sp.cols) * sizeof(bf16)});
    if (cfg.max_rank > 0) {
      out.push_back(
          {base + ".lora_up", "BF16", {sp.rows, cfg.max_rank}, std::uint64_t(sp.rows) * cfg.max_rank * sizeof(bf16)});
      out.push_back(
          {base + ".lora_down", "BF16", {cfg.max_rank, sp.cols}, std::uint64_t(cfg.max_rank) * sp.cols * sizeof(bf16)});
    }
  }
}

std::vector<std::pair<std::string, std::string>> build_metadata(const QuantConfig& cfg, bool self_contained,
                                                                const std::filesystem::path& act_scales_path,
                                                                std::string_view schema_tag) {
  if (cfg.is_nvfp4()) {
    return {
        {"format", "nvfp4"},
        {"self_contained", self_contained ? "true" : "false"},
        {"block_size", std::to_string(linear::nvfp4::k_block_elems)},
        {"scale_dtype", "F8_E4M3"},
        {"hadamard", cfg.hadamard_label()},
        {"svd_rank", std::to_string(cfg.max_rank)},
        {"calibration", std::string(cfg.cal_name)},
        {"cache_tag", std::string(schema_tag)},
        {"weight_scale_search", "awq_4over6"},
        {"act_scales", act_scales_path.filename().string()},
    };
  }
  const auto& o = cfg.int4_opts;
  const bool diag_gptq = !cfg.use_hess && o.diag_gptq && o.gamma > 0.f && cfg.group_size == 256;
  std::vector<std::pair<std::string, std::string>> meta = {
      {"calibrator", cfg.use_hess ? "native_full_hessian_gptq"
                                  : (diag_gptq ? "native_hsvd_diag_gptq" : "native_hsvd_rtn")},
      {"clip_w", cfg.use_hess ? "gptq_10pt" : (o.clip_w <= 0.f ? "auto_10pt" : std::format("{:.3g}", o.clip_w))},
      {"damping", std::format("{:.3g}", o.damping)},
      {"diag_gptq", diag_gptq ? "true" : "false"},
      {"format", self_contained ? "tela_w4a4_v1" : "h3_svdquant_w4a4_v1"},
      {"gamma", std::format("{:.3g}", o.gamma)},
      {"group_size", std::to_string(cfg.group_size)},
      {"hadamard", "walsh"},
      {"iters", std::to_string(o.iters)},
      {"rank", std::to_string(cfg.max_rank)},
      {"smooth_alpha", std::format("{:.3g}", o.alpha)},
      {"smooth_stat", "rms"},
      {"symmetric_7", "False"},
  };
  if (cfg.use_hess) meta.emplace_back("group_actorder", "true");
  if (!act_scales_path.empty()) meta.emplace_back("act_scales", act_scales_path.filename().string());
  if (self_contained) meta.emplace_back("self_contained", "true");
  return meta;
}

CachePlan resolve_cache_plan(const QuantConfig& cfg, const std::filesystem::path& checkpoint, const lora::Stack& stack,
                             const std::filesystem::path& act_scales_path, const W4A4LoadOptions& opts) {
  if (!cfg.is_nvfp4()) {
    const std::string key =
        quant::build_cache_key(checkpoint, stack, act_scales_path, opts.adapter_overlay, {}, &cfg.int4_opts);
    return {key, linear::int4::default_cache_path(key), {}};
  }
  const std::string hess_tag = cfg.use_hess ? quant::detail::hash_hessian_manifests(opts.hessians_dir) : std::string{};
  const std::string schema_tag = cfg.nvfp4_schema_tag(hess_tag);
  const std::string cal_key = cfg.use_hess ? (std::string(cfg.cal_name) + ":" + hess_tag) : std::string(cfg.cal_name);
  const std::string key = quant::build_nvfp4_cache_key(checkpoint, stack, act_scales_path, opts.adapter_overlay,
                                                       cfg.hadamard, cfg.max_rank, k_nvfp4_cache_schema_version, cal_key);
  return {key, linear::int4::default_cache_path(key, "nvfp4"), schema_tag};
}

struct CalibSession {
  const QuantConfig& cfg;
  const std::filesystem::path& act_scales_path;
  Safetensors act_file;
  quant::LayerBounds bounds;
  bool populate_device = false;
  StagingBufs stage;
  std::optional<detail::HessianSource> hess_src;
  std::unique_ptr<linear::hessian_gptq::Engine> hess_eng;
  std::unique_ptr<linear::int4::Calibrator> int4_cal;
  bf16* d_x_rms = nullptr;
  float* d_tri_f32 = nullptr;
  double* d_h_f64 = nullptr;

  CalibSession(const QuantConfig& c, const quant::LayerBounds& b, const std::filesystem::path& hess_dir,
               const std::filesystem::path& act_path, bool pop_dev)
      : cfg(c), act_scales_path(act_path), act_file(act_path), bounds(b), populate_device(pop_dev) {
    if (cfg.is_nvfp4()) {
      if (!cfg.use_hess || populate_device) {
        stage.ws_bytes = std::size_t(b.max_rows) * (b.max_cols / linear::nvfp4::k_block_elems);
        stage.ld_bytes = cfg.max_rank > 0 ? std::size_t(cfg.max_rank) * b.max_cols * sizeof(bf16) : 0;
      }
    } else if (cfg.use_hess && populate_device) {
      stage.ws_bytes = std::size_t(b.max_rows) * (b.max_cols / cfg.group_size) * sizeof(__half);
      stage.ld_bytes = std::size_t(b.max_rank) * b.max_cols * sizeof(bf16);
      stage.sm_bytes = std::size_t(b.max_cols) * sizeof(bf16);
    }
    if (cfg.use_hess) {
      hess_src = detail::HessianSource::open(hess_dir);
      const int hr = cfg.is_nvfp4() ? std::max(cfg.max_rank, 32) : cfg.max_rank;
      hess_eng = std::make_unique<linear::hessian_gptq::Engine>(b.max_rows, b.max_cols, hr);
    } else if (!cfg.is_nvfp4()) {
      int4_cal = std::make_unique<linear::int4::Calibrator>(b.max_rows, b.max_cols, b.max_rank, cfg.int4_opts);
    }
  }

  std::size_t scratch_bytes(std::size_t base_bytes) const {
    std::size_t total = base_bytes + round_up(std::size_t(bounds.max_cols) * sizeof(bf16), std::size_t(256)) +
                        stage.total_bytes() + (std::size_t(384) << 20);
    if (hess_eng) {
      total += hess_eng->vram_bytes() + hessian::upper_tri_elems(bounds.max_cols) * sizeof(float) +
               std::size_t(bounds.max_cols) * bounds.max_cols * sizeof(double) + (std::size_t(128) << 20);
    }
    return total;
  }

  void bind_scratch(detail::Load& l, Heap& scratch, std::size_t value_bytes, std::size_t stage_bytes,
                    std::size_t factor_bytes) {
    l.values = static_cast<float*>(scratch.alloc(value_bytes));
    l.stage = scratch.alloc(stage_bytes);
    if (factor_bytes > 0) l.factors = scratch.alloc(factor_bytes);
    d_x_rms = static_cast<bf16*>(scratch.alloc(std::size_t(bounds.max_cols) * sizeof(bf16), 256));
    stage.alloc(scratch);
    if (hess_eng) {
      d_tri_f32 = static_cast<float*>(scratch.alloc(hessian::upper_tri_elems(bounds.max_cols) * sizeof(float), 256));
      d_h_f64 = static_cast<double*>(scratch.alloc(std::size_t(bounds.max_cols) * bounds.max_cols * sizeof(double), 256));
    }
  }

  linear::Weight emit_host(detail::Load& l, const quant::LinearSpec& sp, const LayerPayload& payload, void* out_mem,
                           SafetensorsStreamWriter& writer) {
    write_host_payload(writer, cfg.format, payload);
    return populate_device ? upload_layer(l, cfg, sp, payload, stage, out_mem) : linear::Weight{};
  }

  linear::Weight calibrate_hessian(detail::Load& l, const quant::LinearSpec& sp, void* out_mem,
                                   SafetensorsStreamWriter& writer) {
    const std::vector<float> tri = hess_src->load_tri(sp.key, sp.cols);
    detail::upload(l, d_tri_f32, tri.data(), tri.size() * sizeof(float));
    hessian::unpack_upper_tri_f64_dev(d_tri_f32, d_h_f64, sp.cols, l.stream);
    if (!cfg.is_nvfp4()) {
      const linear::hessian_gptq::Int4Config hcfg{
          .rank = sp.rank,
          .group_size = cfg.group_size,
          .outer_iters = cfg.int4_opts.iters,
          .damping = cfg.int4_opts.damping,
          .smooth_alpha = cfg.int4_opts.alpha,
          .compute_baseline = false,
      };
      const auto res = hess_eng->calibrate_int4_layer(l.values, d_x_rms, d_h_f64, sp.rows, sp.cols, hcfg, l.stream);
      return emit_host(l, sp,
                       {vec_bytes(res.q_weight), vec_bytes(res.w_scale), {}, vec_bytes(res.smooth_scale),
                        vec_bytes(res.lora_up), vec_bytes(res.lora_down), sp.rank, cfg.group_size},
                       out_mem, writer);
    }
    const linear::hessian_gptq::Nvfp4Config hcfg{
        .rank = cfg.max_rank,
        .outer_iters = cfg.max_rank > 0 ? 2 : 1,
        .damping = 0.01,
        .smooth_alpha = 0.5f,
        .use_smooth = true,
        .hadamard16 = (cfg.hadamard == linear::nvfp4::k_block_elems),
        .group_actorder = true,
        .compute_baseline = false,
    };
    const auto res = hess_eng->calibrate_nvfp4_layer(l.values, d_x_rms, d_h_f64, sp.rows, sp.cols, hcfg, l.stream);
    return emit_host(l, sp,
                     {vec_bytes(res.q_weight), vec_bytes(res.block_scale),
                      std::as_bytes(std::span<const float>(&res.global_scale, 1)), vec_bytes(res.smooth_scale),
                      cfg.max_rank > 0 ? vec_bytes(res.lora_up) : std::span<const std::byte>{},
                      cfg.max_rank > 0 ? vec_bytes(res.lora_down) : std::span<const std::byte>{}, cfg.max_rank,
                      linear::nvfp4::k_block_elems},
                     out_mem, writer);
  }

  linear::Weight calibrate_fast(detail::Load& l, const quant::LinearSpec& sp, int layer_idx, void* out_mem,
                                SafetensorsStreamWriter& writer) {
    if (!cfg.is_nvfp4()) {
      const int lr = sp.rank > 0 ? sp.rank : cfg.max_rank;
      linear::Weight out = linear::int4::place_weight(out_mem, sp.rows, sp.cols, sp.rank, cfg.group_size);
      const auto raw = int4_cal->calibrate_layer(l.values, d_x_rms, sp.rows, sp.cols, layer_idx, out, l.stream);
      writer.write_dev(raw.q_weight, std::size_t(sp.rows) * (sp.cols / 2), l.stream);
      writer.write_dev(raw.w_scale_nk, std::size_t(sp.rows) * (sp.cols / cfg.group_size) * 2, l.stream);
      writer.write_dev(raw.lora_up, std::size_t(sp.rows) * lr * 2, l.stream);
      writer.write_dev(raw.lora_down_raw, std::size_t(lr) * sp.cols * 2, l.stream);
      writer.write_dev(raw.smooth_scale, std::size_t(sp.cols) * 2, l.stream);
      return out;
    }
    const linear::Weight nv_w = linear::nvfp4::place_weight(out_mem, sp.rows, sp.cols, cfg.hadamard, true, cfg.max_rank);
    linear::nvfp4::calibrate_weight(l.values, d_x_rms, nv_w, l.stream, cfg.max_rank > 0 ? stage.d_ld : nullptr);
    linear::nvfp4::unpack_weight_scales(nv_w.block_scale, static_cast<std::uint8_t*>(stage.d_ws), sp.rows, sp.cols,
                                        l.stream);
    writer.write_dev(nv_w.codes, std::size_t(sp.rows) * (sp.cols / 2), l.stream);
    writer.write_dev(stage.d_ws, std::size_t(sp.rows) * (sp.cols / linear::nvfp4::k_block_elems), l.stream);
    writer.write_dev(nv_w.scale, sizeof(float), l.stream);
    writer.write_dev(nv_w.smooth_scale, std::size_t(sp.cols) * sizeof(bf16), l.stream);
    if (cfg.max_rank > 0) {
      writer.write_dev(nv_w.lora_up, std::size_t(sp.rows) * cfg.max_rank * sizeof(bf16), l.stream);
      writer.write_dev(stage.d_ld, std::size_t(cfg.max_rank) * sp.cols * sizeof(bf16), l.stream);
    }
    return nv_w;
  }

  linear::Weight run_layer(detail::Load& l, const lora::Linear& lin, const quant::LinearSpec& sp, int layer_idx,
                           void* out_mem, SafetensorsStreamWriter& writer) {
    detail::load_folded_fp32(l, lin);
    const TensorView& act_v = expect_view(act_file, act_scales_path, sp.key, Dtype::bf16, {sp.cols});
    detail::upload(l, d_x_rms, act_v.data, act_v.bytes);
    return hess_eng ? calibrate_hessian(l, sp, out_mem, writer) : calibrate_fast(l, sp, layer_idx, out_mem, writer);
  }
};

struct OpenedCache {
  Safetensors file;
  std::vector<LayerPayload> views;
};

std::optional<OpenedCache> try_open_cache(QuantConfig& cfg, const CachePlan& cache,
                                          std::span<const quant::LinearSpec> specs) {
  std::optional<Safetensors> file = [&]() -> std::optional<Safetensors> {
    if (cfg.is_nvfp4()) {
      return quant::try_open_nvfp4_cache(cache.path, cfg.hadamard, cache.schema_tag,
                                         specs.size() * (cfg.max_rank > 0 ? 6 : 4), k_h3_probe_layer, k_h3_roots);
    }
    if (!std::filesystem::exists(cache.path)) return std::nullopt;
    try {
      return Safetensors(cache.path);
    } catch (const std::exception& err) {
      quant::detail::unlink_corrupt_cache(cfg.tag, cache.path, err.what());
      return std::nullopt;
    }
  }();
  if (!file) return std::nullopt;
  try {
    auto views = inspect_layers(cfg, *file, cache.path, specs);
    return OpenedCache{std::move(*file), std::move(views)};
  } catch (const std::exception& err) {
    file.reset();
    quant::detail::unlink_corrupt_cache(cfg.tag, cache.path, err.what());
    return std::nullopt;
  }
}

int load_from_views(const QuantConfig& cfg, Model& model, detail::Load& l, const std::filesystem::path& src_path,
                    Heap& scratch, const W4A4LoadOptions& opts, std::span<const quant::LinearSpec> specs,
                    std::span<const LayerPayload> views, std::size_t effective_budget_bytes,
                    Clock::time_point t_load_start, std::string_view label, std::string_view cache_key) {
  StagingBufs stage;
  for (const LayerPayload& v : views) {
    stage.ws_bytes = std::max(stage.ws_bytes, v.scale.size());
    stage.ld_bytes = std::max(stage.ld_bytes, v.lora_down.size());
    if (!cfg.is_nvfp4()) stage.sm_bytes = std::max(stage.sm_bytes, v.smooth.size());
  }
  const std::size_t tmp_bytes = stage.total_bytes() + (cfg.is_nvfp4() ? 0 : (std::size_t(8) << 20));
  const std::string progress_label = "load:" + src_path.filename().string();
  const int resident = detail::load_dit_blocks(
      model, l, scratch, effective_budget_bytes, tmp_bytes,
      [&](int i, int j) {
        const std::size_t idx = std::size_t(i) * 4 + j;
        return layer_weight_bytes(cfg, specs[idx], views[idx].rank, views[idx].group_size, !views[idx].smooth.empty());
      },
      [&](int) { stage.alloc(scratch); },
      [&](int, int, std::size_t idx) {
        const LayerPayload& v = views[idx];
        return upload_layer(l, cfg, specs[idx], v, stage,
                            l.alloc(layer_weight_bytes(cfg, specs[idx], v.rank, v.group_size, !v.smooth.empty())));
      },
      [&](int i) {
        report_progress(opts.on_calibrate, cfg.tag, "loading", i + 1, block_count, t_load_start, progress_label, false);
      });
  detail::drain_uploader(l);
  gpu::sync_setup(l.stream);
  const double secs = std::chrono::duration<double>(Clock::now() - t_load_start).count();
  const double gb = double(std::filesystem::file_size(src_path)) / 1e9;
  log_load_summary(cfg, label, src_path, cache_key, views, gb, secs, resident);
  return resident;
}

int load_quantized_blocks(quant::Format format, Model& model, detail::Load& l, Heap& scratch,
                          const std::filesystem::path& checkpoint, bool self_contained, const W4A4LoadOptions& opts,
                          const std::vector<lora::Linear>& linears, std::size_t effective_budget_bytes,
                          std::size_t blk_value_bytes, std::size_t blk_stage_bytes, std::size_t blk_factor_bytes,
                          Clock::time_point t_load_start) {
  QuantConfig cfg = QuantConfig::make(format, opts);
  const auto specs = build_block_specs(linears, cfg);
  if (self_contained) {
    const auto views = inspect_layers(cfg, l.file, checkpoint, specs);
    return load_from_views(cfg, model, l, checkpoint, scratch, opts, specs, views, effective_budget_bytes, t_load_start,
                           cfg.is_nvfp4() ? "loaded" : "self-contained", {});
  }

  const auto t_cal = Clock::now();
  const bool is_image_model = !model.weights.has_audio && model.weights.pdd_steps > 1;
  const std::filesystem::path act_scales_path =
      quant::resolve_act_scales(opts.act_scales, checkpoint, is_image_model, nullptr);
  const CachePlan cache = resolve_cache_plan(cfg, checkpoint, l.stack, act_scales_path, opts);
  quant::sweep_stale_temps(cache.path.parent_path(), cfg.tag);

  if (auto hit = try_open_cache(cfg, cache, specs); hit) {
    return load_from_views(cfg, model, l, cache.path, scratch, opts, specs, hit->views, effective_budget_bytes,
                           t_load_start, "cache hit", cache.key);
  }

  CalibSession session(cfg, quant::layer_bounds(specs), opts.hessians_dir, act_scales_path, true);
  std::vector<TensorSpec> file_specs;
  append_layer_specs(cfg, specs, file_specs);
  SafetensorsStreamWriter writer(cache.path, file_specs, build_metadata(cfg, false, act_scales_path, cache.schema_tag));

  const int resident = detail::load_dit_blocks(
      model, l, scratch, effective_budget_bytes,
      session.scratch_bytes(blk_value_bytes + blk_stage_bytes + blk_factor_bytes),
      [&](int i, int j) {
        const quant::LinearSpec& sp = specs[std::size_t(i) * 4 + j];
        return layer_weight_bytes(cfg, sp, sp.rank, cfg.group_size, true);
      },
      [&](int r) {
        if (!opts.on_calibrate) log_cache_miss(cfg, cache.key, r);
        session.bind_scratch(l, scratch, blk_value_bytes, blk_stage_bytes, blk_factor_bytes);
      },
      [&](int, int, std::size_t idx) {
        const quant::LinearSpec& sp = specs[idx];
        void* out_mem = l.alloc(layer_weight_bytes(cfg, sp, sp.rank, cfg.group_size, true));
        return session.run_layer(l, linears[idx], sp, static_cast<int>(idx), out_mem, writer);
      },
      [&](int i) {
        report_progress(opts.on_calibrate, cfg.tag, "calibrating", i + 1, block_count, t_cal, cache.key, true);
      });

  writer.finish();
  detail::drain_uploader(l);
  gpu::sync_setup(l.stream);
  const double secs = std::chrono::duration<double>(Clock::now() - t_cal).count();
  const double gb = double(std::filesystem::file_size(cache.path)) / 1e9;
  log(cfg.tag, std::format("calibrated & cached (key={} · {:.2f} GB · {:.2f} s · {})", cache.key, gb, secs,
                           cache.path.string()));
  return resident;
}

void validate_export_source(const std::filesystem::path& checkpoint, const Safetensors& file, quant::Format target) {
  const bool is_nvfp4 = target == quant::Format::nvfp4;
  if (is_nvfp4 ? has_w4a4_blocks(file) : has_nvfp4_blocks(file)) {
    throw std::runtime_error(checkpoint.string() +
                             (is_nvfp4 ? ": cannot export NVFP4 from a W4A4 checkpoint; pass an INT8 or BF16 checkpoint"
                                       : ": cannot export W4A4 from an NVFP4 checkpoint; pass an INT8 or BF16 checkpoint"));
  }
  if (is_nvfp4 ? is_self_contained_nvfp4(file) : is_self_contained_w4a4(file)) {
    throw std::runtime_error(checkpoint.string() + (is_nvfp4 ? ": checkpoint is already a self-contained NVFP4 model"
                                                             : ": checkpoint is already a self-contained W4A4 model"));
  }
  if (is_nvfp4 ? has_nvfp4_blocks(file) : has_w4a4_blocks(file)) {
    throw std::runtime_error(checkpoint.string() +
                             (is_nvfp4 ? ": cannot export from an NVFP4 sidecar; pass the base INT8/BF16 checkpoint"
                                       : ": cannot export from a W4A4 sidecar; pass the base INT8/BF16 checkpoint"));
  }
}

void export_self_contained(quant::Format format, const std::filesystem::path& checkpoint, const lora::Stack& stack,
                           const std::filesystem::path& out_path, cudaStream_t stream, const W4A4LoadOptions& opts) {
  const auto t0 = Clock::now();
  const Safetensors file(checkpoint);
  validate_export_source(checkpoint, file, format);

  std::optional<Safetensors> overlay_owner;
  Heap dummy_heap;
  detail::Load l = detail::make_load(checkpoint, file, stack, dummy_heap, stream, opts.adapter_overlay, overlay_owner);
  const std::vector<lora::Linear> linears = model::linears();
  detail::ExportPrefix prefix = detail::prepare_export_prefix(l, linears, true);
  const std::filesystem::path act_scales_path =
      quant::resolve_act_scales(opts.act_scales, checkpoint, detail::is_image_checkpoint(file, l), nullptr);

  QuantConfig cfg = QuantConfig::make(format, opts);
  const auto specs = build_block_specs(linears, cfg);
  append_layer_specs(cfg, specs, prefix.specs);
  const std::string schema_tag = cfg.is_nvfp4() ? cfg.nvfp4_schema_tag(opts.hessians_dir.filename().string()) : std::string{};
  auto meta = build_metadata(cfg, true, act_scales_path, schema_tag);
  if (const auto it = file.metadata().find("config"); it != file.metadata().end())
    meta.emplace_back("config", it->second);
  SafetensorsStreamWriter writer(out_path, prefix.specs, meta);

  CalibSession session(cfg, quant::layer_bounds(specs), opts.hessians_dir, act_scales_path, false);
  std::size_t max_out_bytes = prefix.max_ref_bf16_bytes;
  if (!cfg.use_hess) {
    for (const quant::LinearSpec& sp : specs)
      max_out_bytes = std::max(max_out_bytes, layer_weight_bytes(cfg, sp, sp.rank, cfg.group_size, true));
  }
  Heap scratch;
  session.bind_scratch(l, scratch, prefix.max_value_bytes, prefix.max_stage_bytes, prefix.max_factor_bytes);
  void* d_out = max_out_bytes > 0 ? scratch.alloc(max_out_bytes, 256) : nullptr;
  detail::write_export_prefix(l, linears, prefix, d_out, writer);

  const std::string label = out_path.filename().string();
  const std::string_view verb = (!cfg.is_nvfp4() && cfg.use_hess) ? "exporting Full-Hessian" : "exporting";
  for (int i = 0; i < block_count; ++i) {
    for (int j = 0; j < 4; ++j) {
      const std::size_t idx = std::size_t(i) * 4 + j;
      (void)session.run_layer(l, linears[idx], specs[idx], static_cast<int>(idx), d_out, writer);
    }
    report_progress(opts.on_calibrate, cfg.tag, verb, i + 1, block_count, t0, label, true);
  }

  gpu::sync_setup(stream);
  writer.finish();
  const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
  const double gb = double(std::filesystem::file_size(out_path)) / 1e9;
  log_export_summary(cfg, out_path, act_scales_path, stack, gb, secs);
}

std::vector<std::string> verbatim_non_block_rel_names() {
  std::vector<std::string> names = {
      "adaln_t_table",
      "rope.inv_freq",
      "video_patch_proj.weight",
      "video_patch_proj.bias",
      "audio_patch_proj.weight",
      "audio_patch_proj.bias",
      "final_layer.norm.weight",
      "final_layer.adaln_proj.linear.weight",
      "final_layer.adaln_proj.linear.bias",
      "final_layer.video_out.weight",
      "final_layer.video_out.bias",
      "final_layer.audio_out.weight",
      "final_layer.audio_out.bias",
      "token_refiner.final_norm.weight",
      "condition_proj.bias",
  };
  for (int i = 0; i < refiner_block_count; ++i) {
    const std::string at = "token_refiner.blocks." + std::to_string(i) + ".";
    for (const char* s : {"norm1.weight", "norm2.weight", "attn.q_norm.weight", "attn.k_norm.weight"})
      names.push_back(at + s);
  }
  for (int i = 0; i < block_count; ++i) {
    const std::string at = "blocks." + std::to_string(i) + ".";
    for (const char* s : {"norm1.weight", "norm2.weight", "attn.q_norm.weight", "attn.k_norm.weight",
                          "adaln_proj.linear.weight", "adaln_proj.linear.bias"})
      names.push_back(at + s);
  }
  return names;
}

}

bool has_w4a4_blocks(const Safetensors& file) {
  return quant::has_quant_blocks(file, quant::Format::w4a4, k_h3_probe_layer, k_h3_roots);
}

bool is_self_contained_w4a4(const Safetensors& file) {
  return has_w4a4_blocks(file) && detail::has_non_block_tensors(file);
}

bool has_nvfp4_blocks(const Safetensors& file) {
  return quant::has_quant_blocks(file, quant::Format::nvfp4, k_h3_probe_layer, k_h3_roots);
}

bool is_self_contained_nvfp4(const Safetensors& file) {
  return has_nvfp4_blocks(file) && detail::has_non_block_tensors(file);
}

void export_self_contained_w4a4(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                const std::filesystem::path& out_path, cudaStream_t stream,
                                const W4A4LoadOptions& w4a4) {
  export_self_contained(quant::Format::w4a4, checkpoint, stack, out_path, stream, w4a4);
}

void export_self_contained_nvfp4(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                 const std::filesystem::path& out_path, cudaStream_t stream,
                                 const W4A4LoadOptions& opts) {
  export_self_contained(quant::Format::nvfp4, checkpoint, stack, out_path, stream, opts);
}

namespace detail {

HessianSource HessianSource::open(const std::filesystem::path& dir) {
  namespace fs = std::filesystem;
  HessianSource src;
  std::error_code ec;
  if (fs::is_regular_file(dir / "manifest.json", ec) && !ec) {
    src.video_dir = dir;
  } else if (fs::is_regular_file(dir / "video/manifest.json", ec) && !ec) {
    src.video_dir = dir / "video";
    if (fs::is_regular_file(dir / "audio/manifest.json", ec) && !ec) src.audio_dir = dir / "audio";
  } else {
    throw std::runtime_error("hessians: missing manifest.json in " + dir.string() +
                             " (expected block_00.bin..block_49.bin + manifest.json, or video/manifest.json)");
  }
  for (const auto& e : hessian::read_manifest(src.video_dir))
    src.video_entries.emplace(strip_diffusion_prefix(e.name), e);
  if (!src.audio_dir.empty()) {
    for (const auto& e : hessian::read_manifest(src.audio_dir))
      src.audio_entries.emplace(strip_diffusion_prefix(e.name), e);
  }
  return src;
}

std::vector<float> HessianSource::load_tri(std::string_view layer_prefix, int expected_dim) const {
  const std::string key(layer_prefix);
  const auto vit = video_entries.find(key);
  if (vit == video_entries.end())
    throw std::runtime_error("hessians: missing layer '" + key + "' in " + video_dir.string());
  if (vit->second.dim != expected_dim) {
    throw std::runtime_error("hessians: dim mismatch for '" + key + "' (got " + std::to_string(vit->second.dim) +
                             ", expected " + std::to_string(expected_dim) + ")");
  }
  std::vector<float> v_tri = hessian::load_upper_tri(video_dir, vit->second);
  if (const auto ait = audio_entries.find(key); ait != audio_entries.end() && ait->second.dim == expected_dim) {
    constexpr float k_av_hessian_lambda = 0.15f;
    const std::vector<float> a_tri = hessian::load_upper_tri(audio_dir, ait->second);
    std::vector<float> blended;
    hessian::blend_audio_video_hessian(v_tri, a_tri, expected_dim, k_av_hessian_lambda, blended, true);
    return blended;
  }
  return v_tri;
}

bool is_image_checkpoint(const Safetensors& file, const Load& l) {
  if (has_tensor(l, "audio_patch_proj.weight")) return false;
  const auto cfg_it = file.metadata().find("config");
  const std::string_view cfg_json =
      cfg_it != file.metadata().end() ? std::string_view(cfg_it->second) : std::string_view{};
  std::int64_t vh_rows = 0;
  if (has_tensor(l, "final_layer.video_out.weight")) {
    const ResolvedTensor vh_res = resolve_tensor(l, "final_layer.video_out.weight", false);
    const TensorView& vh_v = vh_res.file->at(vh_res.name);
    if (vh_v.shape.size() == 2) vh_rows = vh_v.shape[0];
  }
  return parse_pdd_config(cfg_json, vh_rows).steps > 1;
}

std::filesystem::path resolve_act_scales(const std::filesystem::path& explicit_path,
                                         const std::filesystem::path& checkpoint, bool is_image_model,
                                         bool* used_fallback) {
  return quant::resolve_act_scales(explicit_path, checkpoint, is_image_model, used_fallback);
}

std::string build_calib_cache_key(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                  const std::filesystem::path& act_scales_path,
                                  const std::filesystem::path& adapter_overlay, std::string_view tag_override,
                                  const linear::int4::CalibrateOptions* opts_override) {
  return quant::build_cache_key(checkpoint, stack, act_scales_path, adapter_overlay, tag_override, opts_override);
}

std::string nvfp4_cache_tag(int hadamard, int svd_rank, int schema_version, std::string_view calibration) {
  return quant::nvfp4_cache_tag(hadamard, svd_rank, schema_version, calibration);
}

std::string build_nvfp4_cache_key(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                  const std::filesystem::path& act_scales_path,
                                  const std::filesystem::path& adapter_overlay, int hadamard, int svd_rank,
                                  int schema_version, std::string_view calibration) {
  return quant::build_nvfp4_cache_key(checkpoint, stack, act_scales_path, adapter_overlay, hadamard, svd_rank,
                                      schema_version, calibration);
}

std::optional<Safetensors> try_open_nvfp4_cache(const std::filesystem::path& cache_path, int expected_hadamard,
                                                std::string_view expected_cache_tag, std::size_t expected_tensors) {
  return quant::try_open_nvfp4_cache(cache_path, expected_hadamard, expected_cache_tag, expected_tensors,
                                     k_h3_probe_layer, k_h3_roots);
}

std::size_t sweep_stale_nvfp4_temps(const std::filesystem::path& cache_dir) noexcept {
  return quant::sweep_stale_temps(cache_dir, "nvfp4");
}

ExportPrefix prepare_export_prefix(const Load& l, const std::vector<lora::Linear>& linears, bool inspect_blocks) {
  ExportPrefix out;
  const std::size_t block_linear_count = std::size_t(block_count) * 4;
  for (std::size_t i = 0; i < linears.size(); ++i) {
    if (!inspect_blocks && i < block_linear_count) continue;
    const lora::Linear& lin = linears[i];
    const linear::Format stored = check_linear(l, lin);
    const std::size_t vbytes = std::size_t(lin.rows) * lin.cols * sizeof(float);
    const std::size_t sbytes = linear::weight_bytes(stored, lin.rows, lin.cols);
    const std::size_t fbytes = lora::factor_bytes(l.stack, lora::Apply::fold, lin.key);
    if (i < block_linear_count || fbytes > 0 || stored != linear::Format::bf16) {
      out.max_value_bytes = std::max(out.max_value_bytes, vbytes);
      out.max_stage_bytes = std::max(out.max_stage_bytes, sbytes);
      out.max_factor_bytes = std::max(out.max_factor_bytes, fbytes);
      if (i >= block_linear_count)
        out.max_ref_bf16_bytes = std::max(out.max_ref_bf16_bytes, std::size_t(lin.rows) * lin.cols * sizeof(bf16));
    }
  }

  const std::vector<std::string> verbatim_rel = verbatim_non_block_rel_names();
  out.verbatim.reserve(verbatim_rel.size());
  out.specs.reserve(verbatim_rel.size() + (linears.size() - block_linear_count));
  for (const std::string& rel : verbatim_rel) {
    ResolvedTensor res = resolve_tensor(l, rel);
    if (!res.file->has(res.name) &&
        (rel.starts_with("audio_patch_proj.") || rel.starts_with("final_layer.audio_out.")))
      continue;
    const TensorView& v = res.file->at(res.name);
    out.specs.push_back({std::string(root) + rel, dtype_name(v.dtype), v.shape, v.bytes});
    out.verbatim.push_back(std::move(res));
  }
  for (std::size_t i = block_linear_count; i < linears.size(); ++i) {
    const lora::Linear& lin = linears[i];
    out.specs.push_back({"model." + lin.key + ".weight", "BF16", {lin.rows, lin.cols},
                         std::uint64_t(lin.rows) * lin.cols * sizeof(bf16)});
  }
  return out;
}

void write_export_prefix(Load& l, const std::vector<lora::Linear>& linears, const ExportPrefix& prefix, void* d_ref_out,
                         SafetensorsStreamWriter& writer) {
  for (const ResolvedTensor& res : prefix.verbatim) {
    const TensorView& v = res.file->at(res.name);
    writer.write_host(v.data, v.bytes);
  }
  const std::size_t block_linear_count = std::size_t(block_count) * 4;
  for (std::size_t i = block_linear_count; i < linears.size(); ++i) {
    const lora::Linear& lin = linears[i];
    const linear::Format stored = check_linear(l, lin);
    const std::string rel = strip_diffusion_prefix(lin.key);
    const bool is_patched = lora::factor_bytes(l.stack, lora::Apply::fold, lin.key) > 0;
    if (!is_patched && stored == linear::Format::bf16) {
      const ResolvedTensor res = resolve_tensor(l, rel + ".weight");
      const TensorView& v = res.file->at(res.name);
      if (v.dtype == Dtype::bf16) {
        writer.write_host(v.data, v.bytes);
      } else {
        const std::size_t count = std::size_t(lin.rows) * lin.cols;
        std::vector<bf16> conv(count);
        read_into(*res.file, res.name, conv.data(), count);
        writer.write_host(conv.data(), count * sizeof(bf16));
      }
    } else {
      load_folded_fp32(l, lin);
      const linear::Weight dev_out = wrap_weight(d_ref_out, linear::Format::bf16, lin.rows, lin.cols);
      linear::quantize_weight(linear::Format::bf16, l.values,
                              is_patched ? std::optional<std::uint64_t>(lora::seed_of(lin.key)) : std::nullopt,
                              dev_out, l.stream);
      writer.write_dev(dev_out.codes, std::size_t(lin.rows) * lin.cols * sizeof(bf16), l.stream);
    }
  }
}

int load_w4a4_blocks(Model& model, Load& l, Heap& scratch, const std::filesystem::path& checkpoint, bool self_contained,
                     const W4A4LoadOptions& w4a4, const std::vector<lora::Linear>& linears,
                     std::size_t effective_budget_bytes, std::size_t blk_value_bytes, std::size_t blk_stage_bytes,
                     std::size_t blk_factor_bytes, Clock::time_point t_load_start) {
  return load_quantized_blocks(quant::Format::w4a4, model, l, scratch, checkpoint, self_contained, w4a4, linears,
                               effective_budget_bytes, blk_value_bytes, blk_stage_bytes, blk_factor_bytes, t_load_start);
}

int load_nvfp4_blocks(Model& model, Load& l, Heap& scratch, const std::filesystem::path& checkpoint,
                      bool self_contained, const W4A4LoadOptions& opts, const std::vector<lora::Linear>& linears,
                      std::size_t effective_budget_bytes, std::size_t blk_value_bytes, std::size_t blk_stage_bytes,
                      std::size_t blk_factor_bytes, Clock::time_point t_load_start) {
  return load_quantized_blocks(quant::Format::nvfp4, model, l, scratch, checkpoint, self_contained, opts, linears,
                               effective_budget_bytes, blk_value_bytes, blk_stage_bytes, blk_factor_bytes, t_load_start);
}

}

}
