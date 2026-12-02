#include "core/scalar_type.hpp"

#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

namespace marlin {
struct thread_config_t {
  int thread_k;
  int thread_n;
  int num_threads;
};
struct exec_config_t {
  int blocks_per_sm;
  thread_config_t tb_cfg;
};

namespace {
using vllm::ScalarType;
using Dispatch = exec_config_t (*)(const ScalarType&, const ScalarType&,
    const ScalarType&, const ScalarType&, int, int, int, int, bool,
    int, int, bool, bool, int, int, int);
using IsValid = bool (*)(const thread_config_t&, int, int, int, int, int,
    int, int, bool, int, int);
using Kernel = void (*)();
using SelectKernel = Kernel (*)(ScalarType, ScalarType, ScalarType, ScalarType,
    int, int, int, bool, bool, int, int, bool, int);

void* library() {
  static void* handle = [] {
    const char* path = std::getenv("MARLIN_PROBE_LIBRARY");
    void* handle = path ? dlopen(path, RTLD_LAZY | RTLD_NOLOAD) : nullptr;
    if (!handle) {
      std::fprintf(stderr, "Could not find loaded Marlin library: %s\n", dlerror());
      std::abort();
    }
    return handle;
  }();
  return handle;
}

template <typename T>
T symbol(const char* name) {
  void* address = dlsym(library(), name);
  if (!address) {
    std::fprintf(stderr, "Missing Marlin symbol %s\n", name);
    std::abort();
  }
  return reinterpret_cast<T>(address);
}

thread_config_t override_cfg{-1, -1, -1};
bool log_shapes = false;
thread_config_t last_default{-1, -1, -1};
int last_override_accepted = 0;
long calls = 0;
}  // namespace

extern "C" void marlin_probe_set(int k, int n, int threads, int logging) {
  override_cfg = {k, n, threads};
  log_shapes = logging != 0;
  last_override_accepted = 0;
  calls = 0;
}

extern "C" int marlin_probe_accepted() { return last_override_accepted; }
extern "C" long marlin_probe_calls() { return calls; }
extern "C" void marlin_probe_default(int* out) {
  out[0] = last_default.thread_k;
  out[1] = last_default.thread_n;
  out[2] = last_default.num_threads;
}

exec_config_t determine_exec_config(const ScalarType& a, const ScalarType& b,
    const ScalarType& c, const ScalarType& s, int m, int n, int k,
    int m_blocks, bool m_block_size_8, int bits, int group, bool zp,
    bool float_zp, int stages, int max_smem, int sms) {
  static Dispatch original = symbol<Dispatch>(
      "_ZN6marlin21determine_exec_configERKN4vllm10ScalarTypeES3_S3_S3_iiiibiibbiii");
  ++calls;
  exec_config_t baseline = original(a, b, c, s, m, n, k, m_blocks,
      m_block_size_8, bits, group, zp, float_zp, stages, max_smem, sms);
  last_default = baseline.tb_cfg;
  if (log_shapes) {
    std::fprintf(stderr, "MARLIN_SHAPE,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
        m, k, n, bits, group, zp, baseline.tb_cfg.thread_k,
        baseline.tb_cfg.thread_n, baseline.tb_cfg.num_threads, stages, sms);
  }
  if (override_cfg.thread_k == -1) return baseline;

  static IsValid is_valid = symbol<IsValid>(
      "_ZN6marlin15is_valid_configERKNS_15thread_config_tEiiiiiiibii");
  static SelectKernel select = symbol<SelectKernel>(
      "_ZN6marlin17get_marlin_kernelEN4vllm10ScalarTypeES1_S1_S1_iiibbiibi");
  const auto& cfg = override_cfg;
  if (!is_valid(cfg, m_blocks, m, n, k, bits, group, zp, float_zp, stages,
      max_smem - 512)) {
    return baseline;
  }
  int group_blocks = group == -1 ? -1 : group / 16;
  Kernel candidate = select(a, b, c, s, m_blocks, cfg.thread_n / 16,
      cfg.thread_k / 16, m_block_size_8, zp, group_blocks, cfg.num_threads,
      float_zp, stages);
  Kernel missing = select(a, b, c, s, m_blocks, cfg.thread_n / 16,
      cfg.thread_k / 16, m_block_size_8, zp, group_blocks, cfg.num_threads,
      float_zp, -1);
  if (candidate == missing) return baseline;
  // The host can subsequently override a tile for small problem widths.
  // The benchmark also verifies the actual launch name and block size.
  last_override_accepted = 1;
  return {1, cfg};
}
}  // namespace marlin
