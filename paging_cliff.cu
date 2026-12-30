// paging_cliff.cu — unified-memory oversubscription phase-diagram probe (Thor, sm_110a)
// Measures GPU streaming write + read/verify bandwidth on cudaMallocManaged buffers of
// sizes that cross the free physical pool. Variants: gpu_first (pages faulted by GPU)
// and cpu_first (pages touched by CPU before GPU access). Correctness is an exact
// bitwise pattern verify (index -> pattern) so silent-swap corruption is detectable.
//
// Build: nvcc -O3 -arch=sm_110a -o paging_cliff paging_cliff.cu
// Usage: ./paging_cliff --bytes N --variant gpu_first|cpu_first [--seed 12345] [--reps 2]

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <ctime>
#include <string>
#include <vector>
#include <thread>
#include <fstream>
#include <sstream>
#include <unistd.h>

static double now_ms() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

struct MemInfo {
  double mem_total_kb = -1, mem_available_kb = -1, mem_free_kb = -1,
         swap_total_kb = -1, swap_free_kb = -1, cached_kb = -1;
};

static MemInfo read_meminfo() {
  MemInfo m;
  std::ifstream f("/proc/meminfo");
  std::string line;
  while (std::getline(f, line)) {
    unsigned long long v = 0;
    if (sscanf(line.c_str(), "MemTotal: %llu kB", &v) == 1) m.mem_total_kb = v;
    else if (sscanf(line.c_str(), "MemAvailable: %llu kB", &v) == 1) m.mem_available_kb = v;
    else if (sscanf(line.c_str(), "MemFree: %llu kB", &v) == 1) m.mem_free_kb = v;
    else if (sscanf(line.c_str(), "SwapTotal: %llu kB", &v) == 1) m.swap_total_kb = v;
    else if (sscanf(line.c_str(), "SwapFree: %llu kB", &v) == 1) m.swap_free_kb = v;
    else if (sscanf(line.c_str(), "Cached: %llu kB", &v) == 1) m.cached_kb = v;
  }
  return m;
}

static double read_loadavg(int *running_threads = nullptr) {
  std::ifstream f("/proc/loadavg");
  std::string s; double a = -1, b = -1, c = -1; int rt = -1;
  if (f >> a >> b >> c >> rt) { if (running_threads) *running_threads = rt; return a; }
  return -1;
}

// Deterministic per-index pattern (exact, integer). 32-bit lane value.
__host__ __device__ __forceinline__ unsigned int pattern(unsigned long long i, unsigned int seed) {
  unsigned long long x = i * 0x9e3779b97f4a7c15ULL + (unsigned long long)seed * 0x100000001b3ULL;
  x ^= x >> 29;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 32;
  return (unsigned int)x;
}
// SIMPLER cheap variant? use this one; ~3 multiplies per 4 bytes, memory-bandwidth bound.

__global__ void fill_pattern_kernel(unsigned int *a, unsigned long long n, unsigned int seed) {
  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
  for (; i < n; i += stride) a[i] = pattern(i, seed);
}

__global__ void verify_pattern_kernel(const unsigned int *a, unsigned long long n,
                                      unsigned int seed, unsigned long long *mismatches,
                                      unsigned long long *first_bad) {
  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
  unsigned long long local = 0;
  unsigned long long fb = 0xFFFFFFFFFFFFFFFFULL;
  for (; i < n; i += stride) {
    unsigned int exp = pattern(i, seed);
    if (a[i] != exp) {
      local++;
      if (i < fb) fb = i;
    }
  }
  if (local) {
    atomicAdd(mismatches, local);
    atomicMin(first_bad, fb);
  }
}

static void cpu_fill(unsigned int *a, unsigned long long n, unsigned int seed) {
  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 1;
  unsigned nth = hw > 14 ? 14 : hw;
  std::vector<std::thread> ts;
  for (unsigned t = 0; t < nth; t++) {
    unsigned long long beg = (n * t) / nth;
    unsigned long long end = (n * (t + 1)) / nth;
    ts.emplace_back([=]() {
      for (unsigned long long i = beg; i < end; i++) a[i] = pattern(i, seed);
    });
  }
  for (auto &th : ts) th.join();
}

// Returns true if a CUDA call failed; prints error into err.
#define JSON_ESC(s) s

int main(int argc, char **argv) {
  unsigned long long bytes = 0;
  const char *variant = "gpu_first";
  unsigned int seed = 12345;
  int reps = 2;
  const char *tag = "sweep";
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--bytes") && i + 1 < argc) bytes = strtoull(argv[++i], nullptr, 10);
    else if (!strcmp(argv[i], "--variant") && i + 1 < argc) variant = argv[++i];
    else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = (unsigned int)strtoul(argv[++i], nullptr, 10);
    else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--tag") && i + 1 < argc) tag = argv[++i];
  }
  if (bytes == 0) { fprintf(stderr, "need --bytes\n"); return 2; }
  if (bytes % 4 != 0) bytes &= ~3ULL;
  unsigned long long n = bytes / 4;
  bool cpu_first = !strcmp(variant, "cpu_first");
  bool gpu_first = !strcmp(variant, "gpu_first");
  if (!cpu_first && !gpu_first) { fprintf(stderr, "bad variant\n"); return 2; }

  MemInfo mem0 = read_meminfo();
  double load0 = read_loadavg();

  int dev = 0;
  cudaSetDevice(dev);
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, dev);
  int clockRate = 0, memClockRate = 0, smCount = 0, concurrentManagedAccess = 0,
      unifiedAddressing = 0, managedMemory = 0, pageableMemoryAccess = 0;
  cudaDeviceGetAttribute(&clockRate, cudaDevAttrClockRate, dev);
  cudaDeviceGetAttribute(&memClockRate, cudaDevAttrMemoryClockRate, dev);
  cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, dev);
  cudaDeviceGetAttribute(&concurrentManagedAccess, cudaDevAttrConcurrentManagedAccess, dev);
  cudaDeviceGetAttribute(&unifiedAddressing, cudaDevAttrUnifiedAddressing, dev);
  cudaDeviceGetAttribute(&managedMemory, cudaDevAttrManagedMemory, dev);
  cudaDeviceGetAttribute(&pageableMemoryAccess, cudaDevAttrPageableMemoryAccess, dev);

  size_t cudaFree0 = 0, cudaTotal0 = 0;
  cudaError_t e = cudaMemGetInfo(&cudaFree0, &cudaTotal0);

  printf("{\"tag\":\"%s\",\"variant\":\"%s\",\"bytes\":%llu,\"n\":%llu,\"seed\":%u,"
         "\"load0\":%.2f,"
         "\"device\":\"%s\",\"sm\":%d,\"cc\":\"%d.%d\",\"clock_khz\":%d,\"mem_clock_khz\":%d,"
         "\"concurrent_managed\":%d,\"unified_addr\":%d,\"managed_mem\":%d,\"pageable_mem\":%d,"
         "\"cuda_free_before\":%zu,\"cuda_total\":%zu,"
         "\"meminfo0\":{\"available_kb\":%.0f,\"free_kb\":%.0f,\"total_kb\":%.0f,\"swap_free_kb\":%.0f,\"swap_total_kb\":%.0f,\"cached_kb\":%.0f},",
         tag, variant, bytes, n, seed, load0, prop.name, smCount, prop.major, prop.minor,
         clockRate, memClockRate, concurrentManagedAccess, unifiedAddressing, managedMemory,
         pageableMemoryAccess, cudaFree0, cudaTotal0,
         mem0.mem_available_kb, mem0.mem_free_kb, mem0.mem_total_kb,
         mem0.swap_free_kb, mem0.swap_total_kb, mem0.cached_kb);

  int rt = 0; read_loadavg(&rt);
  printf("\"threads_rt\":%d,", rt);

  // ---- allocate ----
  unsigned int *ptr = nullptr;
  double t0 = now_ms();
  e = cudaMallocManaged(&ptr, bytes);
  double t1 = now_ms();
  const char *alloc_err = cudaGetErrorString(e);
  MemInfo mem_alloc = read_meminfo();
  printf("\"alloc_ms\":%.2f,\"alloc_err\":\"%s\","
         "\"mem_after_alloc\":{\"available_kb\":%.0f,\"swap_free_kb\":%.0f},"
         "\"phases\":[",
         t1 - t0, alloc_err, mem_alloc.mem_available_kb, mem_alloc.swap_free_kb);
  if (e != cudaSuccess) {
    printf("],\"ok\":false,\"freed\":false}\n");
    return 1;
  }

  unsigned long long *d_mis = nullptr; unsigned long long *d_fb = nullptr;
  cudaMalloc(&d_mis, sizeof(unsigned long long));
  cudaMalloc(&d_fb, sizeof(unsigned long long));

  bool first_phase = true;
  auto sep = [&]() { if (!first_phase) printf(","); first_phase = false; };
  bool all_ok = true;

  auto launch_fill = [&](int rep) -> bool {
    const int block = 256;
    unsigned long long want = (n + block - 1) / block;
    int grid = (int)(want > 1024 ? 1024 : want);
    if (grid < 1) grid = 1;
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    fill_pattern_kernel<<<grid, block>>>(ptr, n, seed);
    cudaEventRecord(b);
    cudaError_t se = cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    cudaError_t le = cudaGetLastError();
    if (se != cudaSuccess) le = se;
    cudaEventDestroy(a); cudaEventDestroy(b);
    sep();
    printf("{\"name\":\"gpu_write\",\"rep\":%d,\"ms\":%.3f,\"gbps\":%.3f,\"err\":\"%s\"}",
           rep, ms, ms > 0 ? (bytes / (ms / 1000.0)) / 1e9 : 0.0, cudaGetErrorString(le));
    if (le != cudaSuccess) all_ok = false;
    fprintf(stderr, "[%s %s] gpu_write rep=%d ms=%.1f gbps=%.1f err=%s\n",
            tag, variant, rep, ms, ms > 0 ? (bytes / (ms / 1000.0)) / 1e9 : 0.0, cudaGetErrorString(le));
    return le == cudaSuccess;
  };

  auto launch_verify = [&](int rep) -> bool {
    cudaMemset(d_mis, 0, sizeof(unsigned long long));
    cudaMemset(d_fb, 0xFF, sizeof(unsigned long long));
    const int block = 256;
    unsigned long long want = (n + block - 1) / block;
    int grid = (int)(want > 1024 ? 1024 : want);
    if (grid < 1) grid = 1;
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    verify_pattern_kernel<<<grid, block>>>(ptr, n, seed, d_mis, d_fb);
    cudaEventRecord(b);
    cudaError_t se = cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    cudaError_t le = cudaGetLastError();
    if (se != cudaSuccess) le = se;
    cudaEventDestroy(a); cudaEventDestroy(b);
    unsigned long long hmis = 0, hfb = 0;
    cudaError_t ce = cudaSuccess;
    if (le == cudaSuccess) {
      ce = cudaMemcpy(&hmis, d_mis, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
      if (ce == cudaSuccess) cudaMemcpy(&hfb, d_fb, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
      if (ce != cudaSuccess) le = ce;
    }
    sep();
    printf("{\"name\":\"gpu_read_verify\",\"rep\":%d,\"ms\":%.3f,\"gbps\":%.3f,"
           "\"mismatches\":%llu,\"first_bad\":%s,\"err\":\"%s\"}",
           rep, ms, ms > 0 ? (bytes / (ms / 1000.0)) / 1e9 : 0.0,
           hmis, (hmis > 0 ? std::to_string(hfb).c_str() : "null"), cudaGetErrorString(le));
    if (le != cudaSuccess || hmis != 0) all_ok = false;
    fprintf(stderr, "[%s %s] gpu_read_verify rep=%d ms=%.1f gbps=%.1f mismatches=%llu err=%s\n",
            tag, variant, rep, ms, ms > 0 ? (bytes / (ms / 1000.0)) / 1e9 : 0.0, hmis, cudaGetErrorString(le));
    return le == cudaSuccess && hmis == 0;
  };

  if (cpu_first) {
    double c0 = now_ms();
    cpu_fill(ptr, n, seed);
    double c1 = now_ms();
    MemInfo mc = read_meminfo();
    sep();
    printf("{\"name\":\"cpu_touch\",\"rep\":0,\"ms\":%.3f,\"gbps\":%.3f,\"mem_available_kb\":%.0f}",
           c1 - c0, c1 > c0 ? (bytes / ((c1 - c0) / 1000.0)) / 1e9 : 0.0, mc.mem_available_kb);
    fprintf(stderr, "[%s %s] cpu_touch ms=%.1f gbps=%.1f\n", tag, variant, c1 - c0,
            c1 > c0 ? (bytes / ((c1 - c0) / 1000.0)) / 1e9 : 0.0);
    for (int r = 0; r < reps; r++) {
      if (!launch_verify(r)) break;
    }
    for (int r = 0; r < reps; r++) {
      if (!launch_fill(r)) break;
      if (!launch_verify(r + 100)) break; // verify after GPU overwrite
    }
  } else {
    for (int r = 0; r < reps; r++) {
      if (!launch_fill(r)) break;
      if (!launch_verify(r)) break;
    }
  }

  cudaFree(d_mis); cudaFree(d_fb);
  double f0 = now_ms();
  cudaError_t fe = cudaFree(ptr);
  double f1 = now_ms();
  MemInfo mem_after = read_meminfo();
  printf("],\"free_ms\":%.2f,\"free_err\":\"%s\",\"mem_after_free\":{\"available_kb\":%.0f,\"swap_free_kb\":%.0f},"
         "\"ok\":%s}\n",
         f1 - f0, cudaGetErrorString(fe), mem_after.mem_available_kb, mem_after.swap_free_kb,
         all_ok ? "true" : "false");
  fflush(stdout);
  fflush(stderr);
  _exit(all_ok ? 0 : 3); // skip CUDA teardown: can block for minutes after a faulted large managed alloc
}
