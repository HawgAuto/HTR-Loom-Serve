#include "fullbox_routed_partition.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace htr;

struct RefOut {
  int G_lg = 0, G_sm = 0, gpu_slots = 0;
  std::vector<int> npu_eids;
  std::vector<int32_t> npu_slots;
  std::vector<int32_t> grp_e, grp_off, grp_cnt, sorted;
  int32_t num_grp[2] = {0, 0};
};

// Exact reference matching original std::vector bucketer in ernie55_engine.cpp
static RefOut run_reference(const std::vector<int32_t>& eids, int E, int max_chunks, int sm_base) {
  const int nslots = static_cast<int>(eids.size());
  RefOut out;
  out.grp_e.assign(static_cast<size_t>(sm_base + E + 64), -1);
  out.grp_off.assign(static_cast<size_t>(sm_base + E + 64), -1);
  out.grp_cnt.assign(static_cast<size_t>(sm_base + E + 64), -1);
  out.sorted.assign(static_cast<size_t>(nslots), -1);

  std::vector<std::vector<int32_t>> buckets(static_cast<size_t>(E));
  for (int s = 0; s < nslots; ++s) {
    int e = eids[static_cast<size_t>(s)];
    if (e >= 0 && e < E) buckets[static_cast<size_t>(e)].push_back(s);
  }
  std::vector<int> hot_e;
  for (int e = 0; e < E; ++e) {
    if (buckets[static_cast<size_t>(e)].size() >= 256) hot_e.push_back(e);
  }
  std::stable_sort(hot_e.begin(), hot_e.end(), [&](int a, int b) {
    return buckets[static_cast<size_t>(a)].size() > buckets[static_cast<size_t>(b)].size();
  });

  std::vector<size_t> stolen_off(static_cast<size_t>(E), 0);
  for (int e : hot_e) {
    size_t sz = buckets[static_cast<size_t>(e)].size();
    size_t off = 0;
    while (off + 256 <= sz && static_cast<int>(out.npu_eids.size()) < max_chunks) {
      out.npu_eids.push_back(e);
      out.npu_slots.insert(out.npu_slots.end(),
                           buckets[static_cast<size_t>(e)].begin() + off,
                           buckets[static_cast<size_t>(e)].begin() + off + 256);
      off += 256;
    }
    stolen_off[static_cast<size_t>(e)] = off;
    if (static_cast<int>(out.npu_eids.size()) >= max_chunks) break;
  }

  int cur_off = 0;
  for (int e = 0; e < E; ++e) {
    const auto& b = buckets[static_cast<size_t>(e)];
    for (size_t i = stolen_off[static_cast<size_t>(e)]; i < b.size(); i += 128) {
      int cnt = static_cast<int>(std::min<size_t>(128, b.size() - i));
      for (int c = 0; c < cnt; ++c) out.sorted[static_cast<size_t>(cur_off + c)] = b[i + static_cast<size_t>(c)];
      if (cnt > 64) {
        out.grp_e[static_cast<size_t>(out.G_lg)] = e;
        out.grp_off[static_cast<size_t>(out.G_lg)] = cur_off;
        out.grp_cnt[static_cast<size_t>(out.G_lg)] = cnt;
        ++out.G_lg;
      } else {
        out.grp_e[static_cast<size_t>(sm_base + out.G_sm)] = e;
        out.grp_off[static_cast<size_t>(sm_base + out.G_sm)] = cur_off;
        out.grp_cnt[static_cast<size_t>(sm_base + out.G_sm)] = cnt;
        ++out.G_sm;
      }
      cur_off += cnt;
    }
  }
  out.gpu_slots = cur_off;
  for (size_t i = 0; i < out.npu_slots.size(); ++i) {
    out.sorted[static_cast<size_t>(cur_off) + i] = out.npu_slots[i];
  }
  out.num_grp[0] = out.G_lg;
  out.num_grp[1] = out.G_sm;
  return out;
}

static void verify_case(const char* name, const std::vector<int32_t>& eids, int max_chunks,
                        FullBoxRoutedPartitionScratch& sc, bool verbose = true) {
  const int E = 512;
  const int nslots = static_cast<int>(eids.size());
  const int max_g = std::min(512 + nslots / 128, std::max(1, nslots));
  const int sm_base = max_g;

  RefOut ref = run_reference(eids, E, max_chunks, sm_base);

  std::vector<int32_t> grp_e(static_cast<size_t>(sm_base + E + 64), -1);
  std::vector<int32_t> grp_off(static_cast<size_t>(sm_base + E + 64), -1);
  std::vector<int32_t> grp_cnt(static_cast<size_t>(sm_base + E + 64), -1);
  std::vector<int32_t> sorted(static_cast<size_t>(nslots), -1);
  int32_t num_grp[2] = {-1, -1};

  auto res = plan_fullbox_routed_partition(
      eids.data(), nslots, E, max_chunks, sm_base,
      grp_e.data(), grp_off.data(), grp_cnt.data(), sorted.data(), num_grp, sc);

  assert(res.G_lg == ref.G_lg);
  assert(res.G_sm == ref.G_sm);
  assert(res.gpu_slots == ref.gpu_slots);
  assert(num_grp[0] == ref.num_grp[0]);
  assert(num_grp[1] == ref.num_grp[1]);
  assert(sc.npu_eids == ref.npu_eids);
  assert(sc.npu_slots == ref.npu_slots);
  assert(grp_e == ref.grp_e);
  assert(grp_off == ref.grp_off);
  assert(grp_cnt == ref.grp_cnt);
  assert(sorted == ref.sorted);

  int valid_cnt = 0;
  for (int32_t e : eids) if (e >= 0 && e < E) ++valid_cnt;
  assert(res.gpu_slots + static_cast<int>(sc.npu_slots.size()) == valid_cnt);
  assert(static_cast<int>(sc.npu_slots.size()) == res.npu_chunks * 256);
  assert(res.npu_chunks <= max_chunks);

  std::vector<uint8_t> seen(static_cast<size_t>(nslots), 0);
  int gpu_covered = 0;
  for (int g = 0; g < res.G_lg; ++g) {
    int e = grp_e[static_cast<size_t>(g)];
    int off = grp_off[static_cast<size_t>(g)];
    int cnt = grp_cnt[static_cast<size_t>(g)];
    assert(cnt > 64 && cnt <= 128);
    assert(off >= 0 && off + cnt <= res.gpu_slots);
    for (int i = 0; i < cnt; ++i) {
      int32_t s = sorted[static_cast<size_t>(off + i)];
      assert(s >= 0 && s < nslots && eids[static_cast<size_t>(s)] == e);
      assert(seen[static_cast<size_t>(s)] == 0);
      seen[static_cast<size_t>(s)] = 1;
    }
    gpu_covered += cnt;
  }
  for (int g = 0; g < res.G_sm; ++g) {
    int e = grp_e[static_cast<size_t>(sm_base + g)];
    int off = grp_off[static_cast<size_t>(sm_base + g)];
    int cnt = grp_cnt[static_cast<size_t>(sm_base + g)];
    assert(cnt >= 1 && cnt <= 64);
    assert(off >= 0 && off + cnt <= res.gpu_slots);
    for (int i = 0; i < cnt; ++i) {
      int32_t s = sorted[static_cast<size_t>(off + i)];
      assert(s >= 0 && s < nslots && eids[static_cast<size_t>(s)] == e);
      assert(seen[static_cast<size_t>(s)] == 0);
      seen[static_cast<size_t>(s)] = 1;
    }
    gpu_covered += cnt;
  }
  assert(gpu_covered == res.gpu_slots);
  for (int c = 0; c < res.npu_chunks; ++c) {
    int e = sc.npu_eids[static_cast<size_t>(c)];
    for (int i = 0; i < 256; ++i) {
      int32_t s = sorted[static_cast<size_t>(res.gpu_slots + c * 256 + i)];
      assert(s == sc.npu_slots[static_cast<size_t>(c * 256 + i)]);
      assert(s >= 0 && s < nslots && eids[static_cast<size_t>(s)] == e);
      assert(seen[static_cast<size_t>(s)] == 0);
      seen[static_cast<size_t>(s)] = 1;
    }
  }
  for (int s = 0; s < nslots; ++s) {
    bool is_valid = (eids[static_cast<size_t>(s)] >= 0 && eids[static_cast<size_t>(s)] < E);
    assert((seen[static_cast<size_t>(s)] != 0) == is_valid);
  }
  if (verbose) {
    printf("[PASS] %s (nslots=%d, npu_chunks=%d, G_lg=%d, G_sm=%d, gpu_slots=%d)\n",
           name, nslots, res.npu_chunks, res.G_lg, res.G_sm, res.gpu_slots);
  }
}

int main() {
  FullBoxRoutedPartitionScratch sc;
  sc.reserve(40960, 16);

  {
    std::vector<int32_t> eids(40960);
    for (int i = 0; i < 40960; ++i) eids[static_cast<size_t>(i)] = i % 512;
    verify_case("all_cold_80_each", eids, 6, sc);
  }
  {
    std::vector<int32_t> eids;
    for (int i = 0; i < 255; ++i) eids.push_back(10);
    for (int i = 0; i < 256; ++i) eids.push_back(20);
    for (int i = 0; i < 257; ++i) eids.push_back(30);
    verify_case("boundary_255_256_257", eids, 6, sc);
    assert(sc.npu_eids.size() == 2 && sc.npu_eids[0] == 30 && sc.npu_eids[1] == 20);
  }
  {
    std::vector<int32_t> eids(800, 77);
    verify_case("multi_chunk_single_expert_800", eids, 6, sc);
    assert(sc.npu_eids.size() == 3);
  }
  {
    std::vector<int32_t> eids;
    for (int e : {500, 12, 300, 5, 100}) {
      for (int i = 0; i < 300; ++i) eids.push_back(e);
    }
    verify_case("equal_hot_tie_order", eids, 3, sc);
    assert(sc.npu_eids == (std::vector<int>{5, 12, 100}));
  }
  {
    std::vector<int32_t> eids;
    for (int k = 0; k < 8; ++k) {
      for (int i = 0; i < 260 + k; ++i) eids.push_back(100 + k);
    }
    verify_case("cap_6_with_8_hot", eids, 6, sc);
    assert(sc.npu_eids.size() == 6);
    verify_case("cap_0_disabled", eids, 0, sc);
    assert(sc.npu_eids.empty());
  }
  {
    std::vector<int32_t> eids;
    int e = 0;
    for (int rem : {0, 1, 63, 64, 65, 127, 128, 129, 255}) {
      for (int i = 0; i < 256 + rem; ++i) eids.push_back(e);
      ++e;
    }
    verify_case("residuals_0_1_63_64_65_127_128_129_255", eids, 16, sc);
  }
  std::mt19937 rng(20261213);
  for (int t = 0; t < 50; ++t) {
    int nslots = (t % 3 == 0) ? 40960 : (10240 + static_cast<int>(rng() % 30720));
    std::vector<int32_t> eids(static_cast<size_t>(nslots));
    for (int s = 0; s < nslots; ++s) {
      eids[static_cast<size_t>(s)] = ((rng() % 10) < 3) ? static_cast<int32_t>(rng() % 12)
                                                         : static_cast<int32_t>(rng() % 512);
    }
    verify_case("random_skewed", eids, static_cast<int>(rng() % 9), sc, false);
  }
  printf("[PASS] 50 randomized skewed/uniform equivalence & invariant trials\n");

  std::vector<int32_t> bench_eids(40960);
  for (int s = 0; s < 40960; ++s) {
    bench_eids[static_cast<size_t>(s)] = (s % 5 == 0) ? (s % 8) : (s * 37 % 512);
  }
  const int sm_base = 512 + 40960 / 128;
  std::vector<int32_t> grp_e(static_cast<size_t>(sm_base + 576));
  std::vector<int32_t> grp_off(static_cast<size_t>(sm_base + 576));
  std::vector<int32_t> grp_cnt(static_cast<size_t>(sm_base + 576));
  std::vector<int32_t> sorted(40960);
  int32_t num_grp[2];
  auto t0 = std::chrono::steady_clock::now();
  for (int it = 0; it < 420; ++it) {
    plan_fullbox_routed_partition(bench_eids.data(), 40960, 512, 6, sm_base,
                                  grp_e.data(), grp_off.data(), grp_cnt.data(),
                                  sorted.data(), num_grp, sc);
  }
  double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 420.0;
  printf("BENCH 40960 slots (O(N) counting sort): %.1f us/layer (%.2f ms / 42 layers)\n", us, us * 42.0 / 1000.0);
  printf("ALL FULLBOX PARTITION TESTS PASSED!\n");
  return 0;
}
