#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace htr {

struct FullBoxRoutedPartitionResult {
  int G_lg = 0;
  int G_sm = 0;
  int gpu_slots = 0;
  int npu_chunks = 0;
};

// Reusable zero-allocation scratch for O(N) counting-sort FullBox routed MoE partitioning.
struct FullBoxRoutedPartitionScratch {
  static constexpr int NUM_EXPERTS = 512;
  std::array<int32_t, NUM_EXPERTS> counts{};
  std::array<int32_t, NUM_EXPERTS + 1> offsets{};
  std::array<int32_t, NUM_EXPERTS> cursor{};
  std::array<int32_t, NUM_EXPERTS> stolen_off{};
  std::array<int32_t, NUM_EXPERTS> hot_e{};
  std::vector<int32_t> flat_slots;
  std::vector<int> npu_eids;
  std::vector<int32_t> npu_slots;

  void reserve(int max_slots, int max_chunks) {
    if (static_cast<int>(flat_slots.size()) < max_slots) {
      flat_slots.resize(static_cast<size_t>(max_slots));
    }
    npu_eids.reserve(static_cast<size_t>(max_chunks));
    npu_slots.reserve(static_cast<size_t>(max_chunks) * 256ULL);
  }
};

// Partition nslots routed expert assignments (eids[0..nslots-1]) into:
//   - NPU M=256 chunks (up to max_npu_chunks, hottest experts first, tie-broken by ascending expert id)
//   - GPU large groups (65..128 tokens) written to grp_*[0..G_lg-1]
//   - GPU small groups (1..64 tokens) written to grp_*[sm_base..sm_base+G_sm-1]
//   - sorted[0..gpu_slots-1] = GPU slots; sorted[gpu_slots..valid_slots-1] = NPU slots
// Preserves exact per-expert stable slot order and exact tie-breaking of the reference bucketer.
inline FullBoxRoutedPartitionResult plan_fullbox_routed_partition(
    const int32_t* eids,
    int nslots,
    int num_experts,
    int max_npu_chunks,
    int sm_base,
    int32_t* grp_e,
    int32_t* grp_off,
    int32_t* grp_cnt,
    int32_t* sorted,
    int32_t* num_grp,
    FullBoxRoutedPartitionScratch& sc) {
  FullBoxRoutedPartitionResult res{};
  const int E = std::min(num_experts, FullBoxRoutedPartitionScratch::NUM_EXPERTS);
  if (static_cast<int>(sc.flat_slots.size()) < nslots) {
    sc.flat_slots.resize(static_cast<size_t>(nslots));
  }
  sc.npu_eids.clear();
  sc.npu_slots.clear();
  std::memset(sc.counts.data(), 0, static_cast<size_t>(E) * sizeof(int32_t));
  std::memset(sc.stolen_off.data(), 0, static_cast<size_t>(E) * sizeof(int32_t));

  // Pass 1: O(N) histogram
  for (int s = 0; s < nslots; ++s) {
    int e = eids[s];
    if (e >= 0 && e < E) {
      ++sc.counts[static_cast<size_t>(e)];
    }
  }

  // Pass 2: Exclusive prefix sum + collect hot experts (>= 256)
  int total_valid = 0;
  int n_hot = 0;
  for (int e = 0; e < E; ++e) {
    sc.offsets[static_cast<size_t>(e)] = total_valid;
    sc.cursor[static_cast<size_t>(e)] = total_valid;
    int c = sc.counts[static_cast<size_t>(e)];
    total_valid += c;
    if (c >= 256) {
      sc.hot_e[static_cast<size_t>(n_hot++)] = e;
    }
  }
  sc.offsets[static_cast<size_t>(E)] = total_valid;

  // Pass 3: O(N) stable scatter into contiguous flat_slots
  for (int s = 0; s < nslots; ++s) {
    int e = eids[s];
    if (e >= 0 && e < E) {
      sc.flat_slots[static_cast<size_t>(sc.cursor[static_cast<size_t>(e)]++)] = s;
    }
  }

  // Pass 4: Steal up to max_npu_chunks M=256 chunks from hottest experts (descending count, ascending e)
  if (n_hot > 0 && max_npu_chunks > 0) {
    std::sort(sc.hot_e.begin(), sc.hot_e.begin() + n_hot, [&](int a, int b) {
      int ca = sc.counts[static_cast<size_t>(a)];
      int cb = sc.counts[static_cast<size_t>(b)];
      return (ca != cb) ? (ca > cb) : (a < b);
    });
    for (int hi = 0; hi < n_hot; ++hi) {
      int e = sc.hot_e[static_cast<size_t>(hi)];
      int sz = sc.counts[static_cast<size_t>(e)];
      int base = sc.offsets[static_cast<size_t>(e)];
      int off = 0;
      while (off + 256 <= sz && static_cast<int>(sc.npu_eids.size()) < max_npu_chunks) {
        sc.npu_eids.push_back(e);
        const int32_t* src = sc.flat_slots.data() + base + off;
        sc.npu_slots.insert(sc.npu_slots.end(), src, src + 256);
        off += 256;
      }
      sc.stolen_off[static_cast<size_t>(e)] = off;
      if (static_cast<int>(sc.npu_eids.size()) >= max_npu_chunks) break;
    }
  }

  // Pass 5: Emit GPU large (>64) & small (<=64) 128-token tiles, then append NPU slots
  int G_lg = 0;
  int G_sm = 0;
  int cur_off = 0;
  for (int e = 0; e < E; ++e) {
    int sz = sc.counts[static_cast<size_t>(e)];
    int base = sc.offsets[static_cast<size_t>(e)];
    for (int i = sc.stolen_off[static_cast<size_t>(e)]; i < sz; i += 128) {
      int cnt = std::min(128, sz - i);
      std::memcpy(sorted + cur_off, sc.flat_slots.data() + base + i,
                  static_cast<size_t>(cnt) * sizeof(int32_t));
      if (cnt > 64) {
        grp_e[G_lg] = e;
        grp_off[G_lg] = cur_off;
        grp_cnt[G_lg] = cnt;
        ++G_lg;
      } else {
        grp_e[sm_base + G_sm] = e;
        grp_off[sm_base + G_sm] = cur_off;
        grp_cnt[sm_base + G_sm] = cnt;
        ++G_sm;
      }
      cur_off += cnt;
    }
  }
  const int gpu_slots = cur_off;
  if (!sc.npu_slots.empty()) {
    std::memcpy(sorted + cur_off, sc.npu_slots.data(),
                sc.npu_slots.size() * sizeof(int32_t));
  }
  num_grp[0] = G_lg;
  num_grp[1] = G_sm;

  res.G_lg = G_lg;
  res.G_sm = G_sm;
  res.gpu_slots = gpu_slots;
  res.npu_chunks = static_cast<int>(sc.npu_eids.size());
  return res;
}

}  // namespace htr
