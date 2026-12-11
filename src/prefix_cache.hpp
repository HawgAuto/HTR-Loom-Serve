#pragma once

#include <cstdint>
#include <list>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "ernie55_kv.hpp"

namespace htr {

// Block-128 Unified UMA Prefix Cache for ERNIE-5.5:
// Stores exact KV snapshots at 128-token boundaries (37 HCA SWA+comp, 6 DSA NVFP4+idx, 3 DSpark SWA).
// At 4K tokens a full snapshot is only ~15.2 MiB and 100% bit-exact!
class Ernie55PrefixCache {
 public:
  explicit Ernie55PrefixCache(size_t max_bytes = 1024ULL * 1024 * 1024);

  bool enabled() const { return max_bytes_ > 0; }
  size_t used_bytes() const;
  size_t num_entries() const;

  // Find longest cached Block-128 prefix length P (P % 128 == 0, P <= min(prompt.size()-1, max_prefix_len))
  // matching prompt_ids[0..P). Returns 0 on miss.
  int lookup_longest(const std::vector<int32_t>& prompt_ids, int max_prefix_len) const;

  // Restore exact KV state for prompt_ids[0..prefix_len) into kv[seq_id].
  bool restore(const HrxContext& ctx, const std::vector<int32_t>& prompt_ids, int prefix_len,
               Ernie55KvCache& kv, int seq_id);

  // Save exact KV state for prompt_ids[0..prefix_len) from kv[seq_id] (prefix_len > 0 and % 128 == 0).
  // Assumes caller has synced GPU writes to kv[seq_id] before calling!
  void save(const HrxContext& ctx, const std::vector<int32_t>& prompt_ids, int prefix_len,
            const Ernie55KvCache& kv, int seq_id);

  void set_max_bytes(size_t max_bytes) { std::lock_guard<std::mutex> lk(mu_); max_bytes_ = max_bytes; evict_to_fit_locked(0); }
  void clear();

 private:
  struct Entry {
    uint64_t hash = 0;
    std::vector<int32_t> tokens;
    int prefix_len = 0;
    size_t total_bytes = 0;
    std::vector<std::vector<uint8_t>> hca_swa;
    std::vector<std::vector<uint8_t>> hca_comp;
    std::vector<std::vector<uint8_t>> dsa_kv;
    std::vector<std::vector<uint8_t>> dsa_idx;
    std::vector<std::vector<uint8_t>> draft_swa;
  };

  static uint64_t hash_prefix(const int32_t* toks, int len);
  void evict_to_fit_locked(size_t needed);

  size_t max_bytes_ = 0;
  size_t used_bytes_ = 0;
  mutable std::mutex mu_;
  std::list<Entry> lru_;
  std::unordered_map<uint64_t, std::list<Entry>::iterator> index_;
};

}  // namespace htr
