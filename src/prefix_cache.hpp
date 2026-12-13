#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "ernie55_kv.hpp"

namespace htr {

struct PrefixEntryEstimate {
  size_t payload_bytes = 0;  // KV + optional draft anchor bytes (charged against max_bytes)
  size_t token_bytes = 0;    // prefix_len * sizeof(int32_t)
  size_t owned_bytes = 0;    // payload_bytes + token_bytes
  bool eligible = false;     // valid prefix_len, cache enabled, and payload_bytes <= max_bytes
};

struct PrefixCacheStats {
  uint64_t hash_updates = 0;
  uint64_t save_skipped_oversize = 0;
  uint64_t save_bytes_copied = 0;
  uint64_t restore_hits = 0;
  uint64_t lookup_misses = 0;
};

// Block-128 Unified UMA Prefix Cache for ERNIE-5.5:
// Stores exact KV snapshots at 128-token boundaries (37 HCA SWA+comp, 6 DSA NVFP4+idx, 3 DSpark SWA,
// plus optional 96 KiB DSpark anchor KV).
class Ernie55PrefixCache {
 public:
  static constexpr uint32_t kStateVersion = 2;

  explicit Ernie55PrefixCache(size_t max_bytes = 1024ULL * 1024 * 1024);

  bool enabled() const;
  size_t max_bytes() const;
  size_t used_bytes() const;
  size_t num_entries() const;

  // Estimate snapshot size and admission eligibility without syncing, allocating, or copying.
  PrefixEntryEstimate estimate_entry(const Ernie55KvCache& kv, int prefix_len,
                                     int draft_anchor_len = 0) const;

  // Find longest cached Block-128 prefix length P (P % 128 == 0, P <= min(prompt.size()-1, max_prefix_len))
  // matching prompt_ids[0..P). Returns 0 on miss. Runs in O(min(N-1, max_resident_len)) time.
  int lookup_longest(const std::vector<int32_t>& prompt_ids, int max_prefix_len) const;

  // Restore exact KV state for prompt_ids[0..prefix_len) into kv[seq_id].
  // Pins immutable entry under lock and runs all H2D copies outside the mutex.
  bool restore(const HrxContext& ctx, const std::vector<int32_t>& prompt_ids, int prefix_len,
               Ernie55KvCache& kv, int seq_id, int* out_draft_anchor_len = nullptr);

  // Save exact KV state for prompt_ids[0..prefix_len) from kv[seq_id] (prefix_len > 0 and % 128 == 0).
  // Checks admission budget before any allocation or D2H copy; performs copies outside the mutex.
  // Assumes caller has synced GPU writes to kv[seq_id] before calling.
  void save(const HrxContext& ctx, const std::vector<int32_t>& prompt_ids, int prefix_len,
            const Ernie55KvCache& kv, int seq_id, int draft_anchor_len = 0);

  void set_max_bytes(size_t max_bytes);
  void clear();

  PrefixCacheStats stats() const;
  void reset_stats();

  // Test helper: mask finalized hash digests (e.g. 0 forces all entries of a length to collide).
  void set_hash_mask_for_test(uint64_t mask);

 private:
  struct PrefixKey {
    uint64_t epoch = 0;
    uint32_t state_version = kStateVersion;
    int32_t prefix_len = 0;
    uint64_t digest = 0;

    bool operator==(const PrefixKey& o) const noexcept {
      return epoch == o.epoch && state_version == o.state_version &&
             prefix_len == o.prefix_len && digest == o.digest;
    }
  };

  struct PrefixKeyHash {
    size_t operator()(const PrefixKey& k) const noexcept {
      uint64_t h = k.digest ^ (static_cast<uint64_t>(static_cast<uint32_t>(k.prefix_len)) * 0x9e3779b97f4a7c15ULL);
      h ^= k.epoch * 0xbf58476d1ce4e5b9ULL;
      h ^= static_cast<uint64_t>(k.state_version) * 0x94d049bb133111ebULL;
      return static_cast<size_t>(h ^ (h >> 32));
    }
  };

  struct Entry {
    PrefixKey key;
    std::vector<int32_t> tokens;
    int prefix_len = 0;
    int draft_anchor_len = 0;
    size_t total_bytes = 0;
    std::vector<std::vector<uint8_t>> hca_swa;
    std::vector<std::vector<uint8_t>> hca_comp;
    std::vector<std::vector<uint8_t>> dsa_kv;
    std::vector<std::vector<uint8_t>> dsa_idx;
    std::vector<std::vector<uint8_t>> draft_swa;
    std::vector<std::vector<uint8_t>> draft_anchor_kvc;
  };

  using EntryPtr = std::shared_ptr<const Entry>;
  using LruList = std::list<EntryPtr>;
  using LruIt = LruList::iterator;

  static uint64_t hash_prefix_full(const int32_t* toks, int len, uint64_t mask,
                                   std::atomic<uint64_t>* hash_counter);
  static bool checked_add(size_t a, size_t b, size_t& out) noexcept;
  static bool checked_mul(size_t a, size_t b, size_t& out) noexcept;
  void remove_entry_locked(LruIt it);
  void evict_to_fit_locked(size_t needed);

  size_t max_bytes_ = 0;
  size_t used_bytes_ = 0;
  uint64_t epoch_ = 1;
  uint64_t hash_mask_ = ~0ULL;
  mutable std::mutex mu_;
  LruList lru_;
  std::unordered_map<PrefixKey, std::vector<LruIt>, PrefixKeyHash> index_;
  std::map<int, size_t> len_counts_;

  mutable std::atomic<uint64_t> stat_hash_updates_{0};
  mutable std::atomic<uint64_t> stat_save_skipped_oversize_{0};
  mutable std::atomic<uint64_t> stat_save_bytes_copied_{0};
  mutable std::atomic<uint64_t> stat_restore_hits_{0};
  mutable std::atomic<uint64_t> stat_lookup_misses_{0};
};

}  // namespace htr
