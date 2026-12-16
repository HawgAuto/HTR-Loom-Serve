#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "ernie55_kv.hpp"

namespace htr {

struct PrefixEntryEstimate {
  size_t payload_bytes = 0;  // Standalone KV + optional draft anchor bytes (charged against max_bytes)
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
  uint64_t blocks_reused = 0;
  uint64_t unique_blocks = 0;
  uint64_t disk_restore_hits = 0;
  uint64_t disk_saves = 0;
  uint64_t disk_used_bytes = 0;
  uint64_t disk_entries = 0;
};

// S6.2 PrefixRingCache: Block-128 BLAKE3-128 Chunked Deduplicated UMA Prefix Cache for ERNIE-5.5.
// Shares immutable 128-token KV blocks (37 HCA comp + 6 DSA NVFP4 + 6 DSA FP8 idx = 393,320 B/block)
// across multi-turn growing conversations and shared-prefix branches via a refcounted prefix DAG,
// while storing only the fixed boundary ring state (37 HCA SWA + 3 DSpark SWA + optional anchor KV) per leaf.
class Ernie55PrefixCache {
 public:
  static constexpr uint32_t kStateVersion = 3;

  explicit Ernie55PrefixCache(size_t max_bytes = 1024ULL * 1024 * 1024);

  bool enabled() const;
  size_t max_bytes() const;
  size_t used_bytes() const;
  size_t num_entries() const;

  // Estimate standalone snapshot size and admission eligibility without syncing, allocating, or copying.
  PrefixEntryEstimate estimate_entry(const Ernie55KvCache& kv, int prefix_len,
                                     int draft_anchor_len = 0) const;

  // Find longest cached Block-128 prefix length P (P % 128 == 0, P <= min(prompt.size()-1, max_prefix_len))
  // matching prompt_ids[0..P). Returns 0 on miss. Runs in O(min(N-1, max_resident_len)) time.
  int lookup_longest(const std::vector<int32_t>& prompt_ids, int max_prefix_len) const;

  // Restore exact KV state for prompt_ids[0..prefix_len) into kv[seq_id].
  // Pins immutable entry under lock and runs all H2D copies outside the mutex.
  bool restore(const HrxContext& ctx, const std::vector<int32_t>& prompt_ids, int prefix_len,
               Ernie55KvCache& kv, int seq_id, int* out_draft_anchor_len = nullptr,
               bool* out_is_photon = nullptr);

  // Save exact KV state for prompt_ids[0..prefix_len) from kv[seq_id] (prefix_len > 0 and % 128 == 0).
  // Reuses already-resident 128-token prefix blocks with zero allocation and zero D2H copy.
  // Checks admission budget before any allocation or D2H copy; performs copies outside the mutex.
  // Assumes caller has synced GPU writes to kv[seq_id] before calling.
  void save(const HrxContext& ctx, const std::vector<int32_t>& prompt_ids, int prefix_len,
            const Ernie55KvCache& kv, int seq_id, int draft_anchor_len = 0,
            bool is_photon = false);

  void set_max_bytes(size_t max_bytes);
  // Spec v27.0 NVMe Tier-2 persistent KV prefix cache (survives restarts; zero RAM overhead until hit).
  bool configure_disk_tier(const std::string& dir, size_t max_disk_bytes, uint64_t model_fingerprint);
  size_t disk_max_bytes() const;
  size_t disk_used_bytes() const;
  size_t disk_num_entries() const;
  void clear();

  PrefixCacheStats stats() const;
  void reset_stats();

  // Test helper: mask finalized hash digests (e.g. 0 forces all keys to collide).
  void set_hash_mask_for_test(uint64_t mask);

 private:
  struct BlockHash {
    uint64_t lo = 0;
    uint64_t hi = 0;

    bool operator==(const BlockHash& o) const noexcept { return lo == o.lo && hi == o.hi; }
  };

  struct BlockKey {
    uint64_t epoch = 0;
    uint32_t state_version = kStateVersion;
    int32_t block_idx = 0;
    BlockHash digest;

    bool operator==(const BlockKey& o) const noexcept {
      return epoch == o.epoch && state_version == o.state_version &&
             block_idx == o.block_idx && digest == o.digest;
    }
  };

  struct BlockKeyHash {
    size_t operator()(const BlockKey& k) const noexcept {
      uint64_t h = k.digest.lo ^ (k.digest.hi * 0x9e3779b97f4a7c15ULL);
      h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.block_idx)) * 0xbf58476d1ce4e5b9ULL;
      h ^= k.epoch * 0x94d049bb133111ebULL;
      h ^= static_cast<uint64_t>(k.state_version) * 0x517cc1b727220a95ULL;
      return static_cast<size_t>(h ^ (h >> 32));
    }
  };

  struct PrefixKey {
    uint64_t epoch = 0;
    uint32_t state_version = kStateVersion;
    int32_t prefix_len = 0;
    BlockHash digest;

    bool operator==(const PrefixKey& o) const noexcept {
      return epoch == o.epoch && state_version == o.state_version &&
             prefix_len == o.prefix_len && digest == o.digest;
    }
  };

  struct PrefixKeyHash {
    size_t operator()(const PrefixKey& k) const noexcept {
      uint64_t h = k.digest.lo ^ (k.digest.hi * 0x9e3779b97f4a7c15ULL);
      h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.prefix_len)) * 0xbf58476d1ce4e5b9ULL;
      h ^= k.epoch * 0x94d049bb133111ebULL;
      h ^= static_cast<uint64_t>(k.state_version) * 0x517cc1b727220a95ULL;
      return static_cast<size_t>(h ^ (h >> 32));
    }
  };

  // Immutable shared 128-token KV chunk (deduplicated in block_pool_ via parent pointer + exact tokens).
  struct KvBlock {
    BlockKey key;
    std::shared_ptr<const KvBlock> parent;
    std::array<int32_t, 128> tokens{};
    size_t bytes = 0;
    std::vector<std::vector<uint8_t>> hca_comp;  // [n_hca][584 B]
    std::vector<std::vector<uint8_t>> dsa_kv;    // [n_dsa][128 * 352 B]
    std::vector<std::vector<uint8_t>> dsa_idx;   // [n_dsa][128 * 132 B]
  };

  using KvBlockPtr = std::shared_ptr<const KvBlock>;

  struct PoolSlot {
    KvBlockPtr block;
    size_t refcount = 0;
  };

  struct Entry {
    PrefixKey key;
    std::vector<int32_t> tokens;
    int prefix_len = 0;
    int draft_anchor_len = 0;
    bool is_photon = false;
    mutable uint32_t hits = 0;
    size_t leaf_bytes = 0;
    size_t standalone_bytes = 0;
    std::vector<KvBlockPtr> blocks;
    std::vector<std::vector<uint8_t>> hca_swa;
    std::vector<std::vector<uint8_t>> draft_swa;
    std::vector<std::vector<uint8_t>> draft_anchor_kvc;
  };

  using EntryPtr = std::shared_ptr<const Entry>;
  using LruList = std::list<EntryPtr>;
  using LruIt = LruList::iterator;

  static void hash_prefix_blocks(const int32_t* toks, int num_blocks, uint64_t epoch, uint64_t mask,
                                 std::vector<BlockHash>& out_hashes,
                                 std::atomic<uint64_t>* hash_counter);
  static BlockHash hash_prefix_final(const int32_t* toks, int prefix_len, uint64_t epoch, uint64_t mask,
                                     std::atomic<uint64_t>* hash_counter);
  static bool checked_add(size_t a, size_t b, size_t& out) noexcept;
  static bool checked_mul(size_t a, size_t b, size_t& out) noexcept;

  KvBlockPtr find_pool_block_locked(const BlockKey& key, const KvBlock* parent_ptr,
                                    const int32_t* block_toks) const;
  size_t incremental_bytes_locked(const Entry& e) const;
  void attach_blocks_locked(const Entry& e);
  void detach_blocks_locked(const Entry& e);
  void remove_entry_locked(LruIt it);
  LruIt pick_evict_victim_locked();
  void evict_to_fit_locked(size_t needed);
  void evict_for_entry_locked(const Entry& e);

  size_t max_bytes_ = 0;
  size_t used_bytes_ = 0;
  uint64_t epoch_ = 1;
  uint64_t hash_mask_ = ~0ULL;
  mutable std::mutex mu_;
  LruList lru_;
  std::unordered_map<PrefixKey, std::vector<LruIt>, PrefixKeyHash> index_;
  std::unordered_map<BlockKey, std::vector<PoolSlot>, BlockKeyHash> block_pool_;
  size_t unique_blocks_ = 0;
  std::map<int, size_t> len_counts_;

  mutable std::atomic<uint64_t> stat_hash_updates_{0};
  mutable std::atomic<uint64_t> stat_save_skipped_oversize_{0};
  mutable std::atomic<uint64_t> stat_save_bytes_copied_{0};
  mutable std::atomic<uint64_t> stat_restore_hits_{0};
  mutable std::atomic<uint64_t> stat_lookup_misses_{0};
  mutable std::atomic<uint64_t> stat_blocks_reused_{0};
  mutable std::atomic<uint64_t> stat_disk_restore_hits_{0};
  mutable std::atomic<uint64_t> stat_disk_saves_{0};

  // Spec v27.0 NVMe Tier-2 state (always hashed with epoch=0 for cross-restart persistence).
  static constexpr uint64_t kDiskEpoch = 0;
  struct DiskKey {
    int32_t prefix_len = 0;
    BlockHash digest;
    bool operator==(const DiskKey& o) const noexcept {
      return prefix_len == o.prefix_len && digest == o.digest;
    }
  };
  struct DiskKeyHash {
    size_t operator()(const DiskKey& k) const noexcept {
      uint64_t h = k.digest.lo ^ (k.digest.hi * 0x9e3779b97f4a7c15ULL);
      h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.prefix_len)) * 0xbf58476d1ce4e5b9ULL;
      return static_cast<size_t>(h ^ (h >> 32));
    }
  };
  struct DiskMeta {
    DiskKey key;
    std::string path;
    size_t file_bytes = 0;
    int draft_anchor_len = 0;
    bool is_photon = false;
  };
  using DiskLruList = std::list<DiskMeta>;
  using DiskLruIt = DiskLruList::iterator;

  void save_to_disk(const HrxContext& ctx, const std::vector<int32_t>& prompt_ids, int prefix_len,
                    const Ernie55KvCache& kv, int seq_id, int draft_anchor_len, bool is_photon);
  bool restore_from_disk(const HrxContext& ctx, const std::vector<int32_t>& prompt_ids, int prefix_len,
                         Ernie55KvCache& kv, int seq_id, int* out_draft_anchor_len, bool* out_is_photon);
  void remove_disk_entry_locked(DiskLruIt it, bool unlink_file);
  void evict_disk_to_fit_locked(size_t needed);

  std::string disk_dir_;
  size_t disk_max_bytes_ = 0;
  size_t disk_used_bytes_ = 0;
  uint64_t disk_model_fp_ = 0;
  DiskLruList disk_lru_;
  std::unordered_map<DiskKey, DiskLruIt, DiskKeyHash> disk_index_;
  std::map<int, size_t> disk_len_counts_;
};

}  // namespace htr
