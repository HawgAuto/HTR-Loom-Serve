#include "prefix_cache.hpp"

#include <algorithm>
#include <sys/mman.h>

namespace {
inline void advise_nohugepage_if_large(void* ptr, size_t bytes) {
#ifdef MADV_NOHUGEPAGE
  if (ptr && bytes >= (2ULL << 20)) {
    uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    uintptr_t p_aligned = p & ~uintptr_t(4095);
    size_t len = bytes + static_cast<size_t>(p - p_aligned);
    (void)madvise(reinterpret_cast<void*>(p_aligned), len, MADV_NOHUGEPAGE);
  }
#else
  (void)ptr; (void)bytes;
#endif
}
}  // namespace
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <unistd.h>
#include <utility>

namespace htr {

namespace {
constexpr size_t HCA_SLOT_BYTES = 584;
constexpr size_t DSA_KV_SLOT_BYTES = 352;
constexpr size_t DSA_IDX_SLOT_BYTES = 132;
constexpr size_t COMP_ACC_BYTES = 512 * sizeof(float);
constexpr size_t DRAFT_ANCHOR_ROW_BYTES = 512 * 2;  // BF16 [n_anc, 512]
constexpr uint64_t kDiskMagic = 0x31564B525448584BULL;  // "KBHTRKV1"
constexpr uint32_t kDiskVersion = 1;

struct DiskHeader {
  uint64_t magic = 0;
  uint32_t disk_version = 0;
  uint32_t state_version = 0;
  uint64_t model_fp = 0;
  uint64_t digest_lo = 0;
  uint64_t digest_hi = 0;
  int32_t prefix_len = 0;
  int32_t draft_anchor_len = 0;
  uint32_t is_photon = 0;
  uint32_t n_hca_active = 0;
  uint32_t n_dsa_active = 0;
  uint32_t n_draft_active = 0;
  uint32_t hca_layer_count = 0;
  uint32_t dsa_layer_count = 0;
  uint32_t swa_cap = 0;
  uint32_t reserved = 0;
  uint64_t payload_bytes = 0;
  uint64_t header_crc = 0;
};
static_assert(sizeof(DiskHeader) == 96, "DiskHeader size must stay 96 bytes");

inline uint64_t compute_disk_header_crc(const DiskHeader& h) noexcept {
  const auto* bytes = reinterpret_cast<const uint8_t*>(&h);
  const size_t n = sizeof(DiskHeader) - sizeof(uint64_t);
  uint64_t crc = 14695981039346656037ULL;
  for (size_t i = 0; i < n; ++i) {
    crc ^= bytes[i];
    crc *= 1099511628211ULL;
  }
  return crc;
}

inline bool write_exact(std::FILE* f, const void* buf, size_t n) noexcept {
  return n == 0 || std::fwrite(buf, 1, n, f) == n;
}

inline bool read_exact(std::FILE* f, void* buf, size_t n) noexcept {
  return n == 0 || std::fread(buf, 1, n, f) == n;
}

// -----------------------------------------------------------------------------
// Pure C++20 7-round BLAKE3 compression for chained Block-128 BLAKE3-128 hashing
// -----------------------------------------------------------------------------
constexpr uint32_t kBlake3IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

constexpr uint32_t kBlake3FlagChunkStart = 1u << 0;
constexpr uint32_t kBlake3FlagChunkEnd   = 1u << 1;
constexpr uint32_t kBlake3FlagRoot       = 1u << 3;

inline uint32_t rotr32(uint32_t x, unsigned n) noexcept {
  return (x >> n) | (x << (32u - n));
}

inline void blake3_g(uint32_t s[16], int a, int b, int c, int d, uint32_t mx, uint32_t my) noexcept {
  s[a] = s[a] + s[b] + mx;
  s[d] = rotr32(s[d] ^ s[a], 16);
  s[c] = s[c] + s[d];
  s[b] = rotr32(s[b] ^ s[c], 12);
  s[a] = s[a] + s[b] + my;
  s[d] = rotr32(s[d] ^ s[a], 8);
  s[c] = s[c] + s[d];
  s[b] = rotr32(s[b] ^ s[c], 7);
}

inline void blake3_round(uint32_t s[16], const uint32_t m[16]) noexcept {
  blake3_g(s, 0, 4, 8, 12, m[0], m[1]);
  blake3_g(s, 1, 5, 9, 13, m[2], m[3]);
  blake3_g(s, 2, 6, 10, 14, m[4], m[5]);
  blake3_g(s, 3, 7, 11, 15, m[6], m[7]);
  blake3_g(s, 0, 5, 10, 15, m[8], m[9]);
  blake3_g(s, 1, 6, 11, 12, m[10], m[11]);
  blake3_g(s, 2, 7, 8, 13, m[12], m[13]);
  blake3_g(s, 3, 4, 9, 14, m[14], m[15]);
}

inline void blake3_permute(uint32_t m[16]) noexcept {
  constexpr uint8_t P[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
  uint32_t tmp[16];
  for (int i = 0; i < 16; ++i) tmp[i] = m[P[i]];
  std::memcpy(m, tmp, sizeof(tmp));
}

inline void blake3_compress(uint32_t cv[8], const uint32_t block_words[16],
                            uint32_t block_len, uint64_t counter, uint32_t flags) noexcept {
  uint32_t s[16] = {
      cv[0], cv[1], cv[2], cv[3],
      cv[4], cv[5], cv[6], cv[7],
      kBlake3IV[0], kBlake3IV[1], kBlake3IV[2], kBlake3IV[3],
      static_cast<uint32_t>(counter), static_cast<uint32_t>(counter >> 32),
      block_len, flags,
  };
  uint32_t m[16];
  std::memcpy(m, block_words, sizeof(m));

  blake3_round(s, m); blake3_permute(m);
  blake3_round(s, m); blake3_permute(m);
  blake3_round(s, m); blake3_permute(m);
  blake3_round(s, m); blake3_permute(m);
  blake3_round(s, m); blake3_permute(m);
  blake3_round(s, m); blake3_permute(m);
  blake3_round(s, m);

  for (int i = 0; i < 8; ++i) {
    cv[i] = s[i] ^ s[i + 8];
  }
}

inline void blake3_init_chain(uint32_t cv[8], uint64_t epoch, uint32_t state_version) noexcept {
  for (int i = 0; i < 8; ++i) cv[i] = kBlake3IV[i];
  uint32_t seed_words[16] = {};
  seed_words[0] = static_cast<uint32_t>(epoch);
  seed_words[1] = static_cast<uint32_t>(epoch >> 32);
  seed_words[2] = state_version;
  seed_words[3] = 0x50524658u;  // "PRFX" domain tag
  blake3_compress(cv, seed_words, 16, 0, kBlake3FlagChunkStart | kBlake3FlagChunkEnd);
}

// Advance chaining value cv[8] over one 128-token block (8 x 64-byte BLAKE3 blocks).
inline void blake3_step_block128(uint32_t cv[8], const int32_t* block_toks, uint64_t block_idx) noexcept {
  for (int c = 0; c < 8; ++c) {
    uint32_t words[16];
    std::memcpy(words, block_toks + c * 16, sizeof(words));
    uint32_t flags = 0;
    if (c == 0) flags |= kBlake3FlagChunkStart;
    if (c == 7) flags |= (kBlake3FlagChunkEnd | kBlake3FlagRoot);
    blake3_compress(cv, words, 64, (block_idx << 3) | static_cast<uint64_t>(c), flags);
  }
}

}  // namespace

Ernie55PrefixCache::Ernie55PrefixCache(size_t max_bytes) : max_bytes_(max_bytes) {}

bool Ernie55PrefixCache::enabled() const {
  std::lock_guard<std::mutex> lk(mu_);
  return max_bytes_ > 0 || disk_max_bytes_ > 0;
}

size_t Ernie55PrefixCache::disk_max_bytes() const {
  std::lock_guard<std::mutex> lk(mu_);
  return disk_max_bytes_;
}

size_t Ernie55PrefixCache::disk_used_bytes() const {
  std::lock_guard<std::mutex> lk(mu_);
  return disk_used_bytes_;
}

size_t Ernie55PrefixCache::disk_num_entries() const {
  std::lock_guard<std::mutex> lk(mu_);
  return disk_lru_.size();
}

size_t Ernie55PrefixCache::max_bytes() const {
  std::lock_guard<std::mutex> lk(mu_);
  return max_bytes_;
}

size_t Ernie55PrefixCache::used_bytes() const {
  std::lock_guard<std::mutex> lk(mu_);
  return used_bytes_;
}

size_t Ernie55PrefixCache::num_entries() const {
  std::lock_guard<std::mutex> lk(mu_);
  return lru_.size();
}

PrefixCacheStats Ernie55PrefixCache::stats() const {
  PrefixCacheStats s;
  s.hash_updates = stat_hash_updates_.load(std::memory_order_relaxed);
  s.save_skipped_oversize = stat_save_skipped_oversize_.load(std::memory_order_relaxed);
  s.save_bytes_copied = stat_save_bytes_copied_.load(std::memory_order_relaxed);
  s.restore_hits = stat_restore_hits_.load(std::memory_order_relaxed);
  s.lookup_misses = stat_lookup_misses_.load(std::memory_order_relaxed);
  s.blocks_reused = stat_blocks_reused_.load(std::memory_order_relaxed);
  s.disk_restore_hits = stat_disk_restore_hits_.load(std::memory_order_relaxed);
  s.disk_saves = stat_disk_saves_.load(std::memory_order_relaxed);
  {
    std::lock_guard<std::mutex> lk(mu_);
    s.unique_blocks = unique_blocks_;
    s.disk_used_bytes = disk_used_bytes_;
    s.disk_entries = disk_lru_.size();
  }
  return s;
}

void Ernie55PrefixCache::reset_stats() {
  stat_hash_updates_.store(0, std::memory_order_relaxed);
  stat_save_skipped_oversize_.store(0, std::memory_order_relaxed);
  stat_save_bytes_copied_.store(0, std::memory_order_relaxed);
  stat_restore_hits_.store(0, std::memory_order_relaxed);
  stat_lookup_misses_.store(0, std::memory_order_relaxed);
  stat_blocks_reused_.store(0, std::memory_order_relaxed);
  stat_disk_restore_hits_.store(0, std::memory_order_relaxed);
  stat_disk_saves_.store(0, std::memory_order_relaxed);
}

void Ernie55PrefixCache::set_hash_mask_for_test(uint64_t mask) {
  std::lock_guard<std::mutex> lk(mu_);
  index_.clear();
  block_pool_.clear();
  lru_.clear();
  len_counts_.clear();
  used_bytes_ = 0;
  unique_blocks_ = 0;
  ++epoch_;
  hash_mask_ = mask;
}

void Ernie55PrefixCache::set_max_bytes(size_t max_bytes) {
  std::lock_guard<std::mutex> lk(mu_);
  max_bytes_ = max_bytes;
  if (max_bytes_ == 0) {
    index_.clear();
    block_pool_.clear();
    lru_.clear();
    len_counts_.clear();
    used_bytes_ = 0;
    unique_blocks_ = 0;
    ++epoch_;
    return;
  }
  evict_to_fit_locked(0);
}

void Ernie55PrefixCache::clear() {
  std::lock_guard<std::mutex> lk(mu_);
  index_.clear();
  block_pool_.clear();
  lru_.clear();
  len_counts_.clear();
  used_bytes_ = 0;
  unique_blocks_ = 0;
  ++epoch_;
}

bool Ernie55PrefixCache::checked_add(size_t a, size_t b, size_t& out) noexcept {
  if (a > std::numeric_limits<size_t>::max() - b) return false;
  out = a + b;
  return true;
}

bool Ernie55PrefixCache::checked_mul(size_t a, size_t b, size_t& out) noexcept {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
  out = a * b;
  return true;
}

void Ernie55PrefixCache::hash_prefix_blocks(const int32_t* toks, int num_blocks, uint64_t epoch, uint64_t mask,
                                            std::vector<BlockHash>& out_hashes,
                                            std::atomic<uint64_t>* hash_counter) {
  out_hashes.clear();
  if (num_blocks <= 0) return;
  out_hashes.resize(static_cast<size_t>(num_blocks));
  uint32_t cv[8];
  blake3_init_chain(cv, epoch, kStateVersion);
  for (int b = 0; b < num_blocks; ++b) {
    blake3_step_block128(cv, toks + static_cast<size_t>(b) * 128, static_cast<uint64_t>(b));
    uint64_t lo = static_cast<uint64_t>(cv[0]) | (static_cast<uint64_t>(cv[1]) << 32);
    uint64_t hi = static_cast<uint64_t>(cv[2]) | (static_cast<uint64_t>(cv[3]) << 32);
    out_hashes[static_cast<size_t>(b)] = BlockHash{lo & mask, hi & mask};
  }
  if (hash_counter) {
    hash_counter->fetch_add(static_cast<uint64_t>(num_blocks) * 128ULL, std::memory_order_relaxed);
  }
}

Ernie55PrefixCache::BlockHash Ernie55PrefixCache::hash_prefix_final(const int32_t* toks, int prefix_len,
                                                                    uint64_t epoch, uint64_t mask,
                                                                    std::atomic<uint64_t>* hash_counter) {
  const int num_blocks = prefix_len / 128;
  uint32_t cv[8];
  blake3_init_chain(cv, epoch, kStateVersion);
  for (int b = 0; b < num_blocks; ++b) {
    blake3_step_block128(cv, toks + static_cast<size_t>(b) * 128, static_cast<uint64_t>(b));
  }
  if (hash_counter && num_blocks > 0) {
    hash_counter->fetch_add(static_cast<uint64_t>(num_blocks) * 128ULL, std::memory_order_relaxed);
  }
  uint64_t lo = static_cast<uint64_t>(cv[0]) | (static_cast<uint64_t>(cv[1]) << 32);
  uint64_t hi = static_cast<uint64_t>(cv[2]) | (static_cast<uint64_t>(cv[3]) << 32);
  return BlockHash{lo & mask, hi & mask};
}

PrefixEntryEstimate Ernie55PrefixCache::estimate_entry(const Ernie55KvCache& kv, int prefix_len,
                                                       int draft_anchor_len) const {
  PrefixEntryEstimate est;
  size_t cap = 0;
  size_t dcap = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    cap = max_bytes_;
    dcap = disk_max_bytes_;
  }
  if ((cap == 0 && dcap == 0) || prefix_len < 128 || (prefix_len & 127) != 0 || prefix_len > kv.max_seq_len) {
    return est;
  }
  if (kv.swa_cap < 128 || (kv.swa_cap & (kv.swa_cap - 1)) != 0) {
    return est;
  }

  const size_t p = static_cast<size_t>(prefix_len);
  const size_t m = p / 128;
  size_t swa_bytes = 0, comp_bytes = 0, dsa_kv_bytes = 0, dsa_idx_bytes = 0;
  if (!checked_mul(size_t(128), HCA_SLOT_BYTES, swa_bytes) ||
      !checked_mul(m, HCA_SLOT_BYTES, comp_bytes) ||
      !checked_mul(p, DSA_KV_SLOT_BYTES, dsa_kv_bytes) ||
      !checked_mul(p, DSA_IDX_SLOT_BYTES, dsa_idx_bytes)) {
    return est;
  }

  size_t payload = 0;
  for (size_t l = 0; l < kv.hca_layers.size(); ++l) {
    if (!kv.hca_layers[l].swa_kv) continue;
    if (!checked_add(payload, swa_bytes, payload) || !checked_add(payload, comp_bytes, payload)) {
      return est;
    }
  }
  for (size_t l = 0; l < kv.dsa_layers.size(); ++l) {
    if (!kv.dsa_layers[l].kv_nvfp4) continue;
    if (!checked_add(payload, dsa_kv_bytes, payload) || !checked_add(payload, dsa_idx_bytes, payload)) {
      return est;
    }
  }
  for (size_t d = 0; d < kv.draft_hca_layers.size(); ++d) {
    if (!kv.draft_hca_layers[d].swa_kv) continue;
    if (!checked_add(payload, swa_bytes, payload)) {
      return est;
    }
  }

  if (draft_anchor_len > 0 && draft_anchor_len <= 32 && kv.draft_anchor_kvc.size() >= 3) {
    size_t anc_layer_bytes = 0;
    if (!checked_mul(static_cast<size_t>(draft_anchor_len), DRAFT_ANCHOR_ROW_BYTES, anc_layer_bytes)) {
      return est;
    }
    for (size_t d = 0; d < 3; ++d) {
      if (!kv.draft_anchor_kvc[d]) continue;
      if (!checked_add(payload, anc_layer_bytes, payload)) return est;
    }
  }

  size_t tok_bytes = 0;
  size_t owned = 0;
  if (!checked_mul(p, sizeof(int32_t), tok_bytes) || !checked_add(payload, tok_bytes, owned)) {
    return est;
  }

  est.payload_bytes = payload;
  est.token_bytes = tok_bytes;
  est.owned_bytes = owned;
  const bool ram_ok = (cap > 0 && payload > 0 && payload <= cap);
  const bool disk_ok = (dcap > 0 && owned > 0 && owned + 4096ULL <= dcap);
  est.eligible = (ram_ok || disk_ok);
  return est;
}

Ernie55PrefixCache::KvBlockPtr Ernie55PrefixCache::find_pool_block_locked(const BlockKey& key,
                                                                          const KvBlock* parent_ptr,
                                                                          const int32_t* block_toks) const {
  auto it = block_pool_.find(key);
  if (it == block_pool_.end()) return nullptr;
  for (const PoolSlot& slot : it->second) {
    if (slot.refcount > 0 &&
        slot.block->parent.get() == parent_ptr &&
        std::memcmp(slot.block->tokens.data(), block_toks, 128 * sizeof(int32_t)) == 0) {
      return slot.block;
    }
  }
  return nullptr;
}

size_t Ernie55PrefixCache::incremental_bytes_locked(const Entry& e) const {
  size_t needed = e.leaf_bytes;
  for (const KvBlockPtr& blk : e.blocks) {
    auto it = block_pool_.find(blk->key);
    bool resident = false;
    if (it != block_pool_.end()) {
      for (const PoolSlot& slot : it->second) {
        if (slot.block.get() == blk.get() && slot.refcount > 0) {
          resident = true;
          break;
        }
      }
    }
    if (!resident) needed += blk->bytes;
  }
  return needed;
}

void Ernie55PrefixCache::attach_blocks_locked(const Entry& e) {
  for (const KvBlockPtr& blk : e.blocks) {
    auto& bucket = block_pool_[blk->key];
    bool found = false;
    for (PoolSlot& slot : bucket) {
      if (slot.block.get() == blk.get()) {
        if (slot.refcount == 0) {
          used_bytes_ += blk->bytes;
          ++unique_blocks_;
        }
        ++slot.refcount;
        found = true;
        break;
      }
    }
    if (!found) {
      bucket.push_back(PoolSlot{blk, 1});
      used_bytes_ += blk->bytes;
      ++unique_blocks_;
    }
  }
}

void Ernie55PrefixCache::detach_blocks_locked(const Entry& e) {
  for (const KvBlockPtr& blk : e.blocks) {
    auto it = block_pool_.find(blk->key);
    if (it == block_pool_.end()) continue;
    auto& bucket = it->second;
    for (auto sit = bucket.begin(); sit != bucket.end(); ++sit) {
      if (sit->block.get() == blk.get()) {
        if (sit->refcount <= 1) {
          used_bytes_ -= blk->bytes;
          --unique_blocks_;
          bucket.erase(sit);
        } else {
          --sit->refcount;
        }
        break;
      }
    }
    if (bucket.empty()) block_pool_.erase(it);
  }
}

void Ernie55PrefixCache::remove_entry_locked(LruIt it) {
  const Entry& e = **it;
  auto idx_it = index_.find(e.key);
  if (idx_it != index_.end()) {
    auto& bucket = idx_it->second;
    for (auto bit = bucket.begin(); bit != bucket.end(); ++bit) {
      if (*bit == it) {
        bucket.erase(bit);
        break;
      }
    }
    if (bucket.empty()) index_.erase(idx_it);
  }
  auto lc_it = len_counts_.find(e.prefix_len);
  if (lc_it != len_counts_.end()) {
    if (lc_it->second <= 1) len_counts_.erase(lc_it);
    else --lc_it->second;
  }
  detach_blocks_locked(e);
  used_bytes_ -= e.leaf_bytes;
  lru_.erase(it);
}

// Nefon a36288c transfer: 2Q LRU eviction — evict oldest probationary (hits == 0) entry first
// so one-shot long documents never displace hot multi-turn / system-prompt prefixes (hits >= 1).
Ernie55PrefixCache::LruIt Ernie55PrefixCache::pick_evict_victim_locked() {
  for (auto it = lru_.end(); it != lru_.begin(); ) {
    --it;
    if ((*it)->hits == 0) return it;
  }
  return std::prev(lru_.end());
}

void Ernie55PrefixCache::evict_to_fit_locked(size_t needed) {
  while (!lru_.empty() && used_bytes_ + needed > max_bytes_) {
    remove_entry_locked(pick_evict_victim_locked());
  }
}

void Ernie55PrefixCache::evict_for_entry_locked(const Entry& e) {
  while (!lru_.empty() && used_bytes_ + incremental_bytes_locked(e) > max_bytes_) {
    remove_entry_locked(pick_evict_victim_locked());
  }
}

int Ernie55PrefixCache::lookup_longest(const std::vector<int32_t>& prompt_ids, int max_prefix_len) const {
  const int N = static_cast<int>(prompt_ids.size());
  if (N <= 128 || max_prefix_len < 128) return 0;
  const int upper_limit = std::min(N - 1, max_prefix_len) & ~127;
  if (upper_limit < 128) return 0;

  std::vector<int> cand_lens;
  std::vector<int> disk_cand_lens;
  uint64_t snap_epoch = 0;
  uint64_t snap_mask = ~0ULL;
  bool has_ram = false;
  bool has_disk = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    snap_epoch = epoch_;
    snap_mask = hash_mask_;
    has_ram = (max_bytes_ > 0 && !len_counts_.empty());
    has_disk = (disk_max_bytes_ > 0 && !disk_len_counts_.empty());
    if (!has_ram && !has_disk) return 0;
    if (has_ram) {
      for (const auto& [len, cnt] : len_counts_) {
        if (len > upper_limit) break;
        if (cnt > 0) cand_lens.push_back(len);
      }
    }
    if (has_disk) {
      for (const auto& [len, cnt] : disk_len_counts_) {
        if (len > upper_limit) break;
        if (cnt > 0) disk_cand_lens.push_back(len);
      }
    }
  }
  if (cand_lens.empty() && disk_cand_lens.empty()) {
    stat_lookup_misses_.fetch_add(1, std::memory_order_relaxed);
    return 0;
  }

  int best_ram = 0;
  if (!cand_lens.empty()) {
    const int scan_limit = cand_lens.back();
    const int num_blocks = scan_limit / 128;
    std::vector<BlockHash> block_hashes;
    hash_prefix_blocks(prompt_ids.data(), num_blocks, snap_epoch, snap_mask, block_hashes, &stat_hash_updates_);

    std::vector<std::pair<int, BlockHash>> probes;
    probes.reserve(cand_lens.size());
    for (int len : cand_lens) {
      probes.emplace_back(len, block_hashes[static_cast<size_t>(len / 128 - 1)]);
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (max_bytes_ > 0 && epoch_ == snap_epoch && hash_mask_ == snap_mask) {
      for (auto pit = probes.rbegin(); pit != probes.rend(); ++pit) {
        PrefixKey key{snap_epoch, kStateVersion, pit->first, pit->second};
        auto it = index_.find(key);
        if (it == index_.end()) continue;
        for (LruIt lru_it : it->second) {
          const Entry& e = **lru_it;
          if (e.prefix_len == pit->first &&
              std::memcmp(e.tokens.data(), prompt_ids.data(), static_cast<size_t>(pit->first) * sizeof(int32_t)) == 0) {
            best_ram = pit->first;
            break;
          }
        }
        if (best_ram > 0) break;
      }
    }
  }

  // Check NVMe Tier-2 only for candidate lengths strictly longer than best_ram!
  int best_disk = 0;
  std::vector<int> longer_disk_lens;
  for (int len : disk_cand_lens) {
    if (len > best_ram) longer_disk_lens.push_back(len);
  }
  if (!longer_disk_lens.empty()) {
    const int d_scan = longer_disk_lens.back();
    const int d_blocks = d_scan / 128;
    std::vector<BlockHash> d_hashes;
    hash_prefix_blocks(prompt_ids.data(), d_blocks, kDiskEpoch, snap_mask, d_hashes, &stat_hash_updates_);
    std::lock_guard<std::mutex> lk(mu_);
    if (disk_max_bytes_ > 0 && hash_mask_ == snap_mask) {
      for (auto lit = longer_disk_lens.rbegin(); lit != longer_disk_lens.rend(); ++lit) {
        const int len = *lit;
        DiskKey dk{len, d_hashes[static_cast<size_t>(len / 128 - 1)]};
        if (disk_index_.find(dk) != disk_index_.end()) {
          best_disk = len;
          break;
        }
      }
    }
  }

  const int best = std::max(best_ram, best_disk);
  if (best == 0) {
    stat_lookup_misses_.fetch_add(1, std::memory_order_relaxed);
  }
  return best;
}

void Ernie55PrefixCache::save(const HrxContext& ctx, const std::vector<int32_t>& prompt_ids, int prefix_len,
                              const Ernie55KvCache& kv, int seq_id, int draft_anchor_len,
                              bool is_photon) {
  if (prefix_len < 128 || (prefix_len & 127) != 0) return;
  if (prefix_len > static_cast<int>(prompt_ids.size()) || prefix_len > kv.max_seq_len) return;
  if (seq_id < 0 || seq_id >= kv.max_seqs) return;

  const PrefixEntryEstimate est = estimate_entry(kv, prefix_len, draft_anchor_len);
  if (!est.eligible) {
    if (est.payload_bytes > 0) {
      stat_save_skipped_oversize_.fetch_add(1, std::memory_order_relaxed);
    }
    return;
  }

  bool want_ram = false;
  bool want_disk = false;
  uint64_t save_epoch = 0;
  uint64_t save_mask = ~0ULL;
  {
    std::lock_guard<std::mutex> lk(mu_);
    want_ram = (max_bytes_ > 0 && est.payload_bytes <= max_bytes_);
    want_disk = (disk_max_bytes_ > 0 && est.owned_bytes + 4096ULL <= disk_max_bytes_);
    if (!want_ram && !want_disk) {
      if (max_bytes_ > 0 && est.payload_bytes > max_bytes_) {
        stat_save_skipped_oversize_.fetch_add(1, std::memory_order_relaxed);
      }
      return;
    }
    save_epoch = epoch_;
    save_mask = hash_mask_;
  }
  if (want_disk) {
    save_to_disk(ctx, prompt_ids, prefix_len, kv, seq_id, draft_anchor_len, is_photon);
  }
  if (!want_ram) return;

  const int num_blocks = prefix_len / 128;

  // Compute all chained BLAKE3-128 block hashes outside mu_.
  std::vector<BlockHash> block_hashes;
  hash_prefix_blocks(prompt_ids.data(), num_blocks, save_epoch, save_mask, block_hashes, &stat_hash_updates_);

  // Probe block_pool_ under mu_ to pin already-resident prefix blocks (zero D2H copy for reused prefix!).
  std::vector<KvBlockPtr> blocks(static_cast<size_t>(num_blocks));
  int first_miss = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (max_bytes_ == 0 || epoch_ != save_epoch || hash_mask_ != save_mask) return;
    const KvBlock* parent_ptr = nullptr;
    for (int b = 0; b < num_blocks; ++b) {
      BlockKey bk{save_epoch, kStateVersion, b, block_hashes[static_cast<size_t>(b)]};
      KvBlockPtr hit = find_pool_block_locked(bk, parent_ptr, prompt_ids.data() + static_cast<size_t>(b) * 128);
      if (!hit) break;
      blocks[static_cast<size_t>(b)] = hit;
      parent_ptr = hit.get();
      first_miss = b + 1;
    }
  }

  // Perform all allocations and D2H copies OUTSIDE mu_.
  auto e = std::make_shared<Entry>();
  e->prefix_len = prefix_len;
  e->is_photon = is_photon;
  e->tokens.assign(prompt_ids.begin(), prompt_ids.begin() + prefix_len);
  e->key = PrefixKey{save_epoch, kStateVersion, prefix_len, block_hashes.back()};
  e->leaf_bytes = 0;

  const size_t swa_seq_stride = static_cast<size_t>(kv.swa_cap) * HCA_SLOT_BYTES;
  const size_t swa_slot_off = static_cast<size_t>((prefix_len - 128) & (kv.swa_cap - 1)) * HCA_SLOT_BYTES;
  const size_t swa_bytes = static_cast<size_t>(128) * HCA_SLOT_BYTES;
  const size_t seq_comp_stride = static_cast<size_t>(kv.max_comp) * HCA_SLOT_BYTES;
  const size_t seq_kv_stride = static_cast<size_t>(kv.max_seq_len) * DSA_KV_SLOT_BYTES;
  const size_t seq_idx_stride = static_cast<size_t>(kv.max_seq_len) * DSA_IDX_SLOT_BYTES;
  const size_t block_dsa_kv_bytes = static_cast<size_t>(128) * DSA_KV_SLOT_BYTES;
  const size_t block_dsa_idx_bytes = static_cast<size_t>(128) * DSA_IDX_SLOT_BYTES;

  // 1) Fixed boundary leaf state (HCA SWA + DSpark SWA + optional DSpark anchor KV)
  e->hca_swa.resize(kv.hca_layers.size());
  for (size_t l = 0; l < kv.hca_layers.size(); ++l) {
    if (!kv.hca_layers[l].swa_kv) continue;
    e->hca_swa[l].resize(swa_bytes);
    advise_nohugepage_if_large(e->hca_swa[l].data(), swa_bytes);
    ctx.copy_d2h(kv.hca_layers[l].swa_kv, static_cast<size_t>(seq_id) * swa_seq_stride + swa_slot_off,
                 e->hca_swa[l].data(), swa_bytes);
    e->leaf_bytes += swa_bytes;
  }

  e->draft_swa.resize(kv.draft_hca_layers.size());
  for (size_t d = 0; d < kv.draft_hca_layers.size(); ++d) {
    if (!kv.draft_hca_layers[d].swa_kv) continue;
    e->draft_swa[d].resize(swa_bytes);
    ctx.copy_d2h(kv.draft_hca_layers[d].swa_kv, static_cast<size_t>(seq_id) * swa_seq_stride + swa_slot_off,
                 e->draft_swa[d].data(), swa_bytes);
    e->leaf_bytes += swa_bytes;
  }

  const size_t anc_base = static_cast<size_t>(seq_id) * 3ULL;
  if (draft_anchor_len > 0 && draft_anchor_len <= 32 &&
      anc_base + 3ULL <= kv.draft_anchor_kvc.size()) {
    const size_t anc_bytes = static_cast<size_t>(draft_anchor_len) * DRAFT_ANCHOR_ROW_BYTES;
    e->draft_anchor_kvc.resize(3);
    bool any_anc = false;
    for (size_t d = 0; d < 3; ++d) {
      if (!kv.draft_anchor_kvc[anc_base + d]) continue;
      e->draft_anchor_kvc[d].resize(anc_bytes);
      ctx.copy_d2h(kv.draft_anchor_kvc[anc_base + d], 0, e->draft_anchor_kvc[d].data(), anc_bytes);
      e->leaf_bytes += anc_bytes;
      any_anc = true;
    }
    if (any_anc) e->draft_anchor_len = draft_anchor_len;
  }

  // 2) Copy ONLY missing suffix blocks [first_miss .. num_blocks) using contiguous D2H per layer!
  size_t new_block_bytes_total = 0;
  const int n_new = num_blocks - first_miss;
  if (n_new > 0) {
    std::vector<std::shared_ptr<KvBlock>> new_blks(static_cast<size_t>(n_new));
    KvBlockPtr prev_parent = (first_miss > 0) ? blocks[static_cast<size_t>(first_miss - 1)] : nullptr;
    for (int i = 0; i < n_new; ++i) {
      const int b = first_miss + i;
      auto blk = std::make_shared<KvBlock>();
      blk->key = BlockKey{save_epoch, kStateVersion, b, block_hashes[static_cast<size_t>(b)]};
      blk->parent = prev_parent;
      std::memcpy(blk->tokens.data(), prompt_ids.data() + static_cast<size_t>(b) * 128, 128 * sizeof(int32_t));
      blk->hca_comp.resize(kv.hca_layers.size());
      blk->dsa_kv.resize(kv.dsa_layers.size());
      blk->dsa_idx.resize(kv.dsa_layers.size());
      prev_parent = blk;
      new_blks[static_cast<size_t>(i)] = std::move(blk);
    }

    // HCA compressed KV: 1 contiguous D2H per active HCA layer
    std::vector<uint8_t> comp_tmp(static_cast<size_t>(n_new) * HCA_SLOT_BYTES);
    for (size_t l = 0; l < kv.hca_layers.size(); ++l) {
      if (!kv.hca_layers[l].swa_kv) continue;
      ctx.copy_d2h(kv.hca_layers[l].comp_kv,
                   static_cast<size_t>(seq_id) * seq_comp_stride + static_cast<size_t>(first_miss) * HCA_SLOT_BYTES,
                   comp_tmp.data(), comp_tmp.size());
      for (int i = 0; i < n_new; ++i) {
        auto& dst = new_blks[static_cast<size_t>(i)]->hca_comp[l];
        dst.resize(HCA_SLOT_BYTES);
        std::memcpy(dst.data(), comp_tmp.data() + static_cast<size_t>(i) * HCA_SLOT_BYTES, HCA_SLOT_BYTES);
        new_blks[static_cast<size_t>(i)]->bytes += HCA_SLOT_BYTES;
      }
      new_block_bytes_total += comp_tmp.size();
    }

    // DSA NVFP4 KV + FP8 Indexer K: 1 contiguous D2H per active DSA layer
    std::vector<uint8_t> dsa_kv_tmp(static_cast<size_t>(n_new) * block_dsa_kv_bytes);
    std::vector<uint8_t> dsa_idx_tmp(static_cast<size_t>(n_new) * block_dsa_idx_bytes);
    for (size_t l = 0; l < kv.dsa_layers.size(); ++l) {
      if (!kv.dsa_layers[l].kv_nvfp4) continue;
      ctx.copy_d2h(kv.dsa_layers[l].kv_nvfp4,
                   static_cast<size_t>(seq_id) * seq_kv_stride + static_cast<size_t>(first_miss) * block_dsa_kv_bytes,
                   dsa_kv_tmp.data(), dsa_kv_tmp.size());
      ctx.copy_d2h(kv.dsa_layers[l].idx_k_fp8,
                   static_cast<size_t>(seq_id) * seq_idx_stride + static_cast<size_t>(first_miss) * block_dsa_idx_bytes,
                   dsa_idx_tmp.data(), dsa_idx_tmp.size());
      for (int i = 0; i < n_new; ++i) {
        auto& dst_kv = new_blks[static_cast<size_t>(i)]->dsa_kv[l];
        dst_kv.resize(block_dsa_kv_bytes);
        std::memcpy(dst_kv.data(), dsa_kv_tmp.data() + static_cast<size_t>(i) * block_dsa_kv_bytes, block_dsa_kv_bytes);
        auto& dst_ix = new_blks[static_cast<size_t>(i)]->dsa_idx[l];
        dst_ix.resize(block_dsa_idx_bytes);
        std::memcpy(dst_ix.data(), dsa_idx_tmp.data() + static_cast<size_t>(i) * block_dsa_idx_bytes, block_dsa_idx_bytes);
        new_blks[static_cast<size_t>(i)]->bytes += (block_dsa_kv_bytes + block_dsa_idx_bytes);
      }
      new_block_bytes_total += dsa_kv_tmp.size() + dsa_idx_tmp.size();
    }

    for (int i = 0; i < n_new; ++i) {
      blocks[static_cast<size_t>(first_miss + i)] = std::move(new_blks[static_cast<size_t>(i)]);
    }
  }

  size_t total_blocks_bytes = 0;
  for (const KvBlockPtr& blk : blocks) total_blocks_bytes += blk->bytes;
  e->standalone_bytes = e->leaf_bytes + total_blocks_bytes;
  e->blocks = std::move(blocks);

  stat_save_bytes_copied_.fetch_add(e->leaf_bytes + new_block_bytes_total, std::memory_order_relaxed);
  if (first_miss > 0) {
    stat_blocks_reused_.fetch_add(static_cast<uint64_t>(first_miss), std::memory_order_relaxed);
  }

  // Revalidate and publish atomically under lock.
  std::lock_guard<std::mutex> lk(mu_);
  if (epoch_ != save_epoch || hash_mask_ != save_mask || max_bytes_ == 0 || e->standalone_bytes > max_bytes_) {
    if (max_bytes_ > 0 && e->standalone_bytes > max_bytes_) {
      stat_save_skipped_oversize_.fetch_add(1, std::memory_order_relaxed);
    }
    return;
  }

  // Canonicalize newly built suffix blocks against any racing writer that already inserted them.
  {
    const KvBlock* parent_ptr = nullptr;
    bool still_canonical = true;
    for (int b = 0; b < num_blocks; ++b) {
      if (still_canonical) {
        KvBlockPtr existing = find_pool_block_locked(e->blocks[static_cast<size_t>(b)]->key,
                                                     parent_ptr,
                                                     e->blocks[static_cast<size_t>(b)]->tokens.data());
        if (existing) {
          e->blocks[static_cast<size_t>(b)] = existing;
          parent_ptr = existing.get();
          continue;
        }
        still_canonical = false;
      }
      // If an earlier block was swapped to an existing canonical pointer, reparent the first non-canonical child.
      if (b > 0 && e->blocks[static_cast<size_t>(b)]->parent.get() != e->blocks[static_cast<size_t>(b - 1)].get()) {
        auto cloned = std::make_shared<KvBlock>(*e->blocks[static_cast<size_t>(b)]);
        cloned->parent = e->blocks[static_cast<size_t>(b - 1)];
        e->blocks[static_cast<size_t>(b)] = std::move(cloned);
      }
      parent_ptr = e->blocks[static_cast<size_t>(b)].get();
    }
  }

  auto idx_it = index_.find(e->key);
  if (idx_it != index_.end()) {
    for (LruIt existing_it : idx_it->second) {
      const Entry& old_e = **existing_it;
      if (old_e.prefix_len == prefix_len &&
          std::memcmp(old_e.tokens.data(), e->tokens.data(), static_cast<size_t>(prefix_len) * sizeof(int32_t)) == 0) {
        remove_entry_locked(existing_it);
        break;
      }
    }
  }

  evict_for_entry_locked(*e);
  attach_blocks_locked(*e);
  used_bytes_ += e->leaf_bytes;
  lru_.push_front(std::move(e));
  LruIt inserted = lru_.begin();
  index_[(*inserted)->key].push_back(inserted);
  ++len_counts_[prefix_len];
}

bool Ernie55PrefixCache::restore(const HrxContext& ctx, const std::vector<int32_t>& prompt_ids, int prefix_len,
                                 Ernie55KvCache& kv, int seq_id, int* out_draft_anchor_len,
                                 bool* out_is_photon) {
  if (prefix_len < 128 || (prefix_len & 127) != 0) return false;
  if (prefix_len > static_cast<int>(prompt_ids.size()) || prefix_len > kv.max_seq_len) return false;
  if (seq_id < 0 || seq_id >= kv.max_seqs) return false;

  uint64_t snap_epoch = 0;
  uint64_t snap_mask = ~0ULL;
  bool ram_cand = false;
  bool disk_cand = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    ram_cand = (max_bytes_ > 0 && len_counts_.find(prefix_len) != len_counts_.end());
    disk_cand = (disk_max_bytes_ > 0 && disk_len_counts_.find(prefix_len) != disk_len_counts_.end());
    if (!ram_cand && !disk_cand) return false;
    snap_epoch = epoch_;
    snap_mask = hash_mask_;
  }

  EntryPtr pinned;
  if (ram_cand) {
    const BlockHash digest = hash_prefix_final(prompt_ids.data(), prefix_len, snap_epoch, snap_mask, &stat_hash_updates_);
    std::lock_guard<std::mutex> lk(mu_);
    if (max_bytes_ > 0 && epoch_ == snap_epoch && hash_mask_ == snap_mask) {
      PrefixKey key{snap_epoch, kStateVersion, prefix_len, digest};
      auto it = index_.find(key);
      if (it != index_.end()) {
        for (LruIt lru_it : it->second) {
          const Entry& cand = **lru_it;
          if (cand.prefix_len == prefix_len &&
              std::memcmp(cand.tokens.data(), prompt_ids.data(), static_cast<size_t>(prefix_len) * sizeof(int32_t)) == 0) {
            pinned = *lru_it;
            if (pinned->hits < UINT32_MAX) ++pinned->hits;
            lru_.splice(lru_.begin(), lru_, lru_it);
            break;
          }
        }
      }
    }
  }
  if (!pinned) {
    if (disk_cand) {
      return restore_from_disk(ctx, prompt_ids, prefix_len, kv, seq_id, out_draft_anchor_len, out_is_photon);
    }
    return false;
  }

  const Entry& e = *pinned;
  const int num_blocks = static_cast<int>(e.blocks.size());
  const size_t swa_seq_stride = static_cast<size_t>(kv.swa_cap) * HCA_SLOT_BYTES;
  const size_t swa_slot_off = static_cast<size_t>((prefix_len - 128) & (kv.swa_cap - 1)) * HCA_SLOT_BYTES;
  const size_t swa_bytes = static_cast<size_t>(128) * HCA_SLOT_BYTES;
  const size_t comp_bytes = static_cast<size_t>(num_blocks) * HCA_SLOT_BYTES;
  const size_t seq_comp_stride = static_cast<size_t>(kv.max_comp) * HCA_SLOT_BYTES;
  const size_t block_dsa_kv_bytes = static_cast<size_t>(128) * DSA_KV_SLOT_BYTES;
  const size_t block_dsa_idx_bytes = static_cast<size_t>(128) * DSA_IDX_SLOT_BYTES;
  const size_t dsa_kv_bytes = static_cast<size_t>(num_blocks) * block_dsa_kv_bytes;
  const size_t dsa_idx_bytes = static_cast<size_t>(num_blocks) * block_dsa_idx_bytes;
  const size_t seq_kv_stride = static_cast<size_t>(kv.max_seq_len) * DSA_KV_SLOT_BYTES;
  const size_t seq_idx_stride = static_cast<size_t>(kv.max_seq_len) * DSA_IDX_SLOT_BYTES;
  static const std::vector<uint8_t> zeros(COMP_ACC_BYTES, 0);

  // Gather compressed HCA blocks into 1 contiguous buffer per layer -> 1 H2D call per layer.
  std::vector<uint8_t> comp_gather(comp_bytes);
  for (size_t l = 0; l < kv.hca_layers.size(); ++l) {
    if (!kv.hca_layers[l].swa_kv || l >= e.hca_swa.size() || e.hca_swa[l].empty()) continue;
    ctx.copy_h2d(e.hca_swa[l].data(), kv.hca_layers[l].swa_kv,
                 static_cast<size_t>(seq_id) * swa_seq_stride + swa_slot_off, swa_bytes);
    for (int b = 0; b < num_blocks; ++b) {
      std::memcpy(comp_gather.data() + static_cast<size_t>(b) * HCA_SLOT_BYTES,
                  e.blocks[static_cast<size_t>(b)]->hca_comp[l].data(), HCA_SLOT_BYTES);
    }
    ctx.copy_h2d(comp_gather.data(), kv.hca_layers[l].comp_kv,
                 static_cast<size_t>(seq_id) * seq_comp_stride, comp_bytes);
    if (kv.hca_layers[l].comp_accum) {
      ctx.copy_h2d(zeros.data(), kv.hca_layers[l].comp_accum, static_cast<size_t>(seq_id) * COMP_ACC_BYTES, COMP_ACC_BYTES);
      ctx.copy_h2d(zeros.data(), kv.hca_layers[l].comp_gate, static_cast<size_t>(seq_id) * COMP_ACC_BYTES, COMP_ACC_BYTES);
      ctx.copy_h2d(zeros.data(), kv.hca_layers[l].comp_max, static_cast<size_t>(seq_id) * COMP_ACC_BYTES, COMP_ACC_BYTES);
    }
  }

  // Gather DSA NVFP4 + FP8 indexer blocks into 1 contiguous buffer per layer -> 1 H2D call per tensor.
  std::vector<uint8_t> dsa_kv_gather(dsa_kv_bytes);
  std::vector<uint8_t> dsa_idx_gather(dsa_idx_bytes);
  for (size_t l = 0; l < kv.dsa_layers.size(); ++l) {
    if (!kv.dsa_layers[l].kv_nvfp4 || num_blocks <= 0 ||
        l >= e.blocks[0]->dsa_kv.size() || e.blocks[0]->dsa_kv[l].empty()) continue;
    for (int b = 0; b < num_blocks; ++b) {
      std::memcpy(dsa_kv_gather.data() + static_cast<size_t>(b) * block_dsa_kv_bytes,
                  e.blocks[static_cast<size_t>(b)]->dsa_kv[l].data(), block_dsa_kv_bytes);
      std::memcpy(dsa_idx_gather.data() + static_cast<size_t>(b) * block_dsa_idx_bytes,
                  e.blocks[static_cast<size_t>(b)]->dsa_idx[l].data(), block_dsa_idx_bytes);
    }
    ctx.copy_h2d(dsa_kv_gather.data(), kv.dsa_layers[l].kv_nvfp4,
                 static_cast<size_t>(seq_id) * seq_kv_stride, dsa_kv_bytes);
    ctx.copy_h2d(dsa_idx_gather.data(), kv.dsa_layers[l].idx_k_fp8,
                 static_cast<size_t>(seq_id) * seq_idx_stride, dsa_idx_bytes);
  }

  for (size_t d = 0; d < kv.draft_hca_layers.size(); ++d) {
    if (!kv.draft_hca_layers[d].swa_kv || d >= e.draft_swa.size() || e.draft_swa[d].empty()) continue;
    ctx.copy_h2d(e.draft_swa[d].data(), kv.draft_hca_layers[d].swa_kv,
                 static_cast<size_t>(seq_id) * swa_seq_stride + swa_slot_off, swa_bytes);
  }

  int restored_anc = 0;
  const size_t anc_base = static_cast<size_t>(seq_id) * 3ULL;
  if (e.draft_anchor_len > 0 && e.draft_anchor_kvc.size() == 3 &&
      anc_base + 3ULL <= kv.draft_anchor_kvc.size()) {
    bool ok = true;
    for (size_t d = 0; d < 3; ++d) {
      if (!kv.draft_anchor_kvc[anc_base + d] || e.draft_anchor_kvc[d].empty()) {
        ok = false;
        break;
      }
      ctx.copy_h2d(e.draft_anchor_kvc[d].data(), kv.draft_anchor_kvc[anc_base + d],
                   0, e.draft_anchor_kvc[d].size());
    }
    if (ok) restored_anc = e.draft_anchor_len;
  }
  if (out_draft_anchor_len) *out_draft_anchor_len = restored_anc;
  if (out_is_photon) *out_is_photon = e.is_photon;

  stat_restore_hits_.fetch_add(1, std::memory_order_relaxed);
  return true;
}


// -----------------------------------------------------------------------------
// Spec v27.0 NVMe Tier-2 Persistent KV Prefix Cache
// -----------------------------------------------------------------------------

void Ernie55PrefixCache::remove_disk_entry_locked(DiskLruIt it, bool unlink_file) {
  const DiskMeta meta = *it;
  disk_index_.erase(meta.key);
  auto lcit = disk_len_counts_.find(meta.key.prefix_len);
  if (lcit != disk_len_counts_.end()) {
    if (lcit->second <= 1) disk_len_counts_.erase(lcit);
    else --lcit->second;
  }
  if (disk_used_bytes_ >= meta.file_bytes) disk_used_bytes_ -= meta.file_bytes;
  else disk_used_bytes_ = 0;
  disk_lru_.erase(it);
  if (unlink_file && !meta.path.empty()) {
    std::error_code ec;
    std::filesystem::remove(meta.path, ec);
  }
}

void Ernie55PrefixCache::evict_disk_to_fit_locked(size_t needed) {
  while (!disk_lru_.empty() && disk_used_bytes_ + needed > disk_max_bytes_) {
    remove_disk_entry_locked(std::prev(disk_lru_.end()), /*unlink_file=*/true);
  }
}

bool Ernie55PrefixCache::configure_disk_tier(const std::string& dir, size_t max_disk_bytes,
                                             uint64_t model_fingerprint) {
  std::lock_guard<std::mutex> lk(mu_);
  disk_lru_.clear();
  disk_index_.clear();
  disk_len_counts_.clear();
  disk_used_bytes_ = 0;
  disk_dir_.clear();
  disk_max_bytes_ = 0;
  disk_model_fp_ = model_fingerprint;
  if (dir.empty() || max_disk_bytes == 0) return true;

  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    std::fprintf(stderr, "[PrefixCache] Failed to create NVMe Tier-2 dir %s: %s\n",
                 dir.c_str(), ec.message().c_str());
    return false;
  }
  disk_dir_ = dir;
  disk_max_bytes_ = max_disk_bytes;

  struct Scanned {
    std::filesystem::file_time_type mtime;
    DiskMeta meta;
  };
  std::vector<Scanned> found;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (!entry.is_regular_file()) continue;
    const auto p = entry.path();
    const std::string fname = p.filename().string();
    if (fname.find(".tmp.") != std::string::npos) {
      std::error_code rm_ec;
      std::filesystem::remove(p, rm_ec);
      continue;
    }
    if (p.extension() != ".htrkv") continue;
    std::FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) continue;
    DiskHeader hdr{};
    const bool hdr_ok = read_exact(f, &hdr, sizeof(hdr));
    std::fclose(f);
    if (!hdr_ok) continue;
    if (hdr.magic != kDiskMagic || hdr.disk_version != kDiskVersion ||
        hdr.state_version != kStateVersion || hdr.model_fp != model_fingerprint ||
        hdr.header_crc != compute_disk_header_crc(hdr) ||
        hdr.prefix_len < 128 || (hdr.prefix_len & 127) != 0) {
      continue;
    }
    std::error_code sz_ec;
    const uint64_t fsz = std::filesystem::file_size(p, sz_ec);
    if (sz_ec || fsz != sizeof(DiskHeader) + hdr.payload_bytes) continue;

    DiskMeta dm;
    dm.key = DiskKey{hdr.prefix_len, BlockHash{hdr.digest_lo, hdr.digest_hi}};
    dm.path = p.string();
    dm.file_bytes = static_cast<size_t>(fsz);
    dm.draft_anchor_len = hdr.draft_anchor_len;
    dm.is_photon = (hdr.is_photon != 0);
    std::error_code mt_ec;
    auto mt = std::filesystem::last_write_time(p, mt_ec);
    found.push_back(Scanned{mt, std::move(dm)});
  }

  std::sort(found.begin(), found.end(), [](const Scanned& a, const Scanned& b) {
    return a.mtime > b.mtime;
  });
  for (auto& sc : found) {
    if (disk_index_.find(sc.meta.key) != disk_index_.end()) continue;
    disk_used_bytes_ += sc.meta.file_bytes;
    disk_lru_.push_back(std::move(sc.meta));
    DiskLruIt it = std::prev(disk_lru_.end());
    disk_index_[it->key] = it;
    ++disk_len_counts_[it->key.prefix_len];
  }
  evict_disk_to_fit_locked(0);
  std::printf("[PrefixCache] NVMe Tier-2 ready: dir=%s entries=%zu used=%.1f MiB / %.1f GiB\n",
              disk_dir_.c_str(), disk_lru_.size(),
              static_cast<double>(disk_used_bytes_) / (1024.0 * 1024.0),
              static_cast<double>(disk_max_bytes_) / (1024.0 * 1024.0 * 1024.0));
  return true;
}

void Ernie55PrefixCache::save_to_disk(const HrxContext& ctx, const std::vector<int32_t>& prompt_ids,
                                      int prefix_len, const Ernie55KvCache& kv, int seq_id,
                                      int draft_anchor_len, bool is_photon) {
  std::string dir;
  uint64_t fp = 0;
  uint64_t mask = ~0ULL;
  size_t dcap = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (disk_dir_.empty() || disk_max_bytes_ == 0) return;
    dir = disk_dir_;
    fp = disk_model_fp_;
    mask = hash_mask_;
    dcap = disk_max_bytes_;
  }

  const BlockHash digest = hash_prefix_final(prompt_ids.data(), prefix_len, kDiskEpoch, mask, &stat_hash_updates_);
  const DiskKey dkey{prefix_len, digest};
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = disk_index_.find(dkey);
    if (it != disk_index_.end()) {
      disk_lru_.splice(disk_lru_.begin(), disk_lru_, it->second);
      return;
    }
  }

  const int num_blocks = prefix_len / 128;
  const size_t swa_seq_stride = static_cast<size_t>(kv.swa_cap) * HCA_SLOT_BYTES;
  const size_t swa_slot_off = static_cast<size_t>((prefix_len - 128) & (kv.swa_cap - 1)) * HCA_SLOT_BYTES;
  const size_t swa_bytes = static_cast<size_t>(128) * HCA_SLOT_BYTES;
  const size_t comp_bytes = static_cast<size_t>(num_blocks) * HCA_SLOT_BYTES;
  const size_t seq_comp_stride = static_cast<size_t>(kv.max_comp) * HCA_SLOT_BYTES;
  const size_t dsa_kv_bytes = static_cast<size_t>(prefix_len) * DSA_KV_SLOT_BYTES;
  const size_t dsa_idx_bytes = static_cast<size_t>(prefix_len) * DSA_IDX_SLOT_BYTES;
  const size_t seq_kv_stride = static_cast<size_t>(kv.max_seq_len) * DSA_KV_SLOT_BYTES;
  const size_t seq_idx_stride = static_cast<size_t>(kv.max_seq_len) * DSA_IDX_SLOT_BYTES;

  std::vector<uint8_t> hca_mask(kv.hca_layers.size(), 0);
  uint32_t n_hca = 0;
  for (size_t l = 0; l < kv.hca_layers.size(); ++l) {
    if (kv.hca_layers[l].swa_kv) { hca_mask[l] = 1; ++n_hca; }
  }
  std::vector<uint8_t> dsa_mask(kv.dsa_layers.size(), 0);
  uint32_t n_dsa = 0;
  for (size_t l = 0; l < kv.dsa_layers.size(); ++l) {
    if (kv.dsa_layers[l].kv_nvfp4) { dsa_mask[l] = 1; ++n_dsa; }
  }
  std::vector<uint8_t> draft_mask(3, 0);
  uint32_t n_draft = 0;
  for (size_t d = 0; d < std::min<size_t>(3, kv.draft_hca_layers.size()); ++d) {
    if (kv.draft_hca_layers[d].swa_kv) { draft_mask[d] = 1; ++n_draft; }
  }
  int anc_save = 0;
  const size_t anc_base = static_cast<size_t>(seq_id) * 3ULL;
  if (draft_anchor_len > 0 && draft_anchor_len <= 32 && anc_base + 3ULL <= kv.draft_anchor_kvc.size() &&
      kv.draft_anchor_kvc[anc_base] && kv.draft_anchor_kvc[anc_base + 1] && kv.draft_anchor_kvc[anc_base + 2]) {
    anc_save = draft_anchor_len;
  }
  const size_t anc_bytes = static_cast<size_t>(anc_save) * DRAFT_ANCHOR_ROW_BYTES;

  const uint64_t payload_bytes =
      static_cast<uint64_t>(prefix_len) * sizeof(int32_t) +
      static_cast<uint64_t>(hca_mask.size() + dsa_mask.size() + draft_mask.size()) +
      static_cast<uint64_t>(n_hca) * (swa_bytes + comp_bytes) +
      static_cast<uint64_t>(n_draft) * swa_bytes +
      static_cast<uint64_t>(anc_save > 0 ? 3ULL * anc_bytes : 0ULL) +
      static_cast<uint64_t>(n_dsa) * (dsa_kv_bytes + dsa_idx_bytes);
  const size_t total_file_bytes = sizeof(DiskHeader) + static_cast<size_t>(payload_bytes);
  if (total_file_bytes > dcap) return;

  DiskHeader hdr{};
  hdr.magic = kDiskMagic;
  hdr.disk_version = kDiskVersion;
  hdr.state_version = kStateVersion;
  hdr.model_fp = fp;
  hdr.digest_lo = digest.lo;
  hdr.digest_hi = digest.hi;
  hdr.prefix_len = prefix_len;
  hdr.draft_anchor_len = anc_save;
  hdr.is_photon = is_photon ? 1U : 0U;
  hdr.n_hca_active = n_hca;
  hdr.n_dsa_active = n_dsa;
  hdr.n_draft_active = n_draft;
  hdr.hca_layer_count = static_cast<uint32_t>(kv.hca_layers.size());
  hdr.dsa_layer_count = static_cast<uint32_t>(kv.dsa_layers.size());
  hdr.swa_cap = static_cast<uint32_t>(kv.swa_cap);
  hdr.payload_bytes = payload_bytes;
  hdr.header_crc = compute_disk_header_crc(hdr);

  char fname[128];
  std::snprintf(fname, sizeof(fname), "htrkv_%016llx_p%d_%016llx%016llx.htrkv",
                static_cast<unsigned long long>(fp), prefix_len,
                static_cast<unsigned long long>(digest.hi),
                static_cast<unsigned long long>(digest.lo));
  const std::string final_path = (std::filesystem::path(dir) / fname).string();
  const std::string tmp_path = final_path + ".tmp." + std::to_string(static_cast<long long>(::getpid()));

  auto t0 = std::chrono::steady_clock::now();
  std::FILE* f = std::fopen(tmp_path.c_str(), "wb");
  if (!f) return;

  std::vector<char> io_buf(1024 * 1024);
  std::setvbuf(f, io_buf.data(), _IOFBF, io_buf.size());

  bool ok = write_exact(f, &hdr, sizeof(hdr)) &&
            write_exact(f, prompt_ids.data(), static_cast<size_t>(prefix_len) * sizeof(int32_t)) &&
            write_exact(f, hca_mask.data(), hca_mask.size()) &&
            write_exact(f, dsa_mask.data(), dsa_mask.size()) &&
            write_exact(f, draft_mask.data(), draft_mask.size());

  std::vector<uint8_t> tmp_buf;
  if (ok) {
    tmp_buf.resize(std::max(swa_bytes, comp_bytes));
    for (size_t l = 0; l < kv.hca_layers.size() && ok; ++l) {
      if (!hca_mask[l]) continue;
      ctx.copy_d2h(kv.hca_layers[l].swa_kv, static_cast<size_t>(seq_id) * swa_seq_stride + swa_slot_off,
                   tmp_buf.data(), swa_bytes);
      ok = write_exact(f, tmp_buf.data(), swa_bytes);
      if (!ok) break;
      ctx.copy_d2h(kv.hca_layers[l].comp_kv, static_cast<size_t>(seq_id) * seq_comp_stride,
                   tmp_buf.data(), comp_bytes);
      ok = write_exact(f, tmp_buf.data(), comp_bytes);
    }
  }
  if (ok && n_draft > 0) {
    tmp_buf.resize(swa_bytes);
    for (size_t d = 0; d < 3 && ok; ++d) {
      if (!draft_mask[d]) continue;
      ctx.copy_d2h(kv.draft_hca_layers[d].swa_kv, static_cast<size_t>(seq_id) * swa_seq_stride + swa_slot_off,
                   tmp_buf.data(), swa_bytes);
      ok = write_exact(f, tmp_buf.data(), swa_bytes);
    }
  }
  if (ok && anc_save > 0) {
    tmp_buf.resize(anc_bytes);
    for (size_t d = 0; d < 3 && ok; ++d) {
      ctx.copy_d2h(kv.draft_anchor_kvc[anc_base + d], 0, tmp_buf.data(), anc_bytes);
      ok = write_exact(f, tmp_buf.data(), anc_bytes);
    }
  }
  if (ok && n_dsa > 0) {
    tmp_buf.resize(std::max(dsa_kv_bytes, dsa_idx_bytes));
    advise_nohugepage_if_large(tmp_buf.data(), tmp_buf.size());
    for (size_t l = 0; l < kv.dsa_layers.size() && ok; ++l) {
      if (!dsa_mask[l]) continue;
      ctx.copy_d2h(kv.dsa_layers[l].kv_nvfp4, static_cast<size_t>(seq_id) * seq_kv_stride,
                   tmp_buf.data(), dsa_kv_bytes);
      ok = write_exact(f, tmp_buf.data(), dsa_kv_bytes);
      if (!ok) break;
      ctx.copy_d2h(kv.dsa_layers[l].idx_k_fp8, static_cast<size_t>(seq_id) * seq_idx_stride,
                   tmp_buf.data(), dsa_idx_bytes);
      ok = write_exact(f, tmp_buf.data(), dsa_idx_bytes);
    }
  }

  if (std::fflush(f) != 0) ok = false;
  if (std::fclose(f) != 0) ok = false;

  if (!ok) {
    std::error_code rm_ec;
    std::filesystem::remove(tmp_path, rm_ec);
    return;
  }

  std::error_code ren_ec;
  std::filesystem::rename(tmp_path, final_path, ren_ec);
  if (ren_ec) {
    std::error_code rm_ec;
    std::filesystem::remove(tmp_path, rm_ec);
    return;
  }

  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (disk_max_bytes_ == 0 || disk_dir_ != dir) return;
    auto old_it = disk_index_.find(dkey);
    if (old_it != disk_index_.end()) {
      remove_disk_entry_locked(old_it->second, /*unlink_file=*/false);
    }
    evict_disk_to_fit_locked(total_file_bytes);
    DiskMeta dm;
    dm.key = dkey;
    dm.path = final_path;
    dm.file_bytes = total_file_bytes;
    dm.draft_anchor_len = anc_save;
    dm.is_photon = is_photon;
    disk_lru_.push_front(std::move(dm));
    DiskLruIt it = disk_lru_.begin();
    disk_index_[dkey] = it;
    ++disk_len_counts_[prefix_len];
    disk_used_bytes_ += total_file_bytes;
  }
  stat_disk_saves_.fetch_add(1, std::memory_order_relaxed);
  const double mib = static_cast<double>(total_file_bytes) / (1024.0 * 1024.0);
  std::printf("[PrefixCache] NVMe Tier-2 SAVE: prefix_len=%d (%.1f MiB in %.1f ms, %.2f GiB/s)\n",
              prefix_len, mib, ms, ms > 0.01 ? (mib / 1024.0) / (ms / 1000.0) : 0.0);
}

bool Ernie55PrefixCache::restore_from_disk(const HrxContext& ctx, const std::vector<int32_t>& prompt_ids,
                                           int prefix_len, Ernie55KvCache& kv, int seq_id,
                                           int* out_draft_anchor_len, bool* out_is_photon) {
  uint64_t fp = 0;
  uint64_t mask = ~0ULL;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (disk_max_bytes_ == 0 || disk_len_counts_.find(prefix_len) == disk_len_counts_.end()) return false;
    fp = disk_model_fp_;
    mask = hash_mask_;
  }
  const BlockHash digest = hash_prefix_final(prompt_ids.data(), prefix_len, kDiskEpoch, mask, &stat_hash_updates_);
  const DiskKey dkey{prefix_len, digest};
  std::string path;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = disk_index_.find(dkey);
    if (it == disk_index_.end()) return false;
    path = it->second->path;
    disk_lru_.splice(disk_lru_.begin(), disk_lru_, it->second);
  }

  auto t0 = std::chrono::steady_clock::now();
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = disk_index_.find(dkey);
    if (it != disk_index_.end()) remove_disk_entry_locked(it->second, /*unlink_file=*/false);
    return false;
  }
  std::vector<char> io_buf(1024 * 1024);
  std::setvbuf(f, io_buf.data(), _IOFBF, io_buf.size());

  DiskHeader hdr{};
  bool ok = read_exact(f, &hdr, sizeof(hdr)) &&
            hdr.magic == kDiskMagic &&
            hdr.disk_version == kDiskVersion &&
            hdr.state_version == kStateVersion &&
            hdr.model_fp == fp &&
            hdr.header_crc == compute_disk_header_crc(hdr) &&
            hdr.prefix_len == prefix_len &&
            hdr.hca_layer_count == kv.hca_layers.size() &&
            hdr.dsa_layer_count == kv.dsa_layers.size() &&
            hdr.swa_cap == static_cast<uint32_t>(kv.swa_cap);
  if (!ok) { std::fclose(f); return false; }

  std::vector<int32_t> file_toks(static_cast<size_t>(prefix_len));
  if (!read_exact(f, file_toks.data(), static_cast<size_t>(prefix_len) * sizeof(int32_t)) ||
      std::memcmp(file_toks.data(), prompt_ids.data(), static_cast<size_t>(prefix_len) * sizeof(int32_t)) != 0) {
    std::fclose(f);
    return false;
  }

  std::vector<uint8_t> hca_mask(hdr.hca_layer_count);
  std::vector<uint8_t> dsa_mask(hdr.dsa_layer_count);
  std::vector<uint8_t> draft_mask(3);
  if (!read_exact(f, hca_mask.data(), hca_mask.size()) ||
      !read_exact(f, dsa_mask.data(), dsa_mask.size()) ||
      !read_exact(f, draft_mask.data(), draft_mask.size())) {
    std::fclose(f);
    return false;
  }

  const int num_blocks = prefix_len / 128;
  const size_t swa_seq_stride = static_cast<size_t>(kv.swa_cap) * HCA_SLOT_BYTES;
  const size_t swa_slot_off = static_cast<size_t>((prefix_len - 128) & (kv.swa_cap - 1)) * HCA_SLOT_BYTES;
  const size_t swa_bytes = static_cast<size_t>(128) * HCA_SLOT_BYTES;
  const size_t comp_bytes = static_cast<size_t>(num_blocks) * HCA_SLOT_BYTES;
  const size_t seq_comp_stride = static_cast<size_t>(kv.max_comp) * HCA_SLOT_BYTES;
  const size_t dsa_kv_bytes = static_cast<size_t>(prefix_len) * DSA_KV_SLOT_BYTES;
  const size_t dsa_idx_bytes = static_cast<size_t>(prefix_len) * DSA_IDX_SLOT_BYTES;
  const size_t seq_kv_stride = static_cast<size_t>(kv.max_seq_len) * DSA_KV_SLOT_BYTES;
  const size_t seq_idx_stride = static_cast<size_t>(kv.max_seq_len) * DSA_IDX_SLOT_BYTES;
  static const std::vector<uint8_t> zeros(COMP_ACC_BYTES, 0);

  std::vector<uint8_t> tmp_buf(std::max(swa_bytes, comp_bytes));
  for (size_t l = 0; l < kv.hca_layers.size(); ++l) {
    if (!hca_mask[l]) continue;
    if (!read_exact(f, tmp_buf.data(), swa_bytes)) { std::fclose(f); return false; }
    if (kv.hca_layers[l].swa_kv) {
      ctx.copy_h2d(tmp_buf.data(), kv.hca_layers[l].swa_kv,
                   static_cast<size_t>(seq_id) * swa_seq_stride + swa_slot_off, swa_bytes);
    }
    if (!read_exact(f, tmp_buf.data(), comp_bytes)) { std::fclose(f); return false; }
    if (kv.hca_layers[l].comp_kv) {
      ctx.copy_h2d(tmp_buf.data(), kv.hca_layers[l].comp_kv,
                   static_cast<size_t>(seq_id) * seq_comp_stride, comp_bytes);
    }
    if (kv.hca_layers[l].comp_accum) {
      ctx.copy_h2d(zeros.data(), kv.hca_layers[l].comp_accum, static_cast<size_t>(seq_id) * COMP_ACC_BYTES, COMP_ACC_BYTES);
      ctx.copy_h2d(zeros.data(), kv.hca_layers[l].comp_gate, static_cast<size_t>(seq_id) * COMP_ACC_BYTES, COMP_ACC_BYTES);
      ctx.copy_h2d(zeros.data(), kv.hca_layers[l].comp_max, static_cast<size_t>(seq_id) * COMP_ACC_BYTES, COMP_ACC_BYTES);
    }
  }

  tmp_buf.resize(swa_bytes);
  for (size_t d = 0; d < 3; ++d) {
    if (!draft_mask[d]) continue;
    if (!read_exact(f, tmp_buf.data(), swa_bytes)) { std::fclose(f); return false; }
    if (d < kv.draft_hca_layers.size() && kv.draft_hca_layers[d].swa_kv) {
      ctx.copy_h2d(tmp_buf.data(), kv.draft_hca_layers[d].swa_kv,
                   static_cast<size_t>(seq_id) * swa_seq_stride + swa_slot_off, swa_bytes);
    }
  }

  int restored_anc = 0;
  if (hdr.draft_anchor_len > 0 && hdr.draft_anchor_len <= 32) {
    const size_t anc_bytes = static_cast<size_t>(hdr.draft_anchor_len) * DRAFT_ANCHOR_ROW_BYTES;
    const size_t anc_base = static_cast<size_t>(seq_id) * 3ULL;
    tmp_buf.resize(anc_bytes);
    bool anc_ok = (anc_base + 3ULL <= kv.draft_anchor_kvc.size());
    for (size_t d = 0; d < 3; ++d) {
      if (!read_exact(f, tmp_buf.data(), anc_bytes)) { std::fclose(f); return false; }
      if (anc_ok && kv.draft_anchor_kvc[anc_base + d]) {
        ctx.copy_h2d(tmp_buf.data(), kv.draft_anchor_kvc[anc_base + d], 0, anc_bytes);
      } else {
        anc_ok = false;
      }
    }
    if (anc_ok) restored_anc = hdr.draft_anchor_len;
  }

  if (hdr.n_dsa_active > 0) {
    tmp_buf.resize(std::max(dsa_kv_bytes, dsa_idx_bytes));
    advise_nohugepage_if_large(tmp_buf.data(), tmp_buf.size());
    for (size_t l = 0; l < kv.dsa_layers.size(); ++l) {
      if (!dsa_mask[l]) continue;
      if (!read_exact(f, tmp_buf.data(), dsa_kv_bytes)) { std::fclose(f); return false; }
      if (kv.dsa_layers[l].kv_nvfp4) {
        ctx.copy_h2d(tmp_buf.data(), kv.dsa_layers[l].kv_nvfp4,
                     static_cast<size_t>(seq_id) * seq_kv_stride, dsa_kv_bytes);
      }
      if (!read_exact(f, tmp_buf.data(), dsa_idx_bytes)) { std::fclose(f); return false; }
      if (kv.dsa_layers[l].idx_k_fp8) {
        ctx.copy_h2d(tmp_buf.data(), kv.dsa_layers[l].idx_k_fp8,
                     static_cast<size_t>(seq_id) * seq_idx_stride, dsa_idx_bytes);
      }
    }
  }
  std::fclose(f);

  if (out_draft_anchor_len) *out_draft_anchor_len = restored_anc;
  if (out_is_photon) *out_is_photon = (hdr.is_photon != 0);
  stat_restore_hits_.fetch_add(1, std::memory_order_relaxed);
  stat_disk_restore_hits_.fetch_add(1, std::memory_order_relaxed);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  const double mib = static_cast<double>(sizeof(DiskHeader) + hdr.payload_bytes) / (1024.0 * 1024.0);
  std::printf("[PrefixCache] NVMe Tier-2 HIT: prefix_len=%d (%.1f MiB restored in %.1f ms, %.2f GiB/s)\n",
              prefix_len, mib, ms, ms > 0.01 ? (mib / 1024.0) / (ms / 1000.0) : 0.0);
  return true;
}

}  // namespace htr
