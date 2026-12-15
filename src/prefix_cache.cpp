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
#include <cstring>
#include <limits>
#include <utility>

namespace htr {

namespace {
constexpr size_t HCA_SLOT_BYTES = 584;
constexpr size_t DSA_KV_SLOT_BYTES = 352;
constexpr size_t DSA_IDX_SLOT_BYTES = 132;
constexpr size_t COMP_ACC_BYTES = 512 * sizeof(float);
constexpr size_t DRAFT_ANCHOR_ROW_BYTES = 512 * 2;  // BF16 [n_anc, 512]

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
  return max_bytes_ > 0;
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
  {
    std::lock_guard<std::mutex> lk(mu_);
    s.unique_blocks = unique_blocks_;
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
  {
    std::lock_guard<std::mutex> lk(mu_);
    cap = max_bytes_;
  }
  if (cap == 0 || prefix_len < 128 || (prefix_len & 127) != 0 || prefix_len > kv.max_seq_len) {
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
  est.eligible = (payload > 0 && payload <= cap);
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

void Ernie55PrefixCache::evict_to_fit_locked(size_t needed) {
  while (!lru_.empty() && used_bytes_ + needed > max_bytes_) {
    remove_entry_locked(std::prev(lru_.end()));
  }
}

void Ernie55PrefixCache::evict_for_entry_locked(const Entry& e) {
  while (!lru_.empty() && used_bytes_ + incremental_bytes_locked(e) > max_bytes_) {
    remove_entry_locked(std::prev(lru_.end()));
  }
}

int Ernie55PrefixCache::lookup_longest(const std::vector<int32_t>& prompt_ids, int max_prefix_len) const {
  const int N = static_cast<int>(prompt_ids.size());
  if (N <= 128 || max_prefix_len < 128) return 0;
  const int upper_limit = std::min(N - 1, max_prefix_len) & ~127;
  if (upper_limit < 128) return 0;

  std::vector<int> cand_lens;
  uint64_t snap_epoch = 0;
  uint64_t snap_mask = ~0ULL;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (max_bytes_ == 0 || len_counts_.empty()) return 0;
    snap_epoch = epoch_;
    snap_mask = hash_mask_;
    for (const auto& [len, cnt] : len_counts_) {
      if (len > upper_limit) break;
      if (cnt > 0) cand_lens.push_back(len);
    }
  }
  if (cand_lens.empty()) {
    stat_lookup_misses_.fetch_add(1, std::memory_order_relaxed);
    return 0;
  }

  // Single linear BLAKE3-128 block-chain pass outside lock up to the longest eligible resident length.
  const int scan_limit = cand_lens.back();
  const int num_blocks = scan_limit / 128;
  std::vector<BlockHash> block_hashes;
  hash_prefix_blocks(prompt_ids.data(), num_blocks, snap_epoch, snap_mask, block_hashes, &stat_hash_updates_);

  std::vector<std::pair<int, BlockHash>> probes;
  probes.reserve(cand_lens.size());
  for (int len : cand_lens) {
    probes.emplace_back(len, block_hashes[static_cast<size_t>(len / 128 - 1)]);
  }

  // Probe longest-first under lock with collision chain + exact token comparison.
  std::lock_guard<std::mutex> lk(mu_);
  if (max_bytes_ == 0 || epoch_ != snap_epoch || hash_mask_ != snap_mask) {
    stat_lookup_misses_.fetch_add(1, std::memory_order_relaxed);
    return 0;
  }
  for (auto pit = probes.rbegin(); pit != probes.rend(); ++pit) {
    PrefixKey key{snap_epoch, kStateVersion, pit->first, pit->second};
    auto it = index_.find(key);
    if (it == index_.end()) continue;
    for (LruIt lru_it : it->second) {
      const Entry& e = **lru_it;
      if (e.prefix_len == pit->first &&
          std::memcmp(e.tokens.data(), prompt_ids.data(), static_cast<size_t>(pit->first) * sizeof(int32_t)) == 0) {
        return pit->first;
      }
    }
  }
  stat_lookup_misses_.fetch_add(1, std::memory_order_relaxed);
  return 0;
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

  const int num_blocks = prefix_len / 128;
  uint64_t save_epoch = 0;
  uint64_t save_mask = ~0ULL;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (max_bytes_ == 0 || est.payload_bytes > max_bytes_) {
      if (max_bytes_ > 0 && est.payload_bytes > max_bytes_) {
        stat_save_skipped_oversize_.fetch_add(1, std::memory_order_relaxed);
      }
      return;
    }
    save_epoch = epoch_;
    save_mask = hash_mask_;
  }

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
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (max_bytes_ == 0 || len_counts_.find(prefix_len) == len_counts_.end()) return false;
    snap_epoch = epoch_;
    snap_mask = hash_mask_;
  }

  const BlockHash digest = hash_prefix_final(prompt_ids.data(), prefix_len, snap_epoch, snap_mask, &stat_hash_updates_);

  // Pin immutable entry under lock and update LRU; release lock before H2D copies.
  EntryPtr pinned;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (max_bytes_ == 0 || epoch_ != snap_epoch || hash_mask_ != snap_mask) return false;
    PrefixKey key{snap_epoch, kStateVersion, prefix_len, digest};
    auto it = index_.find(key);
    if (it == index_.end()) return false;
    for (LruIt lru_it : it->second) {
      const Entry& cand = **lru_it;
      if (cand.prefix_len == prefix_len &&
          std::memcmp(cand.tokens.data(), prompt_ids.data(), static_cast<size_t>(prefix_len) * sizeof(int32_t)) == 0) {
        pinned = *lru_it;
        lru_.splice(lru_.begin(), lru_, lru_it);
        break;
      }
    }
  }
  if (!pinned) return false;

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

}  // namespace htr
