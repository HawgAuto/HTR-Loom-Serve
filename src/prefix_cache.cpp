#include "prefix_cache.hpp"

#include <algorithm>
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
constexpr uint64_t kPrefixHashSeed = 0x243f6a8885a308d3ULL;

inline uint64_t splitmix64(uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline uint64_t roll_token(uint64_t state, int32_t tok) noexcept {
  return splitmix64(state ^ static_cast<uint64_t>(static_cast<uint32_t>(tok)));
}

inline uint64_t finalize_prefix_hash(uint64_t state, int len, uint64_t mask) noexcept {
  uint64_t h = splitmix64(state ^ (static_cast<uint64_t>(static_cast<uint32_t>(len)) * 0x9e3779b97f4a7c15ULL));
  return h & mask;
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
  return s;
}

void Ernie55PrefixCache::reset_stats() {
  stat_hash_updates_.store(0, std::memory_order_relaxed);
  stat_save_skipped_oversize_.store(0, std::memory_order_relaxed);
  stat_save_bytes_copied_.store(0, std::memory_order_relaxed);
  stat_restore_hits_.store(0, std::memory_order_relaxed);
  stat_lookup_misses_.store(0, std::memory_order_relaxed);
}

void Ernie55PrefixCache::set_hash_mask_for_test(uint64_t mask) {
  std::lock_guard<std::mutex> lk(mu_);
  index_.clear();
  lru_.clear();
  len_counts_.clear();
  used_bytes_ = 0;
  ++epoch_;
  hash_mask_ = mask;
}

void Ernie55PrefixCache::set_max_bytes(size_t max_bytes) {
  std::lock_guard<std::mutex> lk(mu_);
  max_bytes_ = max_bytes;
  if (max_bytes_ == 0) {
    index_.clear();
    lru_.clear();
    len_counts_.clear();
    used_bytes_ = 0;
    ++epoch_;
    return;
  }
  evict_to_fit_locked(0);
}

void Ernie55PrefixCache::clear() {
  std::lock_guard<std::mutex> lk(mu_);
  index_.clear();
  lru_.clear();
  len_counts_.clear();
  used_bytes_ = 0;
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

uint64_t Ernie55PrefixCache::hash_prefix_full(const int32_t* toks, int len, uint64_t mask,
                                              std::atomic<uint64_t>* hash_counter) {
  uint64_t state = kPrefixHashSeed;
  for (int i = 0; i < len; ++i) {
    state = roll_token(state, toks[i]);
  }
  if (hash_counter && len > 0) {
    hash_counter->fetch_add(static_cast<uint64_t>(len), std::memory_order_relaxed);
  }
  return finalize_prefix_hash(state, len, mask);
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
  used_bytes_ -= e.total_bytes;
  lru_.erase(it);
}

void Ernie55PrefixCache::evict_to_fit_locked(size_t needed) {
  while (!lru_.empty() && used_bytes_ + needed > max_bytes_) {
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

  // Single linear rolling-hash pass outside lock up to the longest eligible resident length.
  const int scan_limit = cand_lens.back();
  std::vector<std::pair<int, uint64_t>> probes;
  probes.reserve(cand_lens.size());
  uint64_t state = kPrefixHashSeed;
  size_t next_idx = 0;
  for (int i = 0; i < scan_limit; ++i) {
    state = roll_token(state, prompt_ids[i]);
    if (i + 1 == cand_lens[next_idx]) {
      probes.emplace_back(cand_lens[next_idx], finalize_prefix_hash(state, cand_lens[next_idx], snap_mask));
      ++next_idx;
    }
  }
  stat_hash_updates_.fetch_add(static_cast<uint64_t>(scan_limit), std::memory_order_relaxed);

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
                              const Ernie55KvCache& kv, int seq_id, int draft_anchor_len) {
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

  // Perform all allocations, hashing, and D2H copies OUTSIDE mu_ into a private Entry.
  auto e = std::make_shared<Entry>();
  e->prefix_len = prefix_len;
  e->tokens.assign(prompt_ids.begin(), prompt_ids.begin() + prefix_len);
  const uint64_t digest = hash_prefix_full(e->tokens.data(), prefix_len, save_mask, &stat_hash_updates_);
  e->key = PrefixKey{save_epoch, kStateVersion, prefix_len, digest};
  e->total_bytes = 0;

  const size_t swa_seq_stride = static_cast<size_t>(kv.swa_cap) * HCA_SLOT_BYTES;
  const size_t swa_slot_off = static_cast<size_t>((prefix_len - 128) & (kv.swa_cap - 1)) * HCA_SLOT_BYTES;
  const size_t swa_bytes = static_cast<size_t>(128) * HCA_SLOT_BYTES;
  const size_t comp_bytes = static_cast<size_t>(prefix_len / 128) * HCA_SLOT_BYTES;
  const size_t seq_comp_stride = static_cast<size_t>(kv.max_comp) * HCA_SLOT_BYTES;
  const size_t dsa_kv_bytes = static_cast<size_t>(prefix_len) * DSA_KV_SLOT_BYTES;
  const size_t dsa_idx_bytes = static_cast<size_t>(prefix_len) * DSA_IDX_SLOT_BYTES;
  const size_t seq_kv_stride = static_cast<size_t>(kv.max_seq_len) * DSA_KV_SLOT_BYTES;
  const size_t seq_idx_stride = static_cast<size_t>(kv.max_seq_len) * DSA_IDX_SLOT_BYTES;

  e->hca_swa.resize(kv.hca_layers.size());
  e->hca_comp.resize(kv.hca_layers.size());
  for (size_t l = 0; l < kv.hca_layers.size(); ++l) {
    if (!kv.hca_layers[l].swa_kv) continue;
    e->hca_swa[l].resize(swa_bytes);
    ctx.copy_d2h(kv.hca_layers[l].swa_kv, static_cast<size_t>(seq_id) * swa_seq_stride + swa_slot_off,
                 e->hca_swa[l].data(), swa_bytes);
    e->total_bytes += swa_bytes;

    e->hca_comp[l].resize(comp_bytes);
    ctx.copy_d2h(kv.hca_layers[l].comp_kv, static_cast<size_t>(seq_id) * seq_comp_stride,
                 e->hca_comp[l].data(), comp_bytes);
    e->total_bytes += comp_bytes;
  }

  e->dsa_kv.resize(kv.dsa_layers.size());
  e->dsa_idx.resize(kv.dsa_layers.size());
  for (size_t l = 0; l < kv.dsa_layers.size(); ++l) {
    if (!kv.dsa_layers[l].kv_nvfp4) continue;
    e->dsa_kv[l].resize(dsa_kv_bytes);
    ctx.copy_d2h(kv.dsa_layers[l].kv_nvfp4, static_cast<size_t>(seq_id) * seq_kv_stride,
                 e->dsa_kv[l].data(), dsa_kv_bytes);
    e->total_bytes += dsa_kv_bytes;

    e->dsa_idx[l].resize(dsa_idx_bytes);
    ctx.copy_d2h(kv.dsa_layers[l].idx_k_fp8, static_cast<size_t>(seq_id) * seq_idx_stride,
                 e->dsa_idx[l].data(), dsa_idx_bytes);
    e->total_bytes += dsa_idx_bytes;
  }

  e->draft_swa.resize(kv.draft_hca_layers.size());
  for (size_t d = 0; d < kv.draft_hca_layers.size(); ++d) {
    if (!kv.draft_hca_layers[d].swa_kv) continue;
    e->draft_swa[d].resize(swa_bytes);
    ctx.copy_d2h(kv.draft_hca_layers[d].swa_kv, static_cast<size_t>(seq_id) * swa_seq_stride + swa_slot_off,
                 e->draft_swa[d].data(), swa_bytes);
    e->total_bytes += swa_bytes;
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
      e->total_bytes += anc_bytes;
      any_anc = true;
    }
    if (any_anc) e->draft_anchor_len = draft_anchor_len;
  }

  stat_save_bytes_copied_.fetch_add(e->total_bytes, std::memory_order_relaxed);

  // Revalidate and publish atomically under lock.
  std::lock_guard<std::mutex> lk(mu_);
  if (epoch_ != save_epoch || hash_mask_ != save_mask || max_bytes_ == 0 || e->total_bytes > max_bytes_) {
    if (max_bytes_ > 0 && e->total_bytes > max_bytes_) {
      stat_save_skipped_oversize_.fetch_add(1, std::memory_order_relaxed);
    }
    return;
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

  evict_to_fit_locked(e->total_bytes);
  used_bytes_ += e->total_bytes;
  lru_.push_front(std::move(e));
  LruIt inserted = lru_.begin();
  index_[(*inserted)->key].push_back(inserted);
  ++len_counts_[prefix_len];
}

bool Ernie55PrefixCache::restore(const HrxContext& ctx, const std::vector<int32_t>& prompt_ids, int prefix_len,
                                 Ernie55KvCache& kv, int seq_id, int* out_draft_anchor_len) {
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

  const uint64_t digest = hash_prefix_full(prompt_ids.data(), prefix_len, snap_mask, &stat_hash_updates_);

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
  const size_t swa_seq_stride = static_cast<size_t>(kv.swa_cap) * HCA_SLOT_BYTES;
  const size_t swa_slot_off = static_cast<size_t>((prefix_len - 128) & (kv.swa_cap - 1)) * HCA_SLOT_BYTES;
  const size_t swa_bytes = static_cast<size_t>(128) * HCA_SLOT_BYTES;
  const size_t comp_bytes = static_cast<size_t>(prefix_len / 128) * HCA_SLOT_BYTES;
  const size_t seq_comp_stride = static_cast<size_t>(kv.max_comp) * HCA_SLOT_BYTES;
  const size_t dsa_kv_bytes = static_cast<size_t>(prefix_len) * DSA_KV_SLOT_BYTES;
  const size_t dsa_idx_bytes = static_cast<size_t>(prefix_len) * DSA_IDX_SLOT_BYTES;
  const size_t seq_kv_stride = static_cast<size_t>(kv.max_seq_len) * DSA_KV_SLOT_BYTES;
  const size_t seq_idx_stride = static_cast<size_t>(kv.max_seq_len) * DSA_IDX_SLOT_BYTES;
  static const std::vector<uint8_t> zeros(COMP_ACC_BYTES, 0);

  for (size_t l = 0; l < kv.hca_layers.size(); ++l) {
    if (!kv.hca_layers[l].swa_kv || l >= e.hca_swa.size() || e.hca_swa[l].empty()) continue;
    ctx.copy_h2d(e.hca_swa[l].data(), kv.hca_layers[l].swa_kv,
                 static_cast<size_t>(seq_id) * swa_seq_stride + swa_slot_off, swa_bytes);
    ctx.copy_h2d(e.hca_comp[l].data(), kv.hca_layers[l].comp_kv,
                 static_cast<size_t>(seq_id) * seq_comp_stride, comp_bytes);
    if (kv.hca_layers[l].comp_accum) {
      ctx.copy_h2d(zeros.data(), kv.hca_layers[l].comp_accum, static_cast<size_t>(seq_id) * COMP_ACC_BYTES, COMP_ACC_BYTES);
      ctx.copy_h2d(zeros.data(), kv.hca_layers[l].comp_gate, static_cast<size_t>(seq_id) * COMP_ACC_BYTES, COMP_ACC_BYTES);
      ctx.copy_h2d(zeros.data(), kv.hca_layers[l].comp_max, static_cast<size_t>(seq_id) * COMP_ACC_BYTES, COMP_ACC_BYTES);
    }
  }

  for (size_t l = 0; l < kv.dsa_layers.size(); ++l) {
    if (!kv.dsa_layers[l].kv_nvfp4 || l >= e.dsa_kv.size() || e.dsa_kv[l].empty()) continue;
    ctx.copy_h2d(e.dsa_kv[l].data(), kv.dsa_layers[l].kv_nvfp4,
                 static_cast<size_t>(seq_id) * seq_kv_stride, dsa_kv_bytes);
    ctx.copy_h2d(e.dsa_idx[l].data(), kv.dsa_layers[l].idx_k_fp8,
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

  stat_restore_hits_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

}  // namespace htr
