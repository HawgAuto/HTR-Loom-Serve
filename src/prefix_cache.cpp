#include "prefix_cache.hpp"

#include <algorithm>
#include <cstring>

namespace htr {

namespace {
constexpr size_t HCA_SLOT_BYTES = 584;
constexpr size_t DSA_KV_SLOT_BYTES = 352;
constexpr size_t DSA_IDX_SLOT_BYTES = 132;
constexpr size_t COMP_ACC_BYTES = 512 * sizeof(float);

inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
}  // namespace

Ernie55PrefixCache::Ernie55PrefixCache(size_t max_bytes) : max_bytes_(max_bytes) {}

size_t Ernie55PrefixCache::used_bytes() const {
  std::lock_guard<std::mutex> lk(mu_);
  return used_bytes_;
}

size_t Ernie55PrefixCache::num_entries() const {
  std::lock_guard<std::mutex> lk(mu_);
  return lru_.size();
}

void Ernie55PrefixCache::clear() {
  std::lock_guard<std::mutex> lk(mu_);
  index_.clear();
  lru_.clear();
  used_bytes_ = 0;
}

uint64_t Ernie55PrefixCache::hash_prefix(const int32_t* toks, int len) {
  uint64_t h = 0x243f6a8885a308d3ULL ^ static_cast<uint64_t>(len);
  for (int i = 0; i < len; ++i) {
    h = splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(toks[i])) + 0x9e3779b97f4a7c15ULL));
  }
  return h;
}

int Ernie55PrefixCache::lookup_longest(const std::vector<int32_t>& prompt_ids, int max_prefix_len) const {
  if (max_bytes_ == 0) return 0;
  const int lim = std::min(static_cast<int>(prompt_ids.size()) - 1, max_prefix_len);
  const int max_b = (lim / 128) * 128;
  if (max_b < 128) return 0;

  std::lock_guard<std::mutex> lk(mu_);
  if (index_.empty()) return 0;

  int best = 0;
  for (int p = max_b; p >= 128; p -= 128) {
    uint64_t h = hash_prefix(prompt_ids.data(), p);
    auto it = index_.find(h);
    if (it != index_.end()) {
      const Entry& e = *(it->second);
      if (e.prefix_len == p && std::memcmp(e.tokens.data(), prompt_ids.data(), size_t(p) * 4) == 0) {
        best = p;
        break;
      }
    }
  }
  return best;
}

void Ernie55PrefixCache::evict_to_fit_locked(size_t needed) {
  while (!lru_.empty() && used_bytes_ + needed > max_bytes_) {
    const auto& back = lru_.back();
    used_bytes_ -= back.total_bytes;
    index_.erase(back.hash);
    lru_.pop_back();
  }
}

void Ernie55PrefixCache::save(const HrxContext& ctx, const std::vector<int32_t>& prompt_ids, int prefix_len,
                              const Ernie55KvCache& kv, int seq_id) {
  if (max_bytes_ == 0 || prefix_len < 128 || (prefix_len & 127) != 0) return;
  if (prefix_len > static_cast<int>(prompt_ids.size()) || prefix_len > kv.max_seq_len) return;

  const uint64_t h = hash_prefix(prompt_ids.data(), prefix_len);
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = index_.find(h);
    if (it != index_.end() && it->second->prefix_len == prefix_len &&
        std::memcmp(it->second->tokens.data(), prompt_ids.data(), size_t(prefix_len) * 4) == 0) {
      lru_.splice(lru_.begin(), lru_, it->second);
      return;
    }
  }

  Entry e;
  e.hash = h;
  e.prefix_len = prefix_len;
  e.tokens.assign(prompt_ids.begin(), prompt_ids.begin() + prefix_len);
  const int n_comp = prefix_len / 128;
  const size_t swa_seq_stride = size_t(kv.swa_cap) * HCA_SLOT_BYTES;
  const size_t swa_slot_off = size_t((prefix_len - 128) & (kv.swa_cap - 1)) * HCA_SLOT_BYTES;
  const size_t swa_bytes = size_t(128) * HCA_SLOT_BYTES;
  const size_t comp_bytes = size_t(n_comp) * HCA_SLOT_BYTES;
  const size_t seq_comp_stride = size_t(kv.max_comp) * HCA_SLOT_BYTES;
  const size_t dsa_kv_bytes = size_t(prefix_len) * DSA_KV_SLOT_BYTES;
  const size_t dsa_idx_bytes = size_t(prefix_len) * DSA_IDX_SLOT_BYTES;
  const size_t seq_kv_stride = size_t(kv.max_seq_len) * DSA_KV_SLOT_BYTES;
  const size_t seq_idx_stride = size_t(kv.max_seq_len) * DSA_IDX_SLOT_BYTES;

  e.hca_swa.resize(kv.hca_layers.size());
  e.hca_comp.resize(kv.hca_layers.size());
  for (size_t l = 0; l < kv.hca_layers.size(); ++l) {
    if (!kv.hca_layers[l].swa_kv) continue;
    e.hca_swa[l].resize(swa_bytes);
    ctx.copy_d2h(kv.hca_layers[l].swa_kv, size_t(seq_id) * swa_seq_stride + swa_slot_off, e.hca_swa[l].data(), swa_bytes);
    e.total_bytes += swa_bytes;

    e.hca_comp[l].resize(comp_bytes);
    ctx.copy_d2h(kv.hca_layers[l].comp_kv, size_t(seq_id) * seq_comp_stride, e.hca_comp[l].data(), comp_bytes);
    e.total_bytes += comp_bytes;
  }

  e.dsa_kv.resize(kv.dsa_layers.size());
  e.dsa_idx.resize(kv.dsa_layers.size());
  for (size_t l = 0; l < kv.dsa_layers.size(); ++l) {
    if (!kv.dsa_layers[l].kv_nvfp4) continue;
    e.dsa_kv[l].resize(dsa_kv_bytes);
    ctx.copy_d2h(kv.dsa_layers[l].kv_nvfp4, size_t(seq_id) * seq_kv_stride, e.dsa_kv[l].data(), dsa_kv_bytes);
    e.total_bytes += dsa_kv_bytes;

    e.dsa_idx[l].resize(dsa_idx_bytes);
    ctx.copy_d2h(kv.dsa_layers[l].idx_k_fp8, size_t(seq_id) * seq_idx_stride, e.dsa_idx[l].data(), dsa_idx_bytes);
    e.total_bytes += dsa_idx_bytes;
  }

  e.draft_swa.resize(kv.draft_hca_layers.size());
  for (size_t d = 0; d < kv.draft_hca_layers.size(); ++d) {
    if (!kv.draft_hca_layers[d].swa_kv) continue;
    e.draft_swa[d].resize(swa_bytes);
    ctx.copy_d2h(kv.draft_hca_layers[d].swa_kv, size_t(seq_id) * swa_seq_stride + swa_slot_off, e.draft_swa[d].data(), swa_bytes);
    e.total_bytes += swa_bytes;
  }

  if (e.total_bytes > max_bytes_) return;

  std::lock_guard<std::mutex> lk(mu_);
  auto old = index_.find(h);
  if (old != index_.end()) {
    used_bytes_ -= old->second->total_bytes;
    lru_.erase(old->second);
    index_.erase(old);
  }
  evict_to_fit_locked(e.total_bytes);
  used_bytes_ += e.total_bytes;
  lru_.push_front(std::move(e));
  index_[h] = lru_.begin();
}

bool Ernie55PrefixCache::restore(const HrxContext& ctx, const std::vector<int32_t>& prompt_ids, int prefix_len,
                                 Ernie55KvCache& kv, int seq_id) {
  if (max_bytes_ == 0 || prefix_len < 128 || (prefix_len & 127) != 0) return false;
  if (prefix_len > static_cast<int>(prompt_ids.size()) || prefix_len > kv.max_seq_len) return false;

  const uint64_t h = hash_prefix(prompt_ids.data(), prefix_len);
  std::lock_guard<std::mutex> lk(mu_);
  auto it = index_.find(h);
  if (it == index_.end()) return false;
  Entry& e = *(it->second);
  if (e.prefix_len != prefix_len || std::memcmp(e.tokens.data(), prompt_ids.data(), size_t(prefix_len) * 4) != 0) {
    return false;
  }

  const size_t swa_seq_stride = size_t(kv.swa_cap) * HCA_SLOT_BYTES;
  const size_t swa_slot_off = size_t((prefix_len - 128) & (kv.swa_cap - 1)) * HCA_SLOT_BYTES;
  const size_t swa_bytes = size_t(128) * HCA_SLOT_BYTES;
  const size_t comp_bytes = size_t(prefix_len / 128) * HCA_SLOT_BYTES;
  const size_t seq_comp_stride = size_t(kv.max_comp) * HCA_SLOT_BYTES;
  const size_t dsa_kv_bytes = size_t(prefix_len) * DSA_KV_SLOT_BYTES;
  const size_t dsa_idx_bytes = size_t(prefix_len) * DSA_IDX_SLOT_BYTES;
  const size_t seq_kv_stride = size_t(kv.max_seq_len) * DSA_KV_SLOT_BYTES;
  const size_t seq_idx_stride = size_t(kv.max_seq_len) * DSA_IDX_SLOT_BYTES;
  static const std::vector<uint8_t> zeros(COMP_ACC_BYTES, 0);

  for (size_t l = 0; l < kv.hca_layers.size(); ++l) {
    if (!kv.hca_layers[l].swa_kv || e.hca_swa[l].empty()) continue;
    ctx.copy_h2d(e.hca_swa[l].data(), kv.hca_layers[l].swa_kv, size_t(seq_id) * swa_seq_stride + swa_slot_off, swa_bytes);
    ctx.copy_h2d(e.hca_comp[l].data(), kv.hca_layers[l].comp_kv, size_t(seq_id) * seq_comp_stride, comp_bytes);
    if (kv.hca_layers[l].comp_accum) {
      ctx.copy_h2d(zeros.data(), kv.hca_layers[l].comp_accum, size_t(seq_id) * COMP_ACC_BYTES, COMP_ACC_BYTES);
      ctx.copy_h2d(zeros.data(), kv.hca_layers[l].comp_gate, size_t(seq_id) * COMP_ACC_BYTES, COMP_ACC_BYTES);
      ctx.copy_h2d(zeros.data(), kv.hca_layers[l].comp_max, size_t(seq_id) * COMP_ACC_BYTES, COMP_ACC_BYTES);
    }
  }

  for (size_t l = 0; l < kv.dsa_layers.size(); ++l) {
    if (!kv.dsa_layers[l].kv_nvfp4 || e.dsa_kv[l].empty()) continue;
    ctx.copy_h2d(e.dsa_kv[l].data(), kv.dsa_layers[l].kv_nvfp4, size_t(seq_id) * seq_kv_stride, dsa_kv_bytes);
    ctx.copy_h2d(e.dsa_idx[l].data(), kv.dsa_layers[l].idx_k_fp8, size_t(seq_id) * seq_idx_stride, dsa_idx_bytes);
  }

  for (size_t d = 0; d < kv.draft_hca_layers.size(); ++d) {
    if (!kv.draft_hca_layers[d].swa_kv || e.draft_swa[d].empty()) continue;
    ctx.copy_h2d(e.draft_swa[d].data(), kv.draft_hca_layers[d].swa_kv, size_t(seq_id) * swa_seq_stride + swa_slot_off, swa_bytes);
  }

  lru_.splice(lru_.begin(), lru_, it->second);
  return true;
}

}  // namespace htr
