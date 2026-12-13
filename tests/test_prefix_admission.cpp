#include "prefix_cache.hpp"
#include "ernie55_kv.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

using namespace htr;

static void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::abort();
  }
}

int main() {
  // 1) E1c: Bit-exact verification of strided YaRN RoPE comp_cs generation vs full table slice
  {
    const int max_comp = 66;
    auto comp_full = build_yarn_cos_sin_table(max_comp * 128, 64, 160000.0, 16.0, 32.0, 1.0, 65536, true, 1);
    auto comp_strided = build_yarn_cos_sin_table(max_comp, 64, 160000.0, 16.0, 32.0, 1.0, 65536, true, 128);
    check(comp_strided.size() == size_t(max_comp) * 64, "strided comp_cs size");
    for (int c = 0; c < max_comp; ++c) {
      check(std::memcmp(&comp_strided[size_t(c) * 64], &comp_full[size_t(c) * 128 * 64],
                        64 * sizeof(float)) == 0,
            "strided comp_cs must be bit-identical to full table every 128th row");
    }
    std::printf("[PASS] E1c strided YaRN comp_cs bit-exact (%d chunks)\n", max_comp);
  }

  auto ctx = HrxContext::create();

  // 2) E1c: Verify Ernie55KvCache::allocate shares rope_hca_cs and rope_dsa() cleanly with single allocation
  {
    Ernie55KvCache kv_small = Ernie55KvCache::allocate(ctx, 2, 1024, 43, 256);
    check(kv_small.rope_hca_cs.handle() != nullptr, "rope_hca_cs allocated");
    check(kv_small.rope_dsa().handle() == kv_small.rope_hca_cs.handle(), "rope_dsa shares handle");
    check(kv_small.rope_dsa().size() == kv_small.rope_hca_cs.size(), "rope_dsa shares size");
    // Expected exact formula for 37 HCA + 6 DSA + 3 draft SWA at p=128m:
    // 2,990,080 + 393,320 * m (without draft anchors)
    Ernie55PrefixCache pc(1024ULL * 1024 * 1024);
    for (int m : {1, 2, 4, 8}) {
      int p = m * 128;
      auto est = pc.estimate_entry(kv_small, p, 0);
      size_t expected = 2990080ULL + 393320ULL * size_t(m);
      check(est.payload_bytes == expected, "exact KV payload formula match");
      check(est.token_bytes == size_t(p) * 4ULL, "token_bytes match");
      check(est.owned_bytes == expected + size_t(p) * 4ULL, "owned_bytes match");
      check(est.eligible, "entry eligible under 1 GiB cap");
    }
    // Check with 32 draft anchors (+ 3 * 32 * 512 * 2 = +98,304 bytes)
    auto est_anc = pc.estimate_entry(kv_small, 256, 32);
    check(est_anc.payload_bytes == (2990080ULL + 393320ULL * 2ULL + 98304ULL),
          "exact KV + draft anchor payload match");
    std::printf("[PASS] E1c shared RoPE + E1a exact payload formula (37 HCA + 6 DSA + 3 draft + anchors)\n");
  }

  // 3) Lightweight KV fixture (1 HCA, 1 DSA, 1 draft SWA, 3 draft anchors x 2 slots) for E1a/E1b/E0 tests
  Ernie55KvCache kv;
  kv.max_seqs = 2;
  kv.max_seq_len = 131072;
  kv.swa_cap = 256;
  kv.max_comp = 1026;
  kv.hca_layers.resize(1);
  kv.hca_layers[0].swa_kv = ctx.alloc_buffer(size_t(2) * 256 * 584);
  kv.hca_layers[0].comp_kv = ctx.alloc_buffer(size_t(2) * kv.max_comp * 584);
  kv.hca_layers[0].comp_accum = ctx.alloc_buffer(size_t(2) * 512 * 4);
  kv.hca_layers[0].comp_gate = ctx.alloc_buffer(size_t(2) * 512 * 4);
  kv.hca_layers[0].comp_max = ctx.alloc_buffer(size_t(2) * 512 * 4);
  kv.dsa_layers.resize(1);
  kv.dsa_layers[0].kv_nvfp4 = ctx.alloc_buffer(size_t(2) * kv.max_seq_len * 352);
  kv.dsa_layers[0].idx_k_fp8 = ctx.alloc_buffer(size_t(2) * kv.max_seq_len * 132);
  kv.draft_hca_layers.resize(1);
  kv.draft_hca_layers[0].swa_kv = ctx.alloc_buffer(size_t(2) * 256 * 584);
  kv.draft_anchor_kvc.resize(6);
  for (int i = 0; i < 6; ++i) kv.draft_anchor_kvc[i] = ctx.alloc_buffer(32ULL * 512ULL * 2ULL);

  // Fill slot 0 with pattern 0x5A, slot 1 with 0xA5
  std::vector<uint8_t> patA(256 * 584, 0x5A), patB(256 * 584, 0xA5);
  std::vector<uint8_t> ancA(32 * 512 * 2, 0x3C), ancB(32 * 512 * 2, 0xC3);
  ctx.copy_h2d(patA.data(), kv.hca_layers[0].swa_kv, 0, patA.size());
  ctx.copy_h2d(patB.data(), kv.hca_layers[0].swa_kv, patA.size(), patB.size());
  for (int d = 0; d < 3; ++d) {
    ctx.copy_h2d(ancA.data(), kv.draft_anchor_kvc[d], 0, ancA.size());
    ctx.copy_h2d(ancB.data(), kv.draft_anchor_kvc[3 + d], 0, ancB.size());
  }
  ctx.sync();

  std::vector<int32_t> tokA(4097);
  std::iota(tokA.begin(), tokA.end(), 1000);

  // 4) E1a: Cap minus 1 byte -> ZERO bytes copied, existing valid entries untouched!
  {
    Ernie55PrefixCache pc(1024ULL * 1024 * 1024);
    auto est256 = pc.estimate_entry(kv, 256, 32);
    auto est128 = pc.estimate_entry(kv, 128, 32);
    pc.set_max_bytes(est256.payload_bytes - 1);  // 1 byte below 256-entry payload
    pc.save(ctx, tokA, 128, kv, 0, 32);
    check(pc.num_entries() == 1 && pc.used_bytes() == est128.payload_bytes, "128 entry admitted");

    pc.reset_stats();
    check(!pc.estimate_entry(kv, 256, 32).eligible, "256 entry must be ineligible at cap-1");
    pc.save(ctx, tokA, 256, kv, 0, 32);
    auto st = pc.stats();
    check(st.save_bytes_copied == 0, "oversize save must copy ZERO bytes");
    check(st.save_skipped_oversize == 1, "oversize skip counted");
    check(pc.num_entries() == 1 && pc.used_bytes() == est128.payload_bytes,
          "oversize save must NOT evict existing valid entries");

    // Exact cap == payload -> admitted!
    pc.set_max_bytes(est256.payload_bytes);
    pc.save(ctx, tokA, 256, kv, 0, 32);
    check(pc.num_entries() == 1 && pc.used_bytes() == est256.payload_bytes,
          "exact-cap 256 entry admitted (evicting 128)");
    std::printf("[PASS] E1a pre-admission guard (cap-1=0 bytes copied, no eviction; exact-cap admitted)\n");
  }

  // 5) E1b: Linear lookup bound (<= max_resident_len hash updates) + boundary lengths
  {
    Ernie55PrefixCache pc(64ULL * 1024 * 1024);
    std::vector<int32_t> long_miss(65536);
    std::iota(long_miss.begin(), long_miss.end(), 900000);

    // Empty cache: 0 hash updates
    pc.reset_stats();
    check(pc.lookup_longest(long_miss, kv.max_seq_len) == 0, "empty miss");
    check(pc.stats().hash_updates == 0, "empty cache must do 0 hash updates");

    // Save single 128-token prefix -> 65536-token miss must do AT MOST 128 hash updates!
    pc.save(ctx, tokA, 128, kv, 0, 32);
    pc.reset_stats();
    check(pc.lookup_longest(long_miss, kv.max_seq_len) == 0, "65536 miss");
    check(pc.stats().hash_updates == 128, "miss hash updates bounded by max_resident_len=128");

    // Boundary lengths: 127, 128, 129, 255, 256, 257, 4095, 4096, 4097
    pc.save(ctx, tokA, 256, kv, 0, 32);
    pc.save(ctx, tokA, 4096, kv, 0, 32);
    auto sub = [&](int n) { return std::vector<int32_t>(tokA.begin(), tokA.begin() + n); };
    check(pc.lookup_longest(sub(127), kv.max_seq_len) == 0, "len 127 -> 0");
    check(pc.lookup_longest(sub(128), kv.max_seq_len) == 0, "len 128 -> 0 (must leave >=1 token)");
    check(pc.lookup_longest(sub(129), kv.max_seq_len) == 128, "len 129 -> 128");
    check(pc.lookup_longest(sub(255), kv.max_seq_len) == 128, "len 255 -> 128");
    check(pc.lookup_longest(sub(256), kv.max_seq_len) == 128, "len 256 -> 128");
    check(pc.lookup_longest(sub(257), kv.max_seq_len) == 256, "len 257 -> 256");
    check(pc.lookup_longest(sub(4095), kv.max_seq_len) == 256, "len 4095 -> 256");
    check(pc.lookup_longest(sub(4096), kv.max_seq_len) == 256, "len 4096 -> 256");
    check(pc.lookup_longest(sub(4097), kv.max_seq_len) == 4096, "len 4097 -> 4096");
    std::printf("[PASS] E1b linear lookup (128 updates on 65536 miss) + boundary lengths 127..4097\n");
  }

  // 6) E1b: Forced 100% hash collisions + exact memcmp + LRU eviction
  {
    Ernie55PrefixCache pc(64ULL * 1024 * 1024);
    pc.set_hash_mask_for_test(0);  // EVERY key hashes to digest=0!
    std::vector<int32_t> p1(300, 1), p2(300, 2), p3(300, 3);
    p1[127] = 11; p2[127] = 22; p3[127] = 33;
    auto est128 = pc.estimate_entry(kv, 128, 0);
    pc.set_max_bytes(est128.payload_bytes * 2);  // fits exactly 2 entries

    pc.save(ctx, p1, 128, kv, 0, 0);
    pc.save(ctx, p2, 128, kv, 0, 0);
    check(pc.num_entries() == 2, "both colliding entries stored");
    check(pc.lookup_longest(p1, kv.max_seq_len) == 128, "p1 found under collision");
    check(pc.lookup_longest(p2, kv.max_seq_len) == 128, "p2 found under collision");
    check(pc.lookup_longest(p3, kv.max_seq_len) == 0, "p3 misses under collision (memcmp rejects)");

    // Touch p1 via restore -> p2 becomes LRU -> saving p3 must evict p2, keeping p1 and p3!
    check(pc.restore(ctx, p1, 128, kv, 1, nullptr), "restore p1 touches LRU");
    pc.save(ctx, p3, 128, kv, 0, 0);
    check(pc.num_entries() == 2, "evicted down to 2 entries");
    check(pc.lookup_longest(p1, kv.max_seq_len) == 128, "p1 retained (MRU)");
    check(pc.lookup_longest(p2, kv.max_seq_len) == 0, "p2 evicted (LRU)");
    check(pc.lookup_longest(p3, kv.max_seq_len) == 128, "p3 inserted");
    std::printf("[PASS] E1b forced 100%% hash collision chain + exact memcmp + LRU order\n");
  }

  // 7) E0/E1: Cross-slot restore + A -> B -> A draft_anchor_kvc verification
  {
    Ernie55PrefixCache pc(64ULL * 1024 * 1024);
    pc.save(ctx, tokA, 128, kv, 0, 32);

    // Poison slot 1 (and overwrite slot 0 with B's anchors)
    for (int d = 0; d < 3; ++d) {
      ctx.copy_h2d(ancB.data(), kv.draft_anchor_kvc[d], 0, ancB.size());
      ctx.copy_h2d(ancB.data(), kv.draft_anchor_kvc[3 + d], 0, ancB.size());
    }
    ctx.sync();

    int restored_anc = -1;
    check(pc.restore(ctx, tokA, 128, kv, 1, &restored_anc), "restore A into slot 1");
    ctx.sync();
    check(restored_anc == 32, "restored draft_anchor_len == 32");

    std::vector<uint8_t> got_swa(128 * 584, 0), got_anc(32 * 512 * 2, 0);
    ctx.copy_d2h(kv.hca_layers[0].swa_kv, size_t(1) * 256 * 584, got_swa.data(), got_swa.size());
    for (size_t i = 0; i < got_swa.size(); ++i) check(got_swa[i] == 0x5A, "slot 1 SWA restored from A");
    for (int d = 0; d < 3; ++d) {
      ctx.copy_d2h(kv.draft_anchor_kvc[3 + d], 0, got_anc.data(), got_anc.size());
      for (size_t i = 0; i < got_anc.size(); ++i) check(got_anc[i] == 0x3C, "slot 1 draft anchor restored from A");
    }
    std::printf("[PASS] E0/E1 cross-slot restore + draft_anchor_kvc A->B->A integrity\n");
  }

  // 8) S6.2 PrefixRingCache: multi-turn BLAKE3-128 block deduplication, D2H savings, branch sharing, bit-exact restore, refcount eviction
  {
    // Fill distinct per-block byte patterns into slot 0 for blocks 0..15 (2048 tokens)
    std::vector<uint8_t> comp_pat(16 * 584), dsa_kv_pat(2048 * 352), dsa_idx_pat(2048 * 132);
    for (int b = 0; b < 16; ++b) {
      std::memset(comp_pat.data() + size_t(b) * 584, 0x10 + b, 584);
      std::memset(dsa_kv_pat.data() + size_t(b) * 128 * 352, 0x30 + b, 128 * 352);
      std::memset(dsa_idx_pat.data() + size_t(b) * 128 * 132, 0x50 + b, 128 * 132);
    }
    ctx.copy_h2d(comp_pat.data(), kv.hca_layers[0].comp_kv, 0, comp_pat.size());
    ctx.copy_h2d(dsa_kv_pat.data(), kv.dsa_layers[0].kv_nvfp4, 0, dsa_kv_pat.size());
    ctx.copy_h2d(dsa_idx_pat.data(), kv.dsa_layers[0].idx_k_fp8, 0, dsa_idx_pat.size());
    ctx.sync();

    Ernie55PrefixCache pc(64ULL * 1024 * 1024);
    size_t naive_bytes = 0;
    const std::vector<int> turns = {128, 256, 512, 1024, 2048};
    for (int len : turns) {
      naive_bytes += pc.estimate_entry(kv, len, 32).payload_bytes;
      pc.save(ctx, tokA, len, kv, 0, 32);
    }
    const auto st = pc.stats();
    check(pc.num_entries() == 5, "5 multi-turn entries resident");
    check(st.unique_blocks == 16, "exactly 16 unique 128-token blocks across 1+2+4+8+16=31 logical blocks");
    check(st.blocks_reused == 1 + 2 + 4 + 8, "15 blocks reused with zero D2H copy");
    const size_t blk_bytes = 584ULL + 128ULL * (352ULL + 132ULL);
    check(pc.used_bytes() == naive_bytes - 15ULL * blk_bytes, "deduplicated RAM saves exact 15 shared blocks");
    check(st.save_bytes_copied == pc.used_bytes(), "save_bytes_copied matches deduplicated physical bytes");

    // Verify shared-prefix branch B (shares first 1024 tokens with tokA, diverges at 1024..1535)
    std::vector<int32_t> tokB(tokA.begin(), tokA.begin() + 1536);
    for (int i = 1024; i < 1536; ++i) tokB[i] = 777000 + i;
    pc.reset_stats();
    pc.save(ctx, tokB, 1536, kv, 0, 32);
    check(pc.stats().blocks_reused == 8, "branch B reuses 8 blocks (1024 toks) from tokA");
    check(pc.stats().unique_blocks == 20, "16 + 4 new blocks = 20 unique blocks");

    // Poison slot 1 and restore 2048-token entry into slot 1; verify bit-exact block reconstruction
    std::vector<uint8_t> z_comp(16 * 584, 0), z_kv(2048 * 352, 0), z_idx(2048 * 132, 0);
    ctx.copy_h2d(z_comp.data(), kv.hca_layers[0].comp_kv, size_t(kv.max_comp) * 584, z_comp.size());
    ctx.copy_h2d(z_kv.data(), kv.dsa_layers[0].kv_nvfp4, size_t(kv.max_seq_len) * 352, z_kv.size());
    ctx.copy_h2d(z_idx.data(), kv.dsa_layers[0].idx_k_fp8, size_t(kv.max_seq_len) * 132, z_idx.size());
    ctx.sync();

    int restored_anc = -1;
    check(pc.restore(ctx, tokA, 2048, kv, 1, &restored_anc), "restore 2048 into slot 1");
    ctx.sync();
    check(restored_anc == 32, "2048 anchor len restored");
    std::vector<uint8_t> got_comp(16 * 584, 0), got_kv(2048 * 352, 0), got_idx(2048 * 132, 0);
    ctx.copy_d2h(kv.hca_layers[0].comp_kv, size_t(kv.max_comp) * 584, got_comp.data(), got_comp.size());
    ctx.copy_d2h(kv.dsa_layers[0].kv_nvfp4, size_t(kv.max_seq_len) * 352, got_kv.data(), got_kv.size());
    ctx.copy_d2h(kv.dsa_layers[0].idx_k_fp8, size_t(kv.max_seq_len) * 132, got_idx.data(), got_idx.size());
    check(got_comp == comp_pat, "2048 hca_comp bit-exact across 16 deduplicated blocks");
    check(got_kv == dsa_kv_pat, "2048 dsa_kv bit-exact across 16 deduplicated blocks");
    check(got_idx == dsa_idx_pat, "2048 dsa_idx bit-exact across 16 deduplicated blocks");

    // Verify collision-safe parent check under hash_mask == 0:
    // two prompts differing in block 0 but IDENTICAL in block 1 must NEVER share block 1!
    Ernie55PrefixCache pc0(64ULL * 1024 * 1024);
    pc0.set_hash_mask_for_test(0);
    std::vector<int32_t> c1(256, 42), c2(256, 42);
    c1[0] = 100;
    c2[0] = 200;
    pc0.save(ctx, c1, 256, kv, 0, 0);
    pc0.save(ctx, c2, 256, kv, 0, 0);
    check(pc0.stats().unique_blocks == 4, "under hash_mask=0, diverging block0 prevents false block1 sharing");

    // Verify full eviction returns unique_blocks and used_bytes to 0
    pc.set_max_bytes(1);
    check(pc.num_entries() == 0 && pc.used_bytes() == 0 && pc.stats().unique_blocks == 0,
          "full eviction releases all refcounted blocks to 0 bytes");
    std::printf("[PASS] S6.2 PrefixRingCache BLAKE3-128 block dedup (naive=%zu B -> dedup=%zu B, reused=%llu blks, bit-exact)\n",
                naive_bytes, st.save_bytes_copied, static_cast<unsigned long long>(st.blocks_reused));
  }

  std::printf("ALL E1a/E1b/E1c/E0/S6.2 PREFIX TESTS PASSED!\n");
  return 0;
}
