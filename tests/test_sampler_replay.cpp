#include "sampler.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace htr;

static void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::abort();
  }
}

static std::vector<float> make_logits(int V, uint64_t seed, int peak_mode) {
  SamplerRng rng(seed);
  std::vector<float> lg(static_cast<size_t>(V));
  for (int i = 0; i < V; ++i) {
    lg[static_cast<size_t>(i)] = -12.0f + 4.0f * rng.next_f32();
  }
  if (peak_mode == 0) {
    // Realistic sharp LLM distribution (~25 tokens within max_z - 18)
    for (int k = 0; k < 30; ++k) {
      int idx = static_cast<int>(rng.next_u64() % static_cast<uint64_t>(V));
      lg[static_cast<size_t>(idx)] = 8.0f + 7.0f * rng.next_f32();
    }
  } else if (peak_mode == 1) {
    // Exact ties!
    for (int k = 0; k < 12; ++k) lg[static_cast<size_t>(k * 1000 + 7)] = 15.0f;
  } else if (peak_mode == 2) {
    // Single sharp survivor
    lg[static_cast<size_t>(V - 17)] = 40.0f;
  } else {
    // Flat / near-uniform logits (triggers dense or huge candidate count)
    for (int i = 0; i < V; ++i) lg[static_cast<size_t>(i)] = 1.0f + 0.05f * rng.next_f32();
  }
  return lg;
}

int main() {
  constexpr int V = 201216;
  SamplerScratch scratch;
  SparseProbs sp_t, sp_d;
  std::vector<float> dense_t, dense_d;

  std::vector<SamplingParams> configs = {
      {0.0f, 1.0f, 0, 17, 0.0f},     // greedy
      {1.0f, 0.95f, 0, 17, 0.0f},    // ERNIE production recommended (top_p=0.95, top_k=0)
      {0.7f, 0.90f, 50, 29, 0.0f},   // top_k + top_p
      {1.0f, 1.0f, 40, 53, 0.0f},    // top_k only
      {1.0f, 1.0f, 0, 71, 0.0f},     // full softmax (dense fallback)
      {0.8f, 0.01f, 0, 97, 0.0f},    // single survivor top_p
  };

  // 1) Bit-exact parity across all configs, peak modes, sampling, and residual sampling
  for (size_t ci = 0; ci < configs.size(); ++ci) {
    for (int mode = 0; mode < 4; ++mode) {
      auto lg_t = make_logits(V, 1000 + ci * 100 + mode * 7, mode);
      auto lg_d = make_logits(V, 2000 + ci * 100 + mode * 11, mode);

      float max_dense_t = compute_filtered_probs(lg_t.data(), V, configs[ci], dense_t);
      float max_sparse_t = compute_filtered_probs_sparse(lg_t.data(), V, configs[ci], sp_t, scratch);
      check(max_dense_t == max_sparse_t, "max_p bit-exact match (target)");

      float max_dense_d = compute_filtered_probs(lg_d.data(), V, configs[ci], dense_d);
      float max_sparse_d = compute_filtered_probs_sparse(lg_d.data(), V, configs[ci], sp_d, scratch);
      check(max_dense_d == max_sparse_d, "max_p bit-exact match (draft)");

      // Check every single vocab entry matches bit-for-bit!
      for (int i = 0; i < V; ++i) {
        check(sp_t.prob_of(i) == dense_t[static_cast<size_t>(i)], "prob_of(i) bit-exact match (target)");
      }

      // Replay 32 identical RNG draws for sample_from_probs and sample_residual_probs
      SamplerRng r1(777 + ci * 13 + mode), r2(777 + ci * 13 + mode);
      for (int s = 0; s < 32; ++s) {
        int32_t a = sample_from_probs(dense_t.data(), V, r1);
        int32_t b = sample_from_sparse_probs(sp_t, r2);
        check(a == b && r1.state == r2.state, "sample_from_probs bit-exact parity");
      }

      SamplerRng rr1(888 + ci * 17 + mode), rr2(888 + ci * 17 + mode);
      for (int s = 0; s < 32; ++s) {
        int32_t a = sample_residual_probs(dense_t.data(), dense_d.data(), V, rr1);
        int32_t b = sample_residual_sparse_probs(sp_t, sp_d, rr2);
        check(a == b && rr1.state == rr2.state, "sample_residual_probs bit-exact parity");
      }

      // Equal distributions -> residual mass == 0 fallback must also be bit-exact!
      SamplerRng re1(999 + ci), re2(999 + ci);
      for (int s = 0; s < 8; ++s) {
        int32_t a = sample_residual_probs(dense_t.data(), dense_t.data(), V, re1);
        int32_t b = sample_residual_sparse_probs(sp_t, sp_t, re2);
        check(a == b && re1.state == re2.state, "zero-residual fallback bit-exact parity");
      }
    }
  }

  // 2) Mixed sparse/dense residual parity (e.g., dense target vs sparse draft and vice versa)
  {
    auto lg_t = make_logits(V, 5555, 0);
    auto lg_d = make_logits(V, 6666, 0);
    SamplingParams full_p{1.0f, 1.0f, 0, 1, 0.0f};
    SamplingParams filt_p{1.0f, 0.95f, 0, 1, 0.0f};
    compute_filtered_probs(lg_t.data(), V, full_p, dense_t);
    compute_filtered_probs(lg_d.data(), V, filt_p, dense_d);
    compute_filtered_probs_sparse(lg_t.data(), V, full_p, sp_t, scratch);
    compute_filtered_probs_sparse(lg_d.data(), V, filt_p, sp_d, scratch);
    check(sp_t.is_dense && !sp_d.is_dense, "mixed dense/sparse flags");
    SamplerRng r1(42), r2(42);
    for (int s = 0; s < 32; ++s) {
      int32_t a = sample_residual_probs(dense_t.data(), dense_d.data(), V, r1);
      int32_t b = sample_residual_sparse_probs(sp_t, sp_d, r2);
      check(a == b && r1.state == r2.state, "dense-target vs sparse-draft residual parity");
    }
    SamplerRng r3(43), r4(43);
    for (int s = 0; s < 32; ++s) {
      int32_t a = sample_residual_probs(dense_d.data(), dense_t.data(), V, r3);
      int32_t b = sample_residual_sparse_probs(sp_d, sp_t, r4);
      check(a == b && r3.state == r4.state, "sparse-target vs dense-draft residual parity");
    }
  }
  std::printf("[PASS] E2 sparse vs dense bit-exact parity across all configs, modes, ties, zero-residual, mixed\n");

  // 3) Microbenchmark simulating 1 B=8 K=2 decode round (16 draft + 16 verify + 8 residual = 40 rows)
  {
    using Clock = std::chrono::steady_clock;
    SamplingParams prod{1.0f, 0.95f, 0, 17, 0.0f};
    std::vector<std::vector<float>> rows(16);
    for (int i = 0; i < 16; ++i) rows[static_cast<size_t>(i)] = make_logits(V, 9000 + i, 0);

    constexpr int ROUNDS = 50;
    SamplerRng r_old(1234), r_new(1234);
    int64_t acc_old = 0, acc_new = 0;

    auto t0 = Clock::now();
    for (int r = 0; r < ROUNDS; ++r) {
      std::vector<std::vector<float>> q(16);
      for (int i = 0; i < 16; ++i) {
        compute_filtered_probs(rows[static_cast<size_t>(i)].data(), V, prod, q[static_cast<size_t>(i)]);
        acc_old += sample_from_probs(q[static_cast<size_t>(i)].data(), V, r_old);
      }
      std::vector<float> pt;
      for (int i = 0; i < 16; ++i) {
        compute_filtered_probs(rows[static_cast<size_t>((i + 1) & 15)].data(), V, prod, pt);
        acc_old += sample_residual_probs(pt.data(), q[static_cast<size_t>(i)].data(), V, r_old);
      }
    }
    double old_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / ROUNDS;

    std::vector<SparseProbs> qs(16);
    SparseProbs pts;
    auto t1 = Clock::now();
    for (int r = 0; r < ROUNDS; ++r) {
      for (int i = 0; i < 16; ++i) {
        compute_filtered_probs_sparse(rows[static_cast<size_t>(i)].data(), V, prod, qs[static_cast<size_t>(i)], scratch);
        acc_new += sample_from_sparse_probs(qs[static_cast<size_t>(i)], r_new);
      }
      for (int i = 0; i < 16; ++i) {
        compute_filtered_probs_sparse(rows[static_cast<size_t>((i + 1) & 15)].data(), V, prod, pts, scratch);
        acc_new += sample_residual_sparse_probs(pts, qs[static_cast<size_t>(i)], r_new);
      }
    }
    double new_ms = std::chrono::duration<double, std::milli>(Clock::now() - t1).count() / ROUNDS;

    check(acc_old == acc_new && r_old.state == r_new.state, "microbench exact draw checksum");
    std::printf("[BENCH B=8 K=2 CPU sampling] stock_dense=%.3f ms/round -> E2_sparse=%.3f ms/round (%.2fx faster, exact_checksum=OK)\n",
                old_ms, new_ms, old_ms / new_ms);
  }

  // 4) S11.2 AVX-512 dense softmax precision vs exact FP64 std::exp reference + microbench
  {
    using Clock = std::chrono::steady_clock;
    double worst_max_abs = 0.0;
    double worst_tvd = 0.0;
    for (float temp : {0.7f, 1.0f}) {
      SamplingParams dense_p{temp, 1.0f, 0, 71, 0.0f};
      for (int mode = 0; mode < 4; ++mode) {
        auto lg = make_logits(V, 12345 + mode * 31 + int(temp * 10), mode);
        compute_filtered_probs_sparse(lg.data(), V, dense_p, sp_t, scratch);
        check(sp_t.is_dense && static_cast<int>(sp_t.dense.size()) == V, "S11.2 is_dense");

        const double inv_t = 1.0 / static_cast<double>(temp);
        double max_z = -1e300;
        for (int i = 0; i < V; ++i) {
          double z = static_cast<double>(lg[static_cast<size_t>(i)]) * inv_t;
          if (z > max_z) max_z = z;
        }
        std::vector<double> ref_p(static_cast<size_t>(V));
        double sum = 0.0;
        for (int i = 0; i < V; ++i) {
          double e = std::exp(static_cast<double>(lg[static_cast<size_t>(i)]) * inv_t - max_z);
          ref_p[static_cast<size_t>(i)] = e;
          sum += e;
        }
        double l1 = 0.0, max_abs = 0.0, sum_fast = 0.0;
        for (int i = 0; i < V; ++i) {
          double rp = ref_p[static_cast<size_t>(i)] / sum;
          double fp = static_cast<double>(sp_t.dense[static_cast<size_t>(i)]);
          check(std::isfinite(fp) && fp >= 0.0, "S11.2 finite non-negative prob");
          double d = std::abs(fp - rp);
          if (d > max_abs) max_abs = d;
          l1 += d;
          sum_fast += fp;
        }
        double tvd = 0.5 * l1;
        if (max_abs > worst_max_abs) worst_max_abs = max_abs;
        if (tvd > worst_tvd) worst_tvd = tvd;
        check(std::abs(sum_fast - 1.0) < 1e-5, "S11.2 dense prob sum == 1");
        check(max_abs < 1e-6, "S11.2 max_abs < 1e-6 vs FP64 std::exp");
        check(tvd < 1e-6, "S11.2 TVD < 1e-6 vs FP64 std::exp");
      }
    }
    SamplingParams dense_t07{0.7f, 1.0f, 0, 17, 0.0f};
    std::vector<std::vector<float>> rows(10);
    for (int i = 0; i < 10; ++i) rows[static_cast<size_t>(i)] = make_logits(V, 30000 + i, 0);
    SparseProbs q_d, t_d;
    compute_filtered_probs_sparse(rows[0].data(), V, dense_t07, q_d, scratch);
    SamplerRng rng_b(4242);
    volatile int64_t sink = 0;
    constexpr int REPS = 20;
    auto t0 = Clock::now();
    for (int r = 0; r < REPS; ++r) {
      for (int i = 0; i < 10; ++i) {
        compute_filtered_probs_sparse(rows[static_cast<size_t>(i)].data(), V, dense_t07, t_d, scratch);
        if (i < 4) sink += sample_residual_sparse_probs(t_d, q_d, rng_b);
      }
    }
    double ms_step = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / REPS;
    std::printf("[PASS] S11.2 AVX-512 dense softmax vs FP64 ref: worst_max_abs=%.3e worst_TVD=%.3e | B=4 verify_cpu_sim=%.3f ms/step (sink=%lld)\n",
                worst_max_abs, worst_tvd, ms_step, static_cast<long long>(sink));
  }
  return 0;
}
