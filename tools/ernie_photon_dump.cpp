#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "ernie55_engine.hpp"

using namespace htr;

static inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f; std::memcpy(&f, &u, 4); return f;
}

static double cosine_bf16(const uint16_t* a, const uint16_t* b, size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double fa = bf16_to_f32(a[i]), fb = bf16_to_f32(b[i]);
    dot += fa * fb; na += fa * fa; nb += fb * fb;
  }
  return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

int main(int argc, char** argv) {
  int n_docs = (argc > 1) ? std::atoi(argv[1]) : 16;
  int C      = (argc > 2) ? std::atoi(argv[2]) : 4;
  int S1     = (argc > 3) ? std::atoi(argv[3]) : 8;
  std::string corpus_dir = (argc > 4) ? argv[4] : "/tmp/ernie_photon_dagger/corpus";
  std::string out_dir    = (argc > 5) ? argv[5] : "/tmp/ernie_photon_dagger/r1_c4_s1l8";
  int n_mid  = (argc > 6) ? std::atoi(argv[6]) : 24576;
  std::string rollout_adapter = (argc > 7) ? argv[7] : "";
  int n_front = 512;

  EngineConfig cfg;
  cfg.model_dir = "/home/hawg/models/ERNIE-5.5-Flash-Preview-HTR-v3";
  cfg.kernel_dir = "build";
  cfg.mode = "strix-fullbox";
  cfg.max_seq_len = std::max(16384, n_front + n_mid + 1024);
  cfg.max_batch_tokens = 2048;  // 2048*C = 8192 toks/Stage-2a chunk -> 3 recursive chunks @ 24K!
  cfg.max_seqs = 1;
  cfg.dspark_k = 0;
  if (!rollout_adapter.empty() && rollout_adapter != "-") {
    cfg.photon_adapter_path = rollout_adapter;
    std::printf("[DUMP] DAgger Student-Rollout mode using adapter: %s\n", rollout_adapter.c_str());
  }

  Ernie55Engine eng(cfg);
  if (!eng.init()) { std::fprintf(stderr, "Engine init failed\n"); return 1; }

  for (int i = 0; i < n_docs; ++i) {
    char in_p[512], out_p[512];
    std::snprintf(in_p, sizeof(in_p), "%s/doc_%02d.txt", corpus_dir.c_str(), i);
    std::snprintf(out_p, sizeof(out_p), "%s/doc_%02d.bin", out_dir.c_str(), i);
    std::ifstream ifs(in_p);
    if (!ifs) { std::fprintf(stderr, "Missing %s\n", in_p); return 2; }
    std::ostringstream ss; ss << ifs.rdbuf();
    std::string text = ss.str();
    std::vector<int32_t> ids = eng.tokenizer().encode(text);
    while (static_cast<int>(ids.size()) < n_front + n_mid + 64) {
      size_t cur = ids.size();
      ids.insert(ids.end(), ids.begin(), ids.begin() + std::min(cur, size_t(n_front + n_mid + 64 - cur)));
    }
    ids.resize(static_cast<size_t>(n_front + n_mid));

    auto t0 = std::chrono::steady_clock::now();
    PhotonTeacherDoc doc;
    if (!eng.dump_photon_teacher_doc(ids, n_front, n_mid, C, S1, doc)) {
      std::fprintf(stderr, "dump_photon_teacher_doc failed on doc %d\n", i);
      return 3;
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    double hca_cos = 0.0;
    for (int h = 0; h < doc.num_hca; ++h)
      hca_cos += cosine_bf16(doc.hca_teacher[h].data(), doc.hca_coarse[h].data(), doc.hca_teacher[h].size());
    hca_cos /= std::max(1, doc.num_hca);

    double dsa_ckv_cos = 0.0;
    for (int d = 0; d < doc.num_dsa; ++d) {
      double dot = 0.0, na = 0.0, nb = 0.0;
      for (int t = 0; t < n_mid; ++t) {
        const uint16_t* tr = doc.dsa_teacher[d].data() + size_t(t) * 704ULL;
        const uint16_t* cr = doc.dsa_coarse[d].data()  + size_t(t / C) * 704ULL;
        for (int k = 0; k < 512; ++k) {
          double fa = bf16_to_f32(tr[k]), fb = bf16_to_f32(cr[k]);
          dot += fa * fb; na += fa * fa; nb += fb * fb;
        }
      }
      dsa_ckv_cos += dot / std::sqrt(na * nb + 1e-12);
    }
    dsa_ckv_cos /= std::max(1, doc.num_dsa);

    FILE* f = std::fopen(out_p, "wb");
    if (!f) { std::fprintf(stderr, "Cannot write %s\n", out_p); return 4; }
    // Magic 0x33445450 ("PTD3") + 6 uint32 header fields: n_front, n_mid, C, S1, num_dsa, num_hca
    uint32_t hdr[7] = {0x33445450u, static_cast<uint32_t>(n_front), static_cast<uint32_t>(n_mid),
                       static_cast<uint32_t>(C), static_cast<uint32_t>(S1),
                       static_cast<uint32_t>(doc.num_dsa), static_cast<uint32_t>(doc.num_hca)};
    std::fwrite(hdr, 4, 7, f);
    std::fwrite(doc.h_s1.data(), 2, doc.h_s1.size(), f);
    for (int d = 0; d < doc.num_dsa; ++d) {
      std::fwrite(doc.dsa_teacher[d].data(), 2, doc.dsa_teacher[d].size(), f);
      std::fwrite(doc.dsa_coarse[d].data(),  2, doc.dsa_coarse[d].size(),  f);
    }
    for (int h = 0; h < doc.num_hca; ++h) {
      std::fwrite(doc.hca_teacher[h].data(), 2, doc.hca_teacher[h].size(), f);
      std::fwrite(doc.hca_coarse[h].data(),  2, doc.hca_coarse[h].size(),  f);
    }
    std::fclose(f);
    std::printf("[DUMP C=%d S1=%d doc_%02d] %.1fs | zero-shot HCA_c128_cos=%.4f | zero-shot DSA_ckv_cos=%.4f -> %s\n",
                C, S1, i, sec, hca_cos, dsa_ckv_cos, out_p);
    std::fflush(stdout);
  }
  return 0;
}
