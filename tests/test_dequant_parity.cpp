#include "paths.hpp"
#include "ernie55_kv.hpp"
#include "safetensors.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
  auto st = htr::ShardedSafetensors::open(htr::model_dir());
  const std::string pfx = "model.layers.7.self_attn.kv_b_proj";
  const auto* eqw = st.find(pfx + ".htr_qweight");
  const auto* esc = st.find(pfx + ".htr_scales");
  const auto* esu = st.find(pfx + ".htr_su");
  const auto* esv = st.find(pfx + ".htr_sv");
  if (!eqw || !esc || !esu || !esv) { std::fprintf(stderr, "Missing L7 kv_b_proj\n"); return 1; }

  constexpr int MT = 1792, NT = 32, K = 5;
  std::vector<uint32_t> qw(eqw->nbytes / 4);
  std::vector<uint16_t> sc(esc->nbytes / 2);
  std::vector<uint8_t> su(esu->nbytes), sv(esv->nbytes);
  st.read_tensor(*eqw, qw.data(), eqw->nbytes);
  st.read_tensor(*esc, sc.data(), esc->nbytes);
  st.read_tensor(*esu, su.data(), esu->nbytes);
  st.read_tensor(*esv, sv.data(), esv->nbytes);

  std::vector<float> out(size_t(MT * 16) * (NT * 16));
  auto t0 = std::chrono::steady_clock::now();
  htr::dequant_htr_w1_to_f32(qw.data(), sc.data(), su.data(), sv.data(), MT, NT, K, out.data());
  auto t1 = std::chrono::steady_clock::now();
  double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  std::printf("C++ dequant L7 kv_b_proj [28672, 512] in %.1f ms\n", ms);
  std::printf("SAMPLES: %.7f %.7f %.7f %.7f %.7f %.7f\n",
              out[0], out[1], out[511], out[128 * 512 + 7], out[10000 * 512 + 255], out[28671 * 512 + 511]);
  return 0;
}
