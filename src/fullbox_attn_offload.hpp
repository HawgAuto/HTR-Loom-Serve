#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "hrx_ctx.hpp"

namespace htr {

// Full-Box Phase 2A: Pure Hardware-Timeline-Semaphore GPU <-> XDNA2 NPU Attention Offload
// Zero CPU threads, zero CPU sync stalls, zero clflushopt!
//   - HCA (37L): 100% NPU comp_wkv+comp_wgate (2.45 ms), 100% NPU o_gate + fused sigmul (4.59 ms),
//                Token-Split q_up (T_npu=1536 @ 20.4 TOP/s), Group-Split wo_a (5 GPU || 3 NPU in rotated FP16 basis),
//                Token-Split wo_b (T_npu=2048 @ 29.6 TOP/s!).
//   - DSA (6L):  100% NPU o_gate + fused sigmul (7.41 ms), Token-Split q_b (T_npu=1536 @ 18.5 TOP/s).
class FullBoxAttnOffload {
 public:
  FullBoxAttnOffload() = default;
  ~FullBoxAttnOffload() = default;

  FullBoxAttnOffload(const FullBoxAttnOffload&) = delete;
  FullBoxAttnOffload& operator=(const FullBoxAttnOffload&) = delete;

  // which:
  //   HCA: 0=comp_wkv(4096->512), 1=comp_wgate(4096->512), 2=o_gate(1024->8192),
  //        3=q_up(1024->32768), 4=wo_b(8192->4096)
  //   DSA: 10=o_gate(1024->16384), 11=q_b(1024->16384)
  using EvalAttnFn = std::function<void(int layer_idx, int which, const HrxBuffer& I_buf,
                                        const HrxBuffer& out_buf, int T_rows)>;
  // Evaluates 8-group rotated wo_a on FP16 [T_rows, 8, 4096] -> BF16 [T_rows, 8, 1024]
  using EvalWoaRotFn = std::function<void(int layer_idx, const HrxBuffer& I_f16,
                                          const HrxBuffer& out_bf16, int T_rows)>;

  bool init(const HrxContext& ctx, const std::string& kernel_dir, int num_layers, int max_tokens,
            const std::vector<bool>& is_dsa_layer, const EvalAttnFn& eval_fn,
            const EvalWoaRotFn& eval_woa_rot, bool lite_mode = false);

  bool ready() const { return ready_; }
  bool is_lite() const { return lite_mode_; }
  bool has_qup() const { return has_qup_; }
  bool has_hca(int layer_idx) const {
    return ready_ && layer_idx >= 0 && layer_idx < static_cast<int>(layers_.size()) &&
           layers_[layer_idx].is_hca;
  }
  bool has_dsa(int layer_idx) const {
    return ready_ && layer_idx >= 0 && layer_idx < static_cast<int>(layers_.size()) &&
           layers_[layer_idx].is_dsa;
  }

  // --- HCA async hooks (100% hardware timeline semaphores, zero CPU sync!) ---
  void launch_hca_comp(int layer_idx, const HrxBuffer& x_bf16, int T);
  void launch_hca_qup_npu(int layer_idx, const HrxBuffer& q_c_bf16, int T, int T_npu);
  void finish_hca_qup_and_comp_launch_ogate(int layer_idx, const HrxBuffer& q_full_bf16,
                                            const HrxBuffer& comp_kv_in, const HrxBuffer& comp_gate_in,
                                            int T, int T_npu, bool do_comp);
  void launch_hca_woa_npu3(int layer_idx, const HrxBuffer& vha_out_f16, int T);
  void finish_hca_woa_and_sigmul_ogate(int layer_idx, const HrxBuffer& wo_a_bf16, int T);
  void launch_hca_wob_npu(int layer_idx, const HrxBuffer& wo_a_bf16, int T_npu);
  void finish_hca_wob_npu(int layer_idx, const HrxBuffer& out_bf16, int T_npu);

  // --- DSA async hooks ---
  void launch_dsa_qb_npu(int layer_idx, const HrxBuffer& q_c_bf16, int T, int T_npu);
  void finish_dsa_qb_launch_ogate(int layer_idx, const HrxBuffer& q_full_bf16, int T, int T_npu);
  void finish_dsa_sigmul_ogate(int layer_idx, const HrxBuffer& vha_out_bf16, int T);

  // --- Lite-mode hooks (comp + o_gate ONLY = 0.68 GiB RAM; keeps P16/P18 GPU kernels!) ---
  void finish_hca_comp_and_launch_ogate_lite(int layer_idx, const HrxBuffer& q_c_bf16,
                                             const HrxBuffer& comp_kv_in, const HrxBuffer& comp_gate_in,
                                             int T, bool do_comp);
  void finish_hca_ogate_sigmul_lite(int layer_idx, const HrxBuffer& wo_a_bf16, int T);
  void finish_hca_ogate_sigmul_fwht_i8_lite(int layer_idx, const HrxBuffer& wo_a_bf16,
                                            const HrxBuffer& su, const HrxBuffer& xt_i8,
                                            const HrxBuffer& ascale, const HrxBuffer& abias, int T);
  void finish_dsa_sigmul_ogate_fwht_i8(int layer_idx, const HrxBuffer& vha_out_bf16,
                                       const HrxBuffer& su, const HrxBuffer& xt_i8,
                                       const HrxBuffer& ascale, const HrxBuffer& abias, int T);
  void launch_dsa_ogate_lite(int layer_idx, const HrxBuffer& q_c_bf16, int T);

  static constexpr int WOA_GPU_GROUPS = 5;
  static constexpr int WOA_NPU_GROUPS = 3;  // groups 5, 6, 7

 private:
  struct LayerMeta {
    bool is_hca = false;
    bool is_dsa = false;
    // Byte offsets in w_slab_
    size_t comp_off = 0;       // HCA [1024, 4096] (4 MiB)
    size_t ogate_off = 0;      // HCA [8192, 1024] (8 MiB) or DSA [16384, 1024] (16 MiB)
    size_t qup_off = 0;        // HCA [32768, 1024] (32 MiB) or DSA q_b [16384, 1024] (16 MiB)
    size_t woa_off[3] = {0, 0, 0};  // HCA groups 5,6,7 each [1024, 4096] (4 MiB)
    size_t wob_off = 0;        // HCA [4096, 8192] (32 MiB)
    // Byte offsets in d_sc_slab_ (F32 scales on GPU)
    size_t comp_sc_off = 0;
    size_t ogate_sc_off = 0;
    size_t qup_sc_off = 0;
    size_t woa_sc_off[3] = {0, 0, 0};
    size_t wob_sc_off = 0;
  };

  const HrxContext* ctx_ = nullptr;
  HrxModule mod_gpu_;
  HrxModule mod_8192x1024_;
  HrxModule mod_16384x1024_;
  HrxModule mod_32768x1024_;
  HrxModule mod_1024x4096_;
  HrxModule mod_4096x8192_;

  HrxBuffer w_slab_;
  HrxBuffer d_sc_slab_;

  HrxBuffer d_lhs_1024_;       // [max_mblks, 512 KiB] shared
  HrxBuffer d_xsc_1024_;       // [max_T_pad] F32 shared
  HrxBuffer d_lhs_4096_x1_;    // [3 * max_mblks, 2 MiB] shared (slot 0 = comp / woa5, 1 = woa6, 2 = woa7)
  HrxBuffer d_xsc_4096_;       // [3 * max_T_pad] F32 shared
  HrxBuffer d_lhs_8192_;       // [4, 32 MiB] shared (up to T_npu=2048 for wo_b)
  HrxBuffer d_xsc_8192_;       // [2048] F32 shared

  HrxBuffer d_y_comp_;         // [max_mblks, 1 MiB] INT16 shared
  HrxBuffer d_y_qup_;          // [4, 32 MiB] INT16 shared (up to T_npu=2048 for q_up / q_b)
  HrxBuffer d_y_ogate_;        // [max_mblks, 16 MiB] INT16 shared (HCA 8192 or DSA 16384)
  HrxBuffer d_y_woa_;          // [3 * max_mblks, 1 MiB] INT16 shared (also reused for wo_b 4*4 MiB!)

  std::vector<LayerMeta> layers_;
  int max_T_pad_ = 0;
  bool lite_mode_ = false;
  bool has_qup_ = false;
  bool ready_ = false;
};

}  // namespace htr
