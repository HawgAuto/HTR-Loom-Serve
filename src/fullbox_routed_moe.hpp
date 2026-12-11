#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "ernie55_weights.hpp"
#include "hrx_ctx.hpp"

namespace htr {

class FullBoxSharedExpert;

// Full-Box Phase 2B: Zero-Extra-Weight-RAM Routed MoE Offload on 32-core XDNA2 NPU.
// Uses native AIE2P K=3 w32soa4 RDNA24 on-tile dequant (k3_rdna24_m256_2048x2048.xdna)
// to steal hot M=256 routed expert chunks in the idle XDNA2 window after SharedExpert finishes.
class FullBoxRoutedMoE {
 public:
  static constexpr int MAX_CHUNKS = 24;
  static constexpr int MAX_UNIQ = 24;
  static constexpr int M_CHUNK = 256;
  static constexpr int H_MOE = 2048;

  FullBoxRoutedMoE() = default;
  ~FullBoxRoutedMoE();

  FullBoxRoutedMoE(const FullBoxRoutedMoE&) = delete;
  FullBoxRoutedMoE& operator=(const FullBoxRoutedMoE&) = delete;

  bool init(const HrxContext& ctx, const std::string& kernel_dir);
  bool ready() const { return ready_; }

  // Stage stolen chunks on GPU (copy unique weights/meta + pack int8 X1) BEFORE GPU runs remaining w1w3/w2.
  // Returns number of stolen chunks actually staged (0 if none).
  int stage_gpu_async(const MoeWeights& moe, const HrxBuffer& q_full_f16,
                      const std::vector<int>& chunk_eids,
                      const std::vector<int32_t>& chunk_slots);

  // Zero-quant P28/P33 INT8 staging: reads symmetric INT8 q_full[gpu_slots + c*256 + m] + ascale!
  int stage_gpu_async_i8(const MoeWeights& moe, const HrxBuffer& q_full_i8,
                         const HrxBuffer& ascale, int gpu_slots,
                         const std::vector<int>& chunk_eids,
                         const std::vector<int32_t>& chunk_slots);

  // Launch background XDNA2 execution (waits for optional pre_wait callback e.g. SharedExpert NPU completion).
  void launch_npu_async(std::function<void()> wait_prev_npu);

  // Wait for XDNA2 + CPU post to finish and dispatch GPU scatter into vha_out.
  void wait_and_scatter(const HrxBuffer& vha_out_bf16);

  double total_wait_ms() const { return total_wait_ms_; }
  double total_npu_ms() const { return total_npu_ms_; }
  int total_chunks() const { return total_chunks_; }
  int total_calls() const { return total_calls_; }
  void reset_stats() {
    total_wait_ms_ = total_npu_ms_ = 0.0;
    total_chunks_ = total_calls_ = 0;
  }

 private:
  void worker_loop();
  void cpu_worker_loop(int tid);
  void parallel_for_rows(int n_rows, const std::function<void(int, int)>& fn);
  void run_bg_routed();
  void run_mid_chunk(int c, int y_slot);
  void run_post_chunk(int c, int y_slot);

  const HrxContext* ctx_ = nullptr;
  HrxModule mod_gpu_;
  HrxModule mod_k3_m256_;

  HrxBuffer d_w_slab_;     // [MAX_UNIQ * 3, 1572864]
  HrxBuffer d_meta_;       // [MAX_UNIQ, 16384]
  HrxBuffer d_uniq_eids_;  // [MAX_UNIQ] i32
  HrxBuffer d_slots_;      // [MAX_CHUNKS * 256] i32
  HrxBuffer d_x1_;         // [MAX_CHUNKS, 524288] i8
  HrxBuffer d_x1_sc_;      // [MAX_CHUNKS * 256] f32
  HrxBuffer d_x2_;         // [MAX_CHUNKS, 524288] i8
  HrxBuffer d_x2_sc_;      // [MAX_CHUNKS * 256] f32 (host vector is enough, keep vector)
  HrxBuffer d_y1_[2];      // 2x 1048576 B i16
  HrxBuffer d_y3_[2];      // 2x 1048576 B i16
  HrxBuffer d_y2_[2];      // 2x 1048576 B i16
  HrxBuffer d_out_bf16_;   // [MAX_CHUNKS, 256 * 2048 * 2] bf16

  std::vector<float> h_x2_sc_;
  int cur_n_chunks_ = 0;
  int cur_n_uniq_ = 0;
  int chunk_u_[MAX_CHUNKS]{};
  bool ready_ = false;

  int cpu_threads_ = 4;
  std::vector<std::thread> cpu_pool_;
  std::mutex cpu_mu_;
  std::condition_variable cpu_cv_go_;
  std::condition_variable cpu_cv_done_;
  bool cpu_stop_ = false;
  uint64_t cpu_gen_ = 0;
  int cpu_nrows_ = 0;
  int cpu_done_cnt_ = 0;
  const std::function<void(int, int)>* cpu_fn_ = nullptr;

  std::thread worker_;
  std::mutex mu_;
  std::condition_variable cv_req_;
  std::condition_variable cv_done_;
  bool stop_ = false;
  bool job_pending_ = false;
  bool job_inflight_ = false;
  std::function<void()> pre_wait_fn_;

  double total_wait_ms_ = 0.0;
  double total_npu_ms_ = 0.0;
  int total_chunks_ = 0;
  int total_calls_ = 0;
};

}  // namespace htr
