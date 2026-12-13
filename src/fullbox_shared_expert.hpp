#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "hrx_ctx.hpp"

namespace htr {

class FullBoxSharedExpert {
 public:
  FullBoxSharedExpert() = default;
  ~FullBoxSharedExpert();

  FullBoxSharedExpert(const FullBoxSharedExpert&) = delete;
  FullBoxSharedExpert& operator=(const FullBoxSharedExpert&) = delete;

  using EvalK5Fn = std::function<void(int layer_idx, int which, const HrxBuffer& I_buf,
                                      const HrxBuffer& out_buf, int K_in)>;

  bool init(const HrxContext& ctx, const std::string& kernel_dir, int num_layers, int max_tokens,
            const std::vector<bool>& is_moe_layer, const EvalK5Fn& eval_k5);

  bool ready() const { return ready_; }

  void launch_async(int layer_idx, const HrxBuffer& x_bf16, int T);
  void enqueue_situ_and_w2(int layer_idx, int T);
  void wait_npu_done();
  void wait_and_add(int layer_idx, const HrxBuffer& out_bf16, int T);

  double total_wait_ms() const { return total_wait_ms_; }
  double total_npu_ms() const { return total_npu_ms_; }
  double total_xq_ms() const { return total_xq_ms_; }
  double total_npu13_ms() const { return total_npu13_ms_; }
  double total_situ_ms() const { return total_situ_ms_; }
  double total_npu2_ms() const { return total_npu2_ms_; }
  double total_ydq_ms() const { return total_ydq_ms_; }
  int total_calls() const { return total_calls_; }
  void reset_stats() {
    total_wait_ms_ = total_npu_ms_ = total_xq_ms_ = total_npu13_ms_ =
        total_situ_ms_ = total_npu2_ms_ = total_ydq_ms_ = 0.0;
    total_calls_ = 0;
  }

 private:
  struct LayerMeta {
    bool active = false;
    size_t w13_off = 0;
    size_t w2_off = 0;
    size_t w13_sc_off = 0;
    size_t w2_sc_off = 0;
    std::vector<float> w1_sc;
    std::vector<float> w3_sc;
  };

  void parallel_for_units(int n_units, const std::function<void(int, int)>& fn);
  void cpu_worker_loop(int tid);
  void worker_loop();
  void run_bg_stages(int layer_idx, int T);

  const HrxContext* ctx_ = nullptr;
  HrxModule mod_gpu_;
  HrxModule mod_w13_;
  HrxModule mod_w2_;

  HrxBuffer w_slab_;
  HrxBuffer d_w13_sc_;
  HrxBuffer d_w2_sc_;
  HrxBuffer d_lhs_4096_;
  HrxBuffer d_x_sc_;
  HrxBuffer d_out_13_;
  HrxBuffer d_lhs_2048_;
  HrxBuffer d_act_sc_;
  HrxBuffer d_out_y_;

  std::vector<LayerMeta> layers_;
  int max_T_pad_ = 0;
  bool ready_ = false;
  bool use_gpu_situ_ = false;
  bool gpu_situ_enqueued_ = false;
  int gpu_situ_layer_ = -1;
  int gpu_situ_T_ = 0;

  static constexpr int CPU_POOL_N = 16;
  std::vector<std::thread> cpu_pool_;
  std::mutex cpu_mu_;
  std::condition_variable cpu_cv_go_;
  std::condition_variable cpu_cv_done_;
  bool cpu_stop_ = false;
  uint64_t cpu_gen_ = 0;
  int cpu_nunits_ = 0;
  int cpu_done_cnt_ = 0;
  const std::function<void(int, int)>* cpu_fn_ = nullptr;

  std::thread worker_;
  std::mutex mu_;
  std::condition_variable cv_req_;
  std::condition_variable cv_done_;
  bool stop_ = false;
  bool job_pending_ = false;
  bool job_inflight_ = false;
  int job_layer_ = -1;
  int job_T_ = 0;

  double total_wait_ms_ = 0.0;
  double total_npu_ms_ = 0.0;
  double total_xq_ms_ = 0.0;
  double total_npu13_ms_ = 0.0;
  double total_situ_ms_ = 0.0;
  double total_npu2_ms_ = 0.0;
  double total_ydq_ms_ = 0.0;
  int total_calls_ = 0;
};

}  // namespace htr
