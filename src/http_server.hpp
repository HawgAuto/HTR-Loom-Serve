#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "tokenizer.hpp"

namespace htr {

struct GenerationRequest {
  std::vector<int32_t> prompt_ids;
  int max_tokens = 256;
  float temperature = 0.0f;
  float top_p = 1.0f;
  int top_k = 0;
  uint64_t seed = 0;
  float conf_trunc_thresh = 0.0f;  // >0: drop low-confidence draft tail before target verify
  bool stream = false;
  bool enable_thinking = true;
  // Token ids masked out of the FIRST sampled token only (logit -> -inf). Used by the min-think
  // policy so a thinking turn cannot open with an immediately closed (empty) think block.
  std::vector<int32_t> first_token_ban;
};

// Called for each generated token id. Return false to abort generation (client disconnect).
using TokenEmitFn = std::function<bool(int32_t token_id)>;

struct GenerationStats {
  int prompt_tokens = 0;
  int completion_tokens = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  std::string finish_reason = "stop";
};

// Engine hook supplied to HttpServer.
using GenerateFn = std::function<GenerationStats(const GenerationRequest&, const TokenEmitFn&)>;

class OpenAiHttpServer {
 public:
  OpenAiHttpServer(const ErnieTokenizer& tokenizer, std::string model_id, GenerateFn gen_fn);
  ~OpenAiHttpServer();

  bool start(const std::string& host, int port);
  // Default generation budget when the client omits max_tokens: remaining context (vLLM-like).
  void set_context_limit(int64_t tokens) { context_limit_ = tokens; }
  void stop();
  int port() const { return bound_port_; }
  bool is_running() const { return running_.load(); }

 private:
  void accept_loop();
  void handle_client(int fd);
  void handle_chat_completions(int fd, const std::string& body);
  void handle_completions(int fd, const std::string& body);

  const ErnieTokenizer& tok_;
  std::string model_id_;
  GenerateFn gen_fn_;
  int64_t context_limit_ = 0;
  int listen_fd_ = -1;
  int bound_port_ = 0;
  std::atomic<bool> running_{false};
  std::thread accept_thread_;
};

}  // namespace htr
