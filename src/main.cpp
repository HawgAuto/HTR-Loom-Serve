#include "ernie55_engine.hpp"
#include "ernie55_scheduler.hpp"
#include "http_server.hpp"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

namespace {
std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop.store(true); }
}  // namespace

int main(int argc, char** argv) {
  htr::EngineConfig cfg;
  std::string host = "0.0.0.0";
  int port = 8000;
  int think_budget = 0;
  bool has_mbt_flag = false;
  if (const char* e = std::getenv("HTR_THINK_BUDGET"); e && *e) think_budget = std::atoi(e);

  for (int i = 1; i < argc; ++i) {
    auto arg = [&](const char* flag) { return std::strcmp(argv[i], flag) == 0 && i + 1 < argc; };
    if (arg("--model")) cfg.model_dir = argv[++i];
    else if (arg("--kernels")) cfg.kernel_dir = argv[++i];
    else if (arg("--mode")) cfg.mode = argv[++i];
    else if (arg("--host")) host = argv[++i];
    else if (arg("--port")) port = std::atoi(argv[++i]);
    else if (arg("--max-seqs")) cfg.max_seqs = std::atoi(argv[++i]);
    else if (arg("--max-seq-len")) cfg.max_seq_len = std::atoi(argv[++i]);
    else if (arg("--max-batch-tokens")) { cfg.max_batch_tokens = std::atoi(argv[++i]); has_mbt_flag = true; }
    else if (arg("--max-layers")) cfg.max_layers = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--no-experts") == 0) cfg.load_experts = false;
    else if (arg("--draft-dir")) cfg.draft_dir = argv[++i];
    else if (arg("--dspark-k")) cfg.dspark_k = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--repack-b128") == 0) cfg.repack_b128 = true;
    else if (std::strcmp(argv[i], "--no-repack-b128") == 0) cfg.repack_b128 = false;
    else if (std::strcmp(argv[i], "--no-graph") == 0) cfg.use_decode_graph = false;
    else if (arg("--think-budget")) think_budget = std::atoi(argv[++i]);
    else if (arg("--photon-adapter")) cfg.photon_adapter_path = argv[++i];
    else if (arg("--photon-min-len")) cfg.photon_min_len = std::atoi(argv[++i]);
    else if (arg("--photon-dsa-budget")) cfg.photon_dsa_budget = std::atoi(argv[++i]);
    else if (arg("--photon-hops")) cfg.photon_hops = std::max(0, std::min(4, std::atoi(argv[++i])));
    else if (arg("--prefix-cache-mb")) cfg.prefix_cache_mb = std::max(0, std::atoi(argv[++i]));
    else if (arg("--kv-cache-dir")) cfg.kv_cache_dir = argv[++i];
    else if (arg("--kv-cache-gb")) cfg.kv_cache_gb = std::max(0, std::atoi(argv[++i]));
  }

  if (!has_mbt_flag && cfg.mode == "strix-fullbox") cfg.max_batch_tokens = 4096;
  std::printf("=== htr-loom-serve (bare-host libhrx + native .loom gfx1151) ===\n");
  htr::Ernie55Engine engine(cfg);
  if (!engine.init()) {
    std::fprintf(stderr, "Failed to initialize Ernie55Engine\n");
    return 1;
  }

  htr::Ernie55Scheduler scheduler(engine, cfg.max_seqs);
  scheduler.start();
  htr::OpenAiHttpServer server(
      engine.tokenizer(), "ernie-5.5-flash",
      [&](const htr::GenerationRequest& req, const htr::TokenEmitFn& emit) {
        return scheduler.generate(req, emit);
      });
  server.set_context_limit(cfg.max_seq_len);
  server.set_think_budget(think_budget);
  if (!server.start(host, port)) {
    std::fprintf(stderr, "Failed to bind HTTP server on %s:%d\n", host.c_str(), port);
    return 1;
  }
  std::printf("Serving OpenAI API on http://%s:%d (Ctrl+C to stop)\n", host.c_str(), server.port());
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  while (!g_stop.load()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
  server.stop();
  scheduler.stop();
  return 0;
}
