#include "paths.hpp"
#include "http_server.hpp"
#include "ernie55_kv.hpp"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

static std::string http_exchange(int port, const std::string& req) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(fd);
    return {};
  }
  ::send(fd, req.data(), req.size(), 0);
  std::string resp;
  char buf[4096];
  while (true) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    resp.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
  return resp;
}

int main() {
  // 1) Verify cbscale & YaRN table sanity
  float cb = htr::htr_rdna24_cbscale();
  auto cs = htr::build_yarn_cos_sin_table(16, 64, 8000000.0, 16.0, 32.0, 1.0, 65536, true);
  std::printf("htr_rdna24_cbscale = %.9f (expected ~0.0067867xx), yarn_table=%zu floats\n", cb, cs.size());
  if (std::fabs(cb - 0.0067867f) > 5e-4f || cs.size() != 16 * 64) {
    std::fprintf(stderr, "FAIL: cbscale or yarn table\n");
    return 1;
  }

  // 2) Verify OpenAI HTTP + SSE server end-to-end with real ERNIE-5.5 tokenizer
  htr::ErnieTokenizer tok;
  if (!tok.load(htr::model_dir() + "/tokenizer.json")) return 1;

  int last_seen_think_budget = -999;
  auto mock_gen = [&](const htr::GenerationRequest& req, const htr::TokenEmitFn& emit) {
    last_seen_think_budget = req.think_budget;
    htr::GenerationStats st;
    st.prompt_tokens = static_cast<int>(req.prompt_ids.size());
    auto think_ids = tok.encode_text("Reasoning step.");
    auto ans_ids = tok.encode_text("Hello from bare-host htr-loom-serve!");
    for (int32_t id : think_ids) { if (!emit(id)) break; ++st.completion_tokens; }
    emit(tok.think_end_id());
    for (int32_t id : ans_ids) { if (!emit(id)) break; ++st.completion_tokens; }
    emit(tok.im_end_id());
    st.finish_reason = "stop";
    return st;
  };

  htr::OpenAiHttpServer srv(tok, "ernie-5.5-flash", mock_gen);
  if (!srv.start("127.0.0.1", 0)) {
    std::fprintf(stderr, "FAIL: server bind\n");
    return 1;
  }
  int port = srv.port();
  std::printf("Started OpenAiHttpServer on 127.0.0.1:%d\n", port);

  // Health check
  auto h = http_exchange(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
  if (h.find("\"status\":\"ok\"") == std::string::npos) { std::fprintf(stderr, "FAIL /health: %s\n", h.c_str()); return 1; }

  // Non-streaming chat completion with reasoning split
  std::string body1 = R"({"model":"ernie-5.5-flash","messages":[{"role":"user","content":"Hi"}],"max_tokens":32,"stream":false})";
  std::string r1 = http_exchange(port, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                                           std::to_string(body1.size()) + "\r\n\r\n" + body1);
  if (r1.find("\"reasoning_content\":\"Reasoning step.\"") == std::string::npos ||
      r1.find("\"content\":\"Hello from bare-host htr-loom-serve!\"") == std::string::npos) {
    std::fprintf(stderr, "FAIL non-stream chat: %s\n", r1.c_str());
    return 1;
  }

  // Streaming SSE chat completion
  std::string body2 = R"({"model":"ernie-5.5-flash","messages":[{"role":"user","content":"Hi"}],"max_tokens":32,"stream":true})";
  std::string r2 = http_exchange(port, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                                           std::to_string(body2.size()) + "\r\n\r\n" + body2);
  if (r2.find("text/event-stream") == std::string::npos ||
      r2.find("\"reasoning_content\"") == std::string::npos ||
      r2.find("\"content\"") == std::string::npos ||
      r2.find("data: [DONE]") == std::string::npos) {
    std::fprintf(stderr, "FAIL SSE chat: %s\n", r2.c_str());
    return 1;
  }

  // S6.1: think_budget math + HTTP JSON parsing checks
  if (htr::compute_think_budget_limit(true, 0, 128) != 43 ||
      htr::compute_think_budget_limit(true, 40, 300) != 40 ||
      htr::compute_think_budget_limit(true, -1, 300) != 0 ||
      htr::compute_think_budget_limit(false, 40, 300) != 0 ||
      htr::compute_think_budget_limit(true, 0, 32) != 0) {
    std::fprintf(stderr, "FAIL compute_think_budget_limit\n");
    return 1;
  }
  auto post_json = [&](const std::string& body) {
    return http_exchange(port, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                                   std::to_string(body.size()) + "\r\n\r\n" + body);
  };
  (void)post_json(R"({"model":"ernie-5.5-flash","messages":[{"role":"user","content":"Hi"}],"max_tokens":128,"stream":false})");
  if (last_seen_think_budget != 43) {
    std::fprintf(stderr, "FAIL auto@128 think_budget=%d expected 43\n", last_seen_think_budget);
    return 1;
  }
  (void)post_json(R"({"model":"ernie-5.5-flash","messages":[{"role":"user","content":"Hi"}],"max_tokens":300,"think_budget":40,"stream":false})");
  if (last_seen_think_budget != 40) {
    std::fprintf(stderr, "FAIL explicit think_budget=%d expected 40\n", last_seen_think_budget);
    return 1;
  }
  (void)post_json(R"({"model":"ernie-5.5-flash","messages":[{"role":"user","content":"Hi"}],"max_tokens":300,"thinking":{"budget_tokens":55},"stream":false})");
  if (last_seen_think_budget != 55) {
    std::fprintf(stderr, "FAIL thinking.budget_tokens=%d expected 55\n", last_seen_think_budget);
    return 1;
  }
  (void)post_json(R"({"model":"ernie-5.5-flash","messages":[{"role":"user","content":"Hi"}],"max_tokens":300,"think_budget":-1,"stream":false})");
  if (last_seen_think_budget != 0) {
    std::fprintf(stderr, "FAIL disabled think_budget=%d expected 0\n", last_seen_think_budget);
    return 1;
  }

  srv.stop();
  std::printf("=== OpenAI HTTP/SSE Server + KV/YaRN Test PASSED ===\n");
  return 0;
}
