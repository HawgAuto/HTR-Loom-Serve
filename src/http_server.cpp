#include "http_server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace htr {

namespace {

bool send_all(int fd, const char* data, size_t len) {
  size_t sent = 0;
  while (sent < len) {
    ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    sent += static_cast<size_t>(n);
  }
  return true;
}

bool send_str(int fd, const std::string& s) {
  return send_all(fd, s.data(), s.size());
}

std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

// Minimal zero-dependency JSON parser for OpenAI request bodies.
struct MiniJson {
  const char* p;
  const char* end;

  void ws() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }
  bool ch(char c) { ws(); if (p < end && *p == c) { ++p; return true; } return false; }

  static void append_utf8(std::string& o, uint32_t cp) {
    if (cp <= 0x7Fu) o.push_back(static_cast<char>(cp));
    else if (cp <= 0x7FFu) { o.push_back(static_cast<char>(0xC0u | (cp >> 6))); o.push_back(static_cast<char>(0x80u | (cp & 0x3Fu))); }
    else if (cp <= 0xFFFFu) { o.push_back(static_cast<char>(0xE0u | (cp >> 12))); o.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu))); o.push_back(static_cast<char>(0x80u | (cp & 0x3Fu))); }
    else { o.push_back(static_cast<char>(0xF0u | (cp >> 18))); o.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu))); o.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu))); o.push_back(static_cast<char>(0x80u | (cp & 0x3Fu))); }
  }

  bool str(std::string& out) {
    ws();
    if (p >= end || *p != '"') return false;
    ++p;
    out.clear();
    while (p < end) {
      char c = *p++;
      if (c == '"') return true;
      if (c == '\\' && p < end) {
        char e = *p++;
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (p + 4 > end) return false;
            char hex[5] = {p[0], p[1], p[2], p[3], 0};
            p += 4;
            uint32_t cp = static_cast<uint32_t>(std::strtoul(hex, nullptr, 16));
            append_utf8(out, cp);
            break;
          }
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }

  bool num(double& out) {
    ws();
    if (p >= end) return false;
    char* ep = nullptr;
    std::string tmp(p, std::min<size_t>(64, static_cast<size_t>(end - p)));
    out = std::strtod(tmp.c_str(), &ep);
    if (ep == tmp.c_str()) return false;
    p += static_cast<size_t>(ep - tmp.c_str());
    return true;
  }

  bool boolean(bool& out) {
    ws();
    if (p + 4 <= end && std::memcmp(p, "true", 4) == 0) { p += 4; out = true; return true; }
    if (p + 5 <= end && std::memcmp(p, "false", 5) == 0) { p += 5; out = false; return true; }
    return false;
  }

  bool skip() {
    ws();
    if (p >= end) return false;
    if (*p == '"') { std::string s; return str(s); }
    if (*p == '{') {
      ++p; ws();
      if (p < end && *p == '}') { ++p; return true; }
      std::string k;
      while (p < end) {
        if (!str(k) || !ch(':') || !skip()) return false;
        if (ch(',')) continue;
        return ch('}');
      }
      return false;
    }
    if (*p == '[') {
      ++p; ws();
      if (p < end && *p == ']') { ++p; return true; }
      while (p < end) {
        if (!skip()) return false;
        if (ch(',')) continue;
        return ch(']');
      }
      return false;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') ++p;
    return true;
  }
};

void send_json_response(int fd, int status, const char* status_text, const std::string& json) {
  std::ostringstream oss;
  oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << json.size() << "\r\n"
      << "Connection: close\r\n\r\n"
      << json;
  send_str(fd, oss.str());
}

void send_sse_headers(int fd) {
  const char* hdr =
      "HTTP/1.1 200 OK\r\n"
      "Content-Type: text/event-stream\r\n"
      "Cache-Control: no-cache\r\n"
      "Connection: close\r\n\r\n";
  send_all(fd, hdr, std::strlen(hdr));
}

int64_t unix_now() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

}  // namespace

OpenAiHttpServer::OpenAiHttpServer(const ErnieTokenizer& tokenizer, std::string model_id,
                                   GenerateFn gen_fn)
    : tok_(tokenizer), model_id_(std::move(model_id)), gen_fn_(std::move(gen_fn)) {}

OpenAiHttpServer::~OpenAiHttpServer() { stop(); }

bool OpenAiHttpServer::start(const std::string& host, int port) {
  listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) return false;
  int one = 1;
  ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (host.empty() || host == "0.0.0.0") {
    addr.sin_addr.s_addr = INADDR_ANY;
  } else {
    ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
  }
  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }
  if (::listen(listen_fd_, 64) < 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }
  socklen_t len = sizeof(addr);
  if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
    bound_port_ = ntohs(addr.sin_port);
  }
  running_.store(true);
  accept_thread_ = std::thread(&OpenAiHttpServer::accept_loop, this);
  return true;
}

void OpenAiHttpServer::stop() {
  if (!running_.exchange(false)) return;
  if (listen_fd_ >= 0) {
    ::shutdown(listen_fd_, SHUT_RDWR);
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  if (accept_thread_.joinable()) accept_thread_.join();
}

void OpenAiHttpServer::accept_loop() {
  while (running_.load()) {
    sockaddr_in caddr{};
    socklen_t clen = sizeof(caddr);
    int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&caddr), &clen);
    if (cfd < 0) {
      if (!running_.load()) break;
      continue;
    }
    int one = 1;
    ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::thread(&OpenAiHttpServer::handle_client, this, cfd).detach();
  }
}

void OpenAiHttpServer::handle_client(int fd) {
  std::string req;
  req.reserve(4096);
  char buf[4096];
  size_t header_end = std::string::npos;
  size_t content_len = 0;

  while (true) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    req.append(buf, static_cast<size_t>(n));
    if (header_end == std::string::npos) {
      header_end = req.find("\r\n\r\n");
      if (header_end != std::string::npos) {
        std::string hdrs = req.substr(0, header_end);
        // Case-insensitive Content-Length search
        std::string low = hdrs;
        std::transform(low.begin(), low.end(), low.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        size_t cl = low.find("content-length:");
        if (cl != std::string::npos) {
          content_len = std::strtoull(low.c_str() + cl + 15, nullptr, 10);
        }
      }
    }
    if (header_end != std::string::npos && req.size() >= header_end + 4 + content_len) break;
  }

  if (header_end == std::string::npos) {
    ::close(fd);
    return;
  }

  size_t line_end = req.find("\r\n");
  std::string req_line = req.substr(0, line_end);
  std::string method, path;
  {
    std::istringstream iss(req_line);
    iss >> method >> path;
  }
  std::string body = req.substr(header_end + 4, content_len);

  if (method == "GET" && path == "/health") {
    send_json_response(fd, 200, "OK", "{\"status\":\"ok\"}");
  } else if (method == "GET" && path == "/v1/models") {
    std::string j = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_id_) +
                    "\",\"object\":\"model\",\"owned_by\":\"htr-loom-serve\"}]}";
    send_json_response(fd, 200, "OK", j);
  } else if (method == "POST" && path == "/v1/chat/completions") {
    handle_chat_completions(fd, body);
  } else if (method == "POST" && path == "/v1/completions") {
    handle_completions(fd, body);
  } else {
    send_json_response(fd, 404, "Not Found", "{\"error\":\"not found\"}");
  }
  ::close(fd);
}

void OpenAiHttpServer::handle_chat_completions(int fd, const std::string& body) {
  std::vector<ChatMessage> messages;
  GenerationRequest greq;
  greq.temperature = 1.0f;  // Baidu generation_config.json defaults (override per request)
  greq.top_p = 0.95f;
  ChatRenderOptions ropts;

  MiniJson j{body.data(), body.data() + body.size()};
  if (!j.ch('{')) {
    send_json_response(fd, 400, "Bad Request", "{\"error\":\"invalid json\"}");
    return;
  }
  std::string key;
  while (j.p < j.end) {
    if (j.ch('}')) break;
    if (!j.str(key) || !j.ch(':')) break;
    if (key == "messages") {
      if (j.ch('[')) {
        while (j.p < j.end && !j.ch(']')) {
          if (j.ch('{')) {
            ChatMessage m;
            std::string mk;
            while (j.p < j.end && !j.ch('}')) {
              if (!j.str(mk) || !j.ch(':')) break;
              if (mk == "role") j.str(m.role);
              else if (mk == "content") j.str(m.content);
              else if (mk == "reasoning_content") j.str(m.reasoning_content);
              else j.skip();
              j.ch(',');
            }
            messages.push_back(std::move(m));
          }
          j.ch(',');
        }
      }
    } else if (key == "max_tokens" || key == "max_completion_tokens") {
      double v = 256;
      if (j.num(v)) greq.max_tokens = std::max(1, static_cast<int>(v));
    } else if (key == "temperature") {
      double v = 0.0;
      if (j.num(v)) greq.temperature = static_cast<float>(v);
    } else if (key == "top_p") {
      double v = 1.0;
      if (j.num(v)) greq.top_p = static_cast<float>(v);
    } else if (key == "top_k") {
      double v = 0.0;
      if (j.num(v)) greq.top_k = std::max(0, static_cast<int>(v));
    } else if (key == "seed") {
      double v = 0.0;
      if (j.num(v)) greq.seed = static_cast<uint64_t>(std::max(0.0, v));
    } else if (key == "conf_trunc_thresh") {
      double v = 0.0;
      if (j.num(v)) greq.conf_trunc_thresh = static_cast<float>(std::max(0.0, v));
    } else if (key == "stream") {
      j.boolean(greq.stream);
    } else if (key == "chat_template_kwargs") {
      if (j.ch('{')) {
        std::string ck;
        while (j.p < j.end && !j.ch('}')) {
          if (!j.str(ck) || !j.ch(':')) break;
          if (ck == "enable_thinking") {
            bool et = true;
            if (j.boolean(et)) { ropts.enable_thinking = et; greq.enable_thinking = et; }
          } else {
            j.skip();
          }
          j.ch(',');
        }
      }
    } else {
      j.skip();
    }
    j.ch(',');
  }

  greq.prompt_ids = tok_.encode_chat(messages, ropts);
  const int64_t created = unix_now();
  const std::string cid = "chatcmpl-" + std::to_string(created);

  bool in_think = ropts.enable_thinking;
  if (greq.stream) {
    send_sse_headers(fd);
    auto stats = gen_fn_(greq, [&](int32_t tid) -> bool {
      if (tid == tok_.im_end_id() || tid == tok_.eos_id()) return false;
      if (tid == tok_.think_start_id()) { in_think = true; return true; }
      if (tid == tok_.think_end_id()) { in_think = false; return true; }
      std::string piece = tok_.decode_token(tid, true);
      if (piece.empty()) return true;
      const char* field = in_think ? "reasoning_content" : "content";
      std::string chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                          std::to_string(created) + ",\"model\":\"" + json_escape(model_id_) +
                          "\",\"choices\":[{\"index\":0,\"delta\":{\"" + field + "\":\"" +
                          json_escape(piece) + "\"},\"finish_reason\":null}]}\n\n";
      return send_str(fd, chunk);
    });
    std::string tail = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                       std::to_string(created) + ",\"model\":\"" + json_escape(model_id_) +
                       "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" +
                       stats.finish_reason + "\"}],\"usage\":{\"prompt_tokens\":" +
                       std::to_string(stats.prompt_tokens) + ",\"completion_tokens\":" +
                       std::to_string(stats.completion_tokens) + ",\"total_tokens\":" +
                       std::to_string(stats.prompt_tokens + stats.completion_tokens) + "}}\n\ndata: [DONE]\n\n";
    send_str(fd, tail);
  } else {
    std::string reasoning, content;
    auto stats = gen_fn_(greq, [&](int32_t tid) -> bool {
      if (tid == tok_.im_end_id() || tid == tok_.eos_id()) return false;
      if (tid == tok_.think_start_id()) { in_think = true; return true; }
      if (tid == tok_.think_end_id()) { in_think = false; return true; }
      std::string piece = tok_.decode_token(tid, true);
      if (in_think) reasoning += piece;
      else content += piece;
      return true;
    });
    std::ostringstream oss;
    oss << "{\"id\":\"" << cid << "\",\"object\":\"chat.completion\",\"created\":" << created
        << ",\"model\":\"" << json_escape(model_id_) << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
        << json_escape(content) << "\"";
    if (!reasoning.empty()) oss << ",\"reasoning_content\":\"" << json_escape(reasoning) << "\"";
    oss << "},\"finish_reason\":\"" << stats.finish_reason << "\"}],\"usage\":{\"prompt_tokens\":"
        << stats.prompt_tokens << ",\"completion_tokens\":" << stats.completion_tokens
        << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens) << "}}";
    send_json_response(fd, 200, "OK", oss.str());
  }
}

void OpenAiHttpServer::handle_completions(int fd, const std::string& body) {
  std::string prompt;
  GenerationRequest greq;
  greq.temperature = 1.0f;  // Baidu generation_config.json defaults (override per request)
  greq.top_p = 0.95f;
  MiniJson j{body.data(), body.data() + body.size()};
  if (!j.ch('{')) {
    send_json_response(fd, 400, "Bad Request", "{\"error\":\"invalid json\"}");
    return;
  }
  std::string key;
  while (j.p < j.end) {
    if (j.ch('}')) break;
    if (!j.str(key) || !j.ch(':')) break;
    if (key == "prompt") j.str(prompt);
    else if (key == "max_tokens") { double v = 128; if (j.num(v)) greq.max_tokens = std::max(1, static_cast<int>(v)); }
    else if (key == "temperature") { double v = 1.0; if (j.num(v)) greq.temperature = static_cast<float>(v); }
    else if (key == "top_p") { double v = 0.95; if (j.num(v)) greq.top_p = static_cast<float>(v); }
    else if (key == "top_k") { double v = 0.0; if (j.num(v)) greq.top_k = std::max(0, static_cast<int>(v)); }
    else if (key == "seed") { double v = 0.0; if (j.num(v)) greq.seed = static_cast<uint64_t>(std::max(0.0, v)); }
    else if (key == "conf_trunc_thresh") { double v = 0.0; if (j.num(v)) greq.conf_trunc_thresh = static_cast<float>(std::max(0.0, v)); }
    else if (key == "stream") j.boolean(greq.stream);
    else j.skip();
    j.ch(',');
  }
  greq.prompt_ids = tok_.encode(prompt);
  const int64_t created = unix_now();
  const std::string cid = "cmpl-" + std::to_string(created);

  std::string text;
  auto stats = gen_fn_(greq, [&](int32_t tid) -> bool {
    if (tid == tok_.im_end_id() || tid == tok_.eos_id()) return false;
    text += tok_.decode_token(tid, false);
    return true;
  });
  std::ostringstream oss;
  oss << "{\"id\":\"" << cid << "\",\"object\":\"text_completion\",\"created\":" << created
      << ",\"model\":\"" << json_escape(model_id_) << "\",\"choices\":[{\"index\":0,\"text\":\""
      << json_escape(text) << "\",\"finish_reason\":\"" << stats.finish_reason
      << "\"}],\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
      << ",\"completion_tokens\":" << stats.completion_tokens
      << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens) << "}}";
  send_json_response(fd, 200, "OK", oss.str());
}

}  // namespace htr
