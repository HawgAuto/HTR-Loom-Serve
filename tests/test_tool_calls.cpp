// Offline checks for tool-call support (no GPU needed).
//   test_tool_calls render <tokenizer.json> <request.json>   -> prints prompt token ids
//   test_tool_calls parse  <tools.json|-> <block.txt>         -> prints parsed calls as JSON lines
#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>

#include "tokenizer.hpp"
#include "tool_calls.hpp"

static std::string slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s render <tokenizer.json> <request.json> | parse <tools.json|-> <block.txt>\n", argv[0]);
    return 2;
  }
  std::string mode = argv[1];
  if (mode == "render") {
    htr::ErnieTokenizer tok;
    if (!tok.load(argv[2])) return 1;
    htr::JsonValue req;
    std::string err;
    if (!htr::json_parse(slurp(argv[3]), req, &err)) { std::fprintf(stderr, "json: %s\n", err.c_str()); return 1; }
    htr::ParsedChatRequest p;
    if (!htr::parse_chat_request(req, p, err)) { std::fprintf(stderr, "request: %s\n", err.c_str()); return 3; }
    auto ids = tok.encode_chat(p.messages, p.ropts);
    for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? " " : "", ids[i]);
    std::printf("\n");
    return 0;
  }
  if (mode == "parse") {
    std::vector<htr::JsonValue> tools;
    if (std::string(argv[2]) != "-") {
      htr::JsonValue t;
      std::string err;
      if (!htr::json_parse(slurp(argv[2]), t, &err) || !t.is_array()) { std::fprintf(stderr, "tools json bad\n"); return 1; }
      tools = t.arr;
    }
    std::vector<htr::ParsedToolCall> calls;
    std::string err;
    if (!htr::parse_tool_call_block(slurp(argv[3]), tools, calls, err)) {
      std::printf("ERROR %s\n", err.c_str());
      return 4;
    }
    for (const auto& c : calls) std::printf("%s %s\n", c.name.c_str(), c.arguments_json.c_str());
    return 0;
  }
  return 2;
}
