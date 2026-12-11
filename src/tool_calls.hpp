#pragma once
// Tool calling support for the ERNIE-5.5 chat protocol:
//   * a small JSON value type with a Python-compatible serializer (json.dumps(ensure_ascii=False))
//   * request parsing for chat messages / tools (OpenAI wire format)
//   * parsing of <ernie:tool_call> ... </ernie:tool_call> blocks emitted by the model
// Port of the reference encoding_ernie.py / decoding_ernie.py shipped with the checkpoint.

#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tokenizer.hpp"

namespace htr {

struct JsonValue {
  enum class Type { Null, Bool, Number, String, Array, Object };
  Type type = Type::Null;
  bool b = false;
  std::string s;  // String value, or the source lexeme for Number
  std::vector<JsonValue> arr;
  std::vector<std::pair<std::string, JsonValue>> obj;  // insertion ordered, keys unique (last value wins)

  const JsonValue* get(std::string_view key) const;  // nullptr if absent or not an object
  bool is_string() const { return type == Type::String; }
  bool is_object() const { return type == Type::Object; }
  bool is_array() const { return type == Type::Array; }
};

bool json_parse(std::string_view text, JsonValue& out, std::string* err = nullptr);
// Python json.dumps(value, ensure_ascii=False, sort_keys=sort_keys) with default separators (", ", ": ").
std::string json_dump(const JsonValue& v, bool sort_keys);

struct ParsedChatRequest {
  std::vector<ChatMessage> messages;
  ChatRenderOptions ropts;
  std::vector<JsonValue> tools;  // kept for schema-aware argument typing of generated calls
};
// Reads messages / tools / parallel_tool_calls / reasoning_effort / chat_template_kwargs from an
// OpenAI chat-completions request object. Returns false and sets err on invalid input.
bool parse_chat_request(const JsonValue& req, ParsedChatRequest& out, std::string& err);

struct ParsedToolCall {
  std::string id;
  std::string name;
  std::string arguments_json;  // JSON object text
};
// Parses the text between <ernie:tool_call> and </ernie:tool_call>. Argument values are typed using
// the matching tool's JSON schema when available (string vs number/bool/array/object).
bool parse_tool_call_block(const std::string& body, const std::vector<JsonValue>& tools,
                           std::vector<ParsedToolCall>& out, std::string& err);

}  // namespace htr
