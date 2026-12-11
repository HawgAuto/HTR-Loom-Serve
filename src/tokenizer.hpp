#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace htr {

struct ToolCallSpec {
  std::string name;
  std::string arguments_json;  // JSON object text
};

struct ChatMessage {
  std::string role;               // "system", "user", "assistant", "tool"
  std::string content;
  std::string reasoning_content;  // optional assistant reasoning
  std::vector<ToolCallSpec> tool_calls;  // assistant tool calls (rendered as <ernie:tool_call> blocks)
};

struct ChatRenderOptions {
  bool add_generation_prompt = true;
  bool enable_thinking = true;
  std::string reasoning_effort = "high";
  bool has_tools = false;
  bool parallel_tool_calls = true;  // only rendered when has_tools
  std::string tool_list;            // pre-rendered ", "-joined tool schemas (sorted-key JSON)
};

// Zero-dependency C++20 GPT-2 ByteLevel BPE tokenizer tailored for ERNIE-5.5 tokenizer.json.
class ErnieTokenizer {
 public:
  bool load(const std::string& tokenizer_json_path);

  // Encode plain text (no added-token interception, matches ERNIE encode_segments text run).
  std::vector<int32_t> encode_text(std::string_view text) const;

  // Encode with special/added token matching (standard encode).
  std::vector<int32_t> encode(std::string_view text) const;

  // Render ERNIE-5.5 chat conversation directly into token IDs (safe segment-by-segment).
  std::vector<int32_t> encode_chat(const std::vector<ChatMessage>& messages,
                                   const ChatRenderOptions& opts = {}) const;

  // Decode token IDs back to UTF-8 text (skip_special=true drops special added tokens).
  std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
  std::string decode_token(int32_t id, bool skip_special = false) const;

  int32_t token_to_id(std::string_view tok) const;
  size_t vocab_size() const { return id_to_token_.size(); }

  int32_t pad_id() const { return pad_id_; }
  int32_t bos_id() const { return bos_id_; }
  int32_t eos_id() const { return eos_id_; }
  int32_t im_start_id() const { return im_start_id_; }
  int32_t im_end_id() const { return im_end_id_; }
  int32_t think_start_id() const { return think_start_id_; }
  int32_t think_end_id() const { return think_end_id_; }
  int32_t tool_call_id() const { return tool_call_id_; }
  int32_t tool_call_end_id() const { return tool_call_end_id_; }

 private:
  void init_byte_tables();
  void pretokenize(std::string_view text, std::vector<std::string>& out) const;
  void bpe_encode_piece(std::string_view utf8_piece, std::vector<int32_t>& out) const;

  // Byte <-> ByteLevel unicode string (GPT-2 byte encoder)
  std::string byte_to_unicode_[256];
  std::unordered_map<uint32_t, uint8_t> unicode_to_byte_;

  std::vector<std::string> id_to_token_;
  std::vector<uint8_t> id_is_special_;
  std::unordered_map<std::string, int32_t> token_to_id_;
  std::unordered_map<std::string, int32_t> added_tokens_;
  std::vector<std::pair<std::string, int32_t>> added_sorted_;  // longest-first

  // Merge rank: pack (id_a << 32) | id_b -> rank (0 = highest priority)
  std::unordered_map<uint64_t, uint32_t> merge_ranks_;

  int32_t pad_id_ = 0;
  int32_t bos_id_ = 1;
  int32_t eos_id_ = 8;
  int32_t im_start_id_ = 7;
  int32_t im_end_id_ = 8;
  int32_t think_start_id_ = -1;
  int32_t think_end_id_ = -1;
  int32_t tool_call_id_ = -1;
  int32_t tool_call_end_id_ = -1;
};

}  // namespace htr
