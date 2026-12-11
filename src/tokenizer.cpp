#include "tokenizer.hpp"

#include <cstdlib>
#include "tool_calls.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace htr {

namespace {

// Minimal fast streaming JSON string reader for tokenizer.json (~14 MB).
struct JsonCursor {
  const char* p;
  const char* end;

  void skip_ws() {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
  }

  bool consume(char c) {
    skip_ws();
    if (p < end && *p == c) { ++p; return true; }
    return false;
  }

  static void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
      out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
      out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
  }

  static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
  }

  bool parse_hex4(uint32_t& out) {
    if (p + 4 > end) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      int h = hex_val(*p++);
      if (h < 0) return false;
      v = (v << 4) | static_cast<uint32_t>(h);
    }
    out = v;
    return true;
  }

  bool parse_string(std::string& out) {
    skip_ws();
    if (p >= end || *p != '"') return false;
    ++p;
    out.clear();
    while (p < end) {
      char c = *p++;
      if (c == '"') return true;
      if (c == '\\') {
        if (p >= end) return false;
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
            uint32_t u1 = 0;
            if (!parse_hex4(u1)) return false;
            if (u1 >= 0xD800u && u1 <= 0xDBFFu && p + 2 <= end && p[0] == '\\' && p[1] == 'u') {
              p += 2;
              uint32_t u2 = 0;
              if (!parse_hex4(u2)) return false;
              uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
              append_utf8(out, cp);
            } else {
              append_utf8(out, u1);
            }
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

  bool parse_int(int64_t& out) {
    skip_ws();
    if (p >= end) return false;
    bool neg = false;
    if (*p == '-') { neg = true; ++p; }
    if (p >= end || *p < '0' || *p > '9') return false;
    int64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') {
      v = v * 10 + (*p - '0');
      ++p;
    }
    out = neg ? -v : v;
    return true;
  }

  bool parse_bool(bool& out) {
    skip_ws();
    if (p + 4 <= end && std::memcmp(p, "true", 4) == 0) { p += 4; out = true; return true; }
    if (p + 5 <= end && std::memcmp(p, "false", 5) == 0) { p += 5; out = false; return true; }
    return false;
  }

  bool skip_value() {
    skip_ws();
    if (p >= end) return false;
    char c = *p;
    if (c == '"') {
      std::string dummy;
      return parse_string(dummy);
    }
    if (c == '{') {
      ++p;
      skip_ws();
      if (p < end && *p == '}') { ++p; return true; }
      std::string k;
      while (p < end) {
        if (!parse_string(k)) return false;
        if (!consume(':')) return false;
        if (!skip_value()) return false;
        skip_ws();
        if (p < end && *p == ',') { ++p; continue; }
        if (p < end && *p == '}') { ++p; return true; }
        return false;
      }
      return false;
    }
    if (c == '[') {
      ++p;
      skip_ws();
      if (p < end && *p == ']') { ++p; return true; }
      while (p < end) {
        if (!skip_value()) return false;
        skip_ws();
        if (p < end && *p == ',') { ++p; continue; }
        if (p < end && *p == ']') { ++p; return true; }
        return false;
      }
      return false;
    }
    // primitive (number, true, false, null)
    while (p < end && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') {
      ++p;
    }
    return true;
  }
};

// Decode one UTF-8 codepoint at s[i], advancing i.
inline uint32_t next_utf8(std::string_view s, size_t& i) {
  uint8_t c0 = static_cast<uint8_t>(s[i++]);
  if (c0 < 0x80u) return c0;
  if ((c0 & 0xE0u) == 0xC0u && i < s.size()) {
    uint32_t cp = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i++]) & 0x3Fu);
    return cp;
  }
  if ((c0 & 0xF0u) == 0xE0u && i + 1 < s.size()) {
    uint32_t cp = ((c0 & 0x0Fu) << 12) |
                  ((static_cast<uint8_t>(s[i]) & 0x3Fu) << 6) |
                  (static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
    i += 2;
    return cp;
  }
  if ((c0 & 0xF8u) == 0xF0u && i + 2 < s.size()) {
    uint32_t cp = ((c0 & 0x07u) << 18) |
                  ((static_cast<uint8_t>(s[i]) & 0x3Fu) << 12) |
                  ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                  (static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
    i += 3;
    return cp;
  }
  return c0;
}

#include "unicode_tables.inc"

template <size_t N>
inline bool in_table(const uint32_t (&t)[N][2], uint32_t cp) {
  size_t lo = 0, hi = N;
  while (lo < hi) {
    const size_t mid = (lo + hi) / 2;
    if (cp < t[mid][0]) hi = mid;
    else if (cp > t[mid][1]) lo = mid + 1;
    else return true;
  }
  return false;
}
inline bool is_ascii_alpha(uint32_t cp) {
  return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}
inline bool is_ascii_punct(uint32_t cp) {  // == ASCII \p{P}|\p{S}
  return (cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) ||
         (cp >= 91 && cp <= 96) || (cp >= 123 && cp <= 126);
}
inline bool is_cjk_or_kana(uint32_t cp) {  // [一-龥぀-ゟ゠-ヿ]
  return (cp >= 0x4E00u && cp <= 0x9FA5u) ||
         (cp >= 0x3040u && cp <= 0x309Fu) ||
         (cp >= 0x30A0u && cp <= 0x30FFu);
}
// Unicode classes of the tokenizer.json pre_tokenizer (tables from scripts/gen_unicode_tables.py).
inline bool u_letter(uint32_t cp) { return cp < 0x80 ? is_ascii_alpha(cp) : in_table(kUniL, cp); }        // \p{L}
inline bool u_mark(uint32_t cp) { return cp >= 0x300 && in_table(kUniM, cp); }                            // \p{M}
inline bool u_letter_or_mark(uint32_t cp) { return u_letter(cp) || u_mark(cp); }
inline bool u_punct_sym(uint32_t cp) { return cp < 0x80 ? is_ascii_punct(cp) : in_table(kUniPS, cp); }    // \p{P}|\p{S}
inline bool u_numeric(uint32_t cp) { return cp < 0x80 ? (cp >= '0' && cp <= '9') : in_table(kUniNUM, cp); }  // Rust is_numeric
inline bool u_nd(uint32_t cp) { return cp < 0x80 ? (cp >= '0' && cp <= '9') : in_table(kUniND, cp); }     // \p{Nd}
inline bool u_space(uint32_t cp) { return in_table(kUniWS, cp); }                                          // \s

}  // namespace

void ErnieTokenizer::init_byte_tables() {
  std::vector<int> bs;
  for (int b = 33; b <= 126; ++b) bs.push_back(b);
  for (int b = 161; b <= 172; ++b) bs.push_back(b);
  for (int b = 174; b <= 255; ++b) bs.push_back(b);
  std::vector<int> cs = bs;
  bool present[256] = {};
  for (int b : bs) present[b] = true;
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    if (!present[b]) {
      bs.push_back(b);
      cs.push_back(256 + n);
      ++n;
    }
  }
  unicode_to_byte_.clear();
  for (size_t i = 0; i < bs.size(); ++i) {
    std::string u;
    JsonCursor::append_utf8(u, static_cast<uint32_t>(cs[i]));
    byte_to_unicode_[bs[i]] = u;
    unicode_to_byte_[static_cast<uint32_t>(cs[i])] = static_cast<uint8_t>(bs[i]);
  }
}

bool ErnieTokenizer::load(const std::string& path) {
  init_byte_tables();
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    std::fprintf(stderr, "ErnieTokenizer: failed to open %s\n", path.c_str());
    return false;
  }
  size_t sz = static_cast<size_t>(ifs.tellg());
  ifs.seekg(0);
  std::string raw(sz, '\0');
  if (!ifs.read(raw.data(), static_cast<std::streamsize>(sz))) return false;

  JsonCursor cur{raw.data(), raw.data() + raw.size()};
  if (!cur.consume('{')) return false;

  std::vector<std::pair<std::string, int32_t>> vocab_entries;
  std::vector<std::pair<std::string, std::string>> merges_raw;
  struct AddedRec { int32_t id; std::string content; bool special; };
  std::vector<AddedRec> added_recs;

  std::string key;
  while (cur.p < cur.end) {
    cur.skip_ws();
    if (cur.p < cur.end && *cur.p == '}') { ++cur.p; break; }
    if (!cur.parse_string(key)) return false;
    if (!cur.consume(':')) return false;

    if (key == "added_tokens") {
      if (!cur.consume('[')) return false;
      cur.skip_ws();
      if (cur.p < cur.end && *cur.p == ']') { ++cur.p; }
      else {
        while (cur.p < cur.end) {
          if (!cur.consume('{')) return false;
          AddedRec rec{-1, {}, false};
          std::string ak;
          while (cur.p < cur.end) {
            cur.skip_ws();
            if (*cur.p == '}') { ++cur.p; break; }
            if (!cur.parse_string(ak)) return false;
            if (!cur.consume(':')) return false;
            if (ak == "id") { int64_t v = 0; if (!cur.parse_int(v)) return false; rec.id = static_cast<int32_t>(v); }
            else if (ak == "content") { if (!cur.parse_string(rec.content)) return false; }
            else if (ak == "special") { if (!cur.parse_bool(rec.special)) return false; }
            else { if (!cur.skip_value()) return false; }
            cur.consume(',');
          }
          if (rec.id >= 0 && !rec.content.empty()) added_recs.push_back(std::move(rec));
          cur.skip_ws();
          if (cur.p < cur.end && *cur.p == ',') { ++cur.p; continue; }
          if (cur.p < cur.end && *cur.p == ']') { ++cur.p; break; }
          return false;
        }
      }
    } else if (key == "model") {
      if (!cur.consume('{')) return false;
      std::string mk;
      while (cur.p < cur.end) {
        cur.skip_ws();
        if (*cur.p == '}') { ++cur.p; break; }
        if (!cur.parse_string(mk)) return false;
        if (!cur.consume(':')) return false;
        if (mk == "vocab") {
          if (!cur.consume('{')) return false;
          vocab_entries.reserve(210000);
          std::string tok;
          int64_t id = 0;
          while (cur.p < cur.end) {
            cur.skip_ws();
            if (*cur.p == '}') { ++cur.p; break; }
            if (!cur.parse_string(tok)) return false;
            if (!cur.consume(':')) return false;
            if (!cur.parse_int(id)) return false;
            vocab_entries.emplace_back(std::move(tok), static_cast<int32_t>(id));
            cur.consume(',');
          }
        } else if (mk == "merges") {
          if (!cur.consume('[')) return false;
          merges_raw.reserve(205000);
          std::string m0, m1;
          while (cur.p < cur.end) {
            cur.skip_ws();
            if (*cur.p == ']') { ++cur.p; break; }
            if (*cur.p == '[') {
              // Modern tokenizers format: ["a", "b"]
              ++cur.p;
              if (!cur.parse_string(m0)) return false;
              if (!cur.consume(',')) return false;
              if (!cur.parse_string(m1)) return false;
              if (!cur.consume(']')) return false;
              merges_raw.emplace_back(std::move(m0), std::move(m1));
            } else {
              // Classic format: "a b"
              if (!cur.parse_string(m0)) return false;
              size_t sp = m0.find(' ');
              if (sp != std::string::npos) {
                merges_raw.emplace_back(m0.substr(0, sp), m0.substr(sp + 1));
              }
            }
            cur.consume(',');
          }
        } else {
          if (!cur.skip_value()) return false;
        }
        cur.consume(',');
      }
    } else {
      if (!cur.skip_value()) return false;
    }
    cur.consume(',');
  }

  int32_t max_id = 0;
  for (const auto& kv : vocab_entries) max_id = std::max(max_id, kv.second);
  for (const auto& r : added_recs) max_id = std::max(max_id, r.id);

  id_to_token_.assign(static_cast<size_t>(max_id) + 1, {});
  id_is_special_.assign(static_cast<size_t>(max_id) + 1, 0);
  token_to_id_.clear();
  token_to_id_.reserve(vocab_entries.size() + added_recs.size() + 64);

  for (auto& kv : vocab_entries) {
    id_to_token_[kv.second] = kv.first;
    token_to_id_.emplace(std::move(kv.first), kv.second);
  }
  added_tokens_.clear();
  added_sorted_.clear();
  for (const auto& r : added_recs) {
    id_to_token_[r.id] = r.content;
    id_is_special_[r.id] = r.special ? 1 : 0;
    token_to_id_[r.content] = r.id;
    added_tokens_[r.content] = r.id;
    added_sorted_.emplace_back(r.content, r.id);
  }
  std::sort(added_sorted_.begin(), added_sorted_.end(),
            [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

  merge_ranks_.clear();
  merge_ranks_.reserve(merges_raw.size() * 2);
  for (uint32_t r = 0; r < merges_raw.size(); ++r) {
    auto it0 = token_to_id_.find(merges_raw[r].first);
    auto it1 = token_to_id_.find(merges_raw[r].second);
    if (it0 != token_to_id_.end() && it1 != token_to_id_.end()) {
      uint64_t k = (static_cast<uint64_t>(static_cast<uint32_t>(it0->second)) << 32) |
                   static_cast<uint32_t>(it1->second);
      merge_ranks_.emplace(k, r);
    }
  }

  pad_id_ = token_to_id("<|ERNIE_PAD|>");
  bos_id_ = token_to_id("<|ERNIE_BEGIN|>");
  im_start_id_ = token_to_id("<|ernie:im_start|>");
  im_end_id_ = token_to_id("<|ernie:im_end|>");
  eos_id_ = (im_end_id_ >= 0) ? im_end_id_ : 2;
  think_start_id_ = token_to_id("<ernie:think>");
  think_end_id_ = token_to_id("</ernie:think>");
  tool_call_id_ = token_to_id("<ernie:tool_call>");
  tool_call_end_id_ = token_to_id("</ernie:tool_call>");
  return !id_to_token_.empty();
}

int32_t ErnieTokenizer::token_to_id(std::string_view tok) const {
  auto it = token_to_id_.find(std::string(tok));
  return it == token_to_id_.end() ? -1 : it->second;
}

// Faithful port of the tokenizer.json pre_tokenizer Sequence (HF tokenizers semantics; every stage
// splits the pieces produced by the previous stage, and unmatched spans stay whole):
//   1) Digits(individual_digits=false): isolate contiguous char::is_numeric runs (Nd|Nl|No)
//   2) \p{Nd}{1,510}(?=(?>\p{Nd}{510})*(?:\P{Nd}|$))|\G\p{Nd}{510}   -> remainder chunk first, then 510s
//   3) \A\p{Nd}{1,2}(?=\p{Nd}{3}+\z)  4) \A\p{Nd}{3}|\G\p{Nd}{3}     -> right-aligned 3-digit groups
//   5) [一-龥぀-ゟ゠-ヿ]+ isolated
//   6) [ASCII punct][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ | ' '?[\p{P}\p{S}]+[\r\n]* |
//      \s*[\r\n]+ | \s+(?!\S) | \s+
void ErnieTokenizer::pretokenize(std::string_view text, std::vector<std::string>& out) const {
  constexpr size_t npos = std::string::npos;

  // Stage 6 on one piece.
  auto split_main = [&](std::string_view chunk) {
    const size_t n = chunk.size();
    auto run_end = [&](size_t p, bool (*pred)(uint32_t)) {
      while (p < n) {
        size_t k = p;
        if (!pred(next_utf8(chunk, k))) break;
        p = k;
      }
      return p;
    };
    size_t i = 0, gap = npos;
    while (i < n) {
      size_t j = i;
      const uint32_t cp0 = next_utf8(chunk, j);
      size_t end = npos;
      // Alt 1: [ASCII punct][A-Za-z]+
      if (is_ascii_punct(cp0) && j < n) {
        size_t j2 = j;
        if (is_ascii_alpha(next_utf8(chunk, j2))) end = run_end(j2, is_ascii_alpha);
      }
      // Alt 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
      if (end == npos) {
        if (cp0 != '\r' && cp0 != '\n' && !u_letter(cp0) && !u_punct_sym(cp0) && j < n) {
          size_t j2 = j;
          if (u_letter_or_mark(next_utf8(chunk, j2))) end = run_end(j2, u_letter_or_mark);
        }
        if (end == npos && u_letter_or_mark(cp0)) end = run_end(j, u_letter_or_mark);
      }
      // Alt 3: ' '?[\p{P}\p{S}]+[\r\n]*
      if (end == npos) {
        size_t p = npos;
        if (u_punct_sym(cp0)) {
          p = j;
        } else if (cp0 == ' ' && j < n) {
          size_t j2 = j;
          if (u_punct_sym(next_utf8(chunk, j2))) p = j2;
        }
        if (p != npos) {
          p = run_end(p, u_punct_sym);
          while (p < n && (chunk[p] == '\r' || chunk[p] == '\n')) ++p;
          end = p;
        }
      }
      // Alt 4/5/6: \s*[\r\n]+ | \s+(?!\S) | \s+
      if (end == npos && u_space(cp0)) {
        size_t k = j, last_start = i, last_nl = npos, ncp = 1;
        if (cp0 == '\r' || cp0 == '\n') last_nl = j;
        while (k < n) {
          size_t k2 = k;
          const uint32_t c = next_utf8(chunk, k2);
          if (!u_space(c)) break;
          last_start = k;
          if (c == '\r' || c == '\n') last_nl = k2;
          k = k2;
          ++ncp;
        }
        if (last_nl != npos) end = last_nl;                 // \s*[\r\n]+ (ends after the last newline)
        else if (k < n && ncp > 1) end = last_start;        // \s+(?!\S): leave one space for the next token
        else end = k;                                       // run reaches the piece end, or a single \s
      }
      if (end == npos) {  // no alternative matches here: part of an unmatched span
        if (gap == npos) gap = i;
        i = j;
        continue;
      }
      if (gap != npos) { out.emplace_back(chunk.substr(gap, i - gap)); gap = npos; }
      out.emplace_back(chunk.substr(i, end - i));
      i = end;
    }
    if (gap != npos) out.emplace_back(chunk.substr(gap));
  };

  // Stage 5 then 6 on one piece.
  auto split_cjk = [&](std::string_view piece) {
    size_t i = 0, n = piece.size(), s = 0;
    while (i < n) {
      size_t j = i;
      if (!is_cjk_or_kana(next_utf8(piece, j))) { i = j; continue; }
      if (i > s) split_main(piece.substr(s, i - s));
      size_t e = j;
      while (e < n) {
        size_t k = e;
        if (!is_cjk_or_kana(next_utf8(piece, k))) break;
        e = k;
      }
      split_main(piece.substr(i, e - i));
      s = i = e;
    }
    if (s < n) split_main(piece.substr(s));
  };

  // Stages 2-4 on one numeric run: \p{Nd} sub-runs are chunked/grouped, other numerics stay whole.
  auto split_numeric = [&](std::string_view run) {
    size_t i = 0, n = run.size();
    std::vector<size_t> offs;
    while (i < n) {
      size_t j = i;
      const bool nd = u_nd(next_utf8(run, j));
      size_t e = j;
      offs.assign(1, i);
      while (e < n) {
        size_t k = e;
        if (u_nd(next_utf8(run, k)) != nd) break;
        offs.push_back(e);
        e = k;
      }
      if (!nd) {
        split_cjk(run.substr(i, e - i));
      } else {
        offs.push_back(e);  // offs[c] = byte offset of codepoint c, offs.back() = end
        const size_t L = offs.size() - 1;
        size_t c = 0;
        size_t first = L % 510;
        while (c < L) {
          const size_t chunk = (c == 0 && first) ? first : 510;
          const size_t ce = c + chunk;
          size_t g = c + chunk % 3;
          if (g > c) out.emplace_back(run.substr(offs[c], offs[g] - offs[c]));
          for (; g < ce; g += 3) out.emplace_back(run.substr(offs[g], offs[g + 3] - offs[g]));
          c = ce;
        }
      }
      i = e;
    }
  };

  // Stage 1: numeric runs vs everything else.
  size_t i = 0, n = text.size();
  while (i < n) {
    size_t j = i;
    const bool num = u_numeric(next_utf8(text, j));
    size_t e = j;
    while (e < n) {
      size_t k = e;
      if (u_numeric(next_utf8(text, k)) != num) break;
      e = k;
    }
    if (num) split_numeric(text.substr(i, e - i));
    else split_cjk(text.substr(i, e - i));
    i = e;
  }
}

void ErnieTokenizer::bpe_encode_piece(std::string_view utf8_piece, std::vector<int32_t>& out) const {
  if (utf8_piece.empty()) return;
  // Convert bytes to ByteLevel unicode tokens
  std::vector<int32_t> syms;
  syms.reserve(utf8_piece.size());
  for (unsigned char b : utf8_piece) {
    auto it = token_to_id_.find(byte_to_unicode_[b]);
    if (it != token_to_id_.end()) syms.push_back(it->second);
  }
  if (syms.size() <= 1) {
    for (int32_t id : syms) out.push_back(id);
    return;
  }

  // Standard BPE greedy lowest-rank merge loop (piece lengths are short, typically <= 32 bytes)
  while (syms.size() >= 2) {
    uint32_t best_rank = std::numeric_limits<uint32_t>::max();
    size_t best_idx = std::string::npos;
    for (size_t i = 0; i + 1 < syms.size(); ++i) {
      uint64_t k = (static_cast<uint64_t>(static_cast<uint32_t>(syms[i])) << 32) |
                   static_cast<uint32_t>(syms[i + 1]);
      auto it = merge_ranks_.find(k);
      if (it != merge_ranks_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_idx = i;
      }
    }
    if (best_idx == std::string::npos) break;

    std::string merged = id_to_token_[syms[best_idx]] + id_to_token_[syms[best_idx + 1]];
    auto mit = token_to_id_.find(merged);
    if (mit == token_to_id_.end()) break;
    int32_t new_id = mit->second;
    int32_t a = syms[best_idx], b = syms[best_idx + 1];
    std::vector<int32_t> next;
    next.reserve(syms.size());
    for (size_t i = 0; i < syms.size(); ) {
      if (i + 1 < syms.size() && syms[i] == a && syms[i + 1] == b) {
        next.push_back(new_id);
        i += 2;
      } else {
        next.push_back(syms[i]);
        ++i;
      }
    }
    syms.swap(next);
  }

  for (int32_t id : syms) out.push_back(id);
}

std::vector<int32_t> ErnieTokenizer::encode_text(std::string_view text) const {
  std::vector<std::string> pieces;
  pretokenize(text, pieces);
  std::vector<int32_t> ids;
  ids.reserve(text.size() / 2 + 8);
  for (const auto& p : pieces) bpe_encode_piece(p, ids);
  return ids;
}

std::vector<int32_t> ErnieTokenizer::encode(std::string_view text) const {
  std::vector<int32_t> ids;
  size_t pos = 0, run_start = 0;
  while (pos < text.size()) {
    // Fast-path: ERNIE added tokens start with '<' or '[' or similar
    int32_t matched_id = -1;
    size_t matched_len = 0;
    if (text[pos] == '<') {
      for (const auto& kv : added_sorted_) {
        if (pos + kv.first.size() <= text.size() &&
            text.compare(pos, kv.first.size(), kv.first) == 0) {
          matched_id = kv.second;
          matched_len = kv.first.size();
          break;
        }
      }
    }
    if (matched_id >= 0) {
      if (pos > run_start) {
        auto sub = encode_text(text.substr(run_start, pos - run_start));
        ids.insert(ids.end(), sub.begin(), sub.end());
      }
      ids.push_back(matched_id);
      pos += matched_len;
      run_start = pos;
    } else {
      ++pos;
    }
  }
  if (run_start < text.size()) {
    auto sub = encode_text(text.substr(run_start));
    ids.insert(ids.end(), sub.begin(), sub.end());
  }
  return ids;
}

std::vector<int32_t> ErnieTokenizer::encode_chat(const std::vector<ChatMessage>& messages,
                                                 const ChatRenderOptions& opts) const {
  // Matches official ERNIE-5.5 encoding_ernie.py render_chat() segment-for-segment:
  //   1. Starts with <|ERNIE_MASK|><|ernie:im_start|>system\n (NO <|ERNIE_BEGIN|>)
  //   2. Leading system message wrapped in <ernie:system_setting>...</ernie:system_setting>
  //   3. Always emits <ernie:global_setting> (with reasoning_effort=<effort> when thinking enabled)
  //   4. Non-system messages follow; adjacent segments with same allow_special are compacted.
  struct Seg {
    std::string text;
    bool allow_special;
  };
  std::vector<Seg> segs;
  auto push_seg = [&](std::string s, bool allow_special) {
    if (s.empty()) return;
    if (!segs.empty() && segs.back().allow_special == allow_special) {
      segs.back().text += s;
    } else {
      segs.push_back(Seg{std::move(s), allow_special});
    }
  };
  auto emit_ctrl = [&](std::string s) { push_seg(std::move(s), true); };
  auto emit_txt  = [&](std::string s) { push_seg(std::move(s), false); };

  emit_ctrl("<|ERNIE_MASK|><|ernie:im_start|>system\n");
  bool has_leading_sys = (!messages.empty() && messages[0].role == "system");
  if (has_leading_sys) {
    emit_ctrl("<ernie:system_setting>");
    emit_ctrl("\n");
    emit_txt(messages[0].content);
    emit_ctrl("\n</ernie:system_setting>\n");
  }
  emit_ctrl("<ernie:global_setting>");
  if (opts.enable_thinking) {
    std::string eff = opts.reasoning_effort.empty() ? "high" : opts.reasoning_effort;
    emit_ctrl("\nreasoning_effort=");
    emit_txt(eff);
  }
  if (opts.has_tools && opts.parallel_tool_calls) emit_ctrl("\nparallel_tool_calls=True");
  emit_ctrl("\n</ernie:global_setting>");
  if (opts.has_tools) {
    emit_ctrl("\n<ernie:tool_list>\n[");
    emit_txt(opts.tool_list);
    emit_ctrl("]\n</ernie:tool_list>");
  }
  emit_ctrl("<|ernie:im_end|>\n");

  std::vector<Seg> msg_segs;
  auto push_mseg = [&](std::string s, bool allow_special) {
    if (s.empty()) return;
    if (!msg_segs.empty() && msg_segs.back().allow_special == allow_special) {
      msg_segs.back().text += s;
    } else {
      msg_segs.push_back(Seg{std::move(s), allow_special});
    }
  };
  for (size_t i = 0; i < messages.size(); ++i) {
    const auto& m = messages[i];
    if (m.role == "system" && i == 0) continue;
    if (m.role == "assistant") {
      push_mseg("<|ernie:im_start|>assistant\n", true);
      bool has_reason = false;
      if (opts.enable_thinking) {
        for (unsigned char c : m.reasoning_content) {
          if (c > ' ') { has_reason = true; break; }
        }
      }
      // Reference template (encoding_ernie.render_chat, as served by vLLM-HTR) always emits the
      // think pair; that is the default. Opt-in HTR_HIST_THINK=omit drops it on history turns that
      // carry no reasoning: ERNIE-5.5 imitates history think blocks, and a run of empty pairs
      // collapses its own reasoning to zero for the rest of the session (measured, 2026-12).
      // Off by default because it deviates from the reference prompt; see the Obsidian note
      // "ERNIE-5.5 HTR Loom Serve - Reasoning Policy Options".
      static const bool omit_empty_think = [] {
        const char* e = std::getenv("HTR_HIST_THINK");
        return e && std::string(e) == "omit";  // default: reference template
      }();
      const bool emit_think_pair = !omit_empty_think || has_reason;
      if (emit_think_pair) push_mseg("<ernie:think>", true);
      if (has_reason) push_mseg(m.reasoning_content, false);
      if (emit_think_pair) push_mseg("</ernie:think>", true);
      push_mseg(m.content, false);
      if (!m.tool_calls.empty()) {
        push_mseg("<ernie:tool_call>\n", true);
        for (const auto& call : m.tool_calls) {
          push_mseg("<invoke name=\"", true);
          push_mseg(call.name, false);
          push_mseg("\">", true);
          JsonValue args;
          if (!json_parse(call.arguments_json, args, nullptr) || !args.is_object()) {
            args = JsonValue{};
            args.type = JsonValue::Type::Object;
          }
          std::vector<const std::pair<std::string, JsonValue>*> items;
          for (const auto& kv : args.obj) items.push_back(&kv);
          std::stable_sort(items.begin(), items.end(), [](const auto* x, const auto* y) { return x->first < y->first; });
          for (const auto* kv : items) {
            push_mseg("<parameter name=\"", true);
            push_mseg(kv->first, false);
            push_mseg("\">", true);
            push_mseg(kv->second.is_string() ? kv->second.s : json_dump(kv->second, true), false);
            push_mseg("</parameter>", true);
          }
          push_mseg("</invoke>\n", true);
        }
        push_mseg("</ernie:tool_call>", true);
      }
      push_mseg("<|ernie:im_end|>\n", true);
    } else if (m.role == "tool") {
      if (i == 0 || messages[i - 1].role != "tool") {
        push_mseg("<|ernie:im_start|>tool", true);
      }
      push_mseg("\n<ernie:tool_output>", true);
      push_mseg(m.content, false);
      push_mseg("</ernie:tool_output>", true);
      if (i + 1 == messages.size() || messages[i + 1].role != "tool") {
        push_mseg("<|ernie:im_end|>\n", true);
      }
    } else {
      push_mseg("<|ernie:im_start|>" + m.role + "\n", true);
      push_mseg(m.content, false);
      push_mseg("<|ernie:im_end|>\n", true);
    }
  }
  // Match _strip_newlines(self.messages(messages)): strip leading/trailing '\n' on msg_segs
  while (!msg_segs.empty()) {
    auto& s = msg_segs.front().text;
    size_t k = 0;
    while (k < s.size() && s[k] == '\n') ++k;
    if (k == s.size()) { msg_segs.erase(msg_segs.begin()); }
    else { if (k > 0) s.erase(0, k); break; }
  }
  while (!msg_segs.empty()) {
    auto& s = msg_segs.back().text;
    while (!s.empty() && s.back() == '\n') s.pop_back();
    if (s.empty()) msg_segs.pop_back();
    else break;
  }
  for (auto& ms : msg_segs) push_seg(std::move(ms.text), ms.allow_special);

  if (opts.add_generation_prompt) {
    emit_ctrl("\n<|ernie:im_start|>assistant\n");
    if (opts.enable_thinking) {
      emit_ctrl("<ernie:think>");
    } else {
      emit_ctrl("<ernie:think></ernie:think>");
    }
  }

  // Same as the reference encoder: ordinary text (including control-segment text that is not an added
  // token) is buffered across segment boundaries and BPE-encoded as one run; an added token ends the run.
  std::vector<int32_t> ids;
  std::string buf;
  auto flush = [&]() {
    if (buf.empty()) return;
    auto sub = encode_text(buf);
    ids.insert(ids.end(), sub.begin(), sub.end());
    buf.clear();
  };
  for (const auto& seg : segs) {
    if (!seg.allow_special) {
      buf += seg.text;
      continue;
    }
    const std::string& text = seg.text;
    size_t pos = 0;
    while (pos < text.size()) {
      int32_t matched_id = -1;
      size_t matched_len = 0;
      if (text[pos] == '<') {
        for (const auto& kv : added_sorted_) {
          if (pos + kv.first.size() <= text.size() && text.compare(pos, kv.first.size(), kv.first) == 0) {
            matched_id = kv.second;
            matched_len = kv.first.size();
            break;
          }
        }
      }
      if (matched_id >= 0) {
        flush();
        ids.push_back(matched_id);
        pos += matched_len;
      } else {
        buf.push_back(text[pos++]);
      }
    }
  }
  flush();
  return ids;
}

std::string ErnieTokenizer::decode_token(int32_t id, bool skip_special) const {
  if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return {};
  if (skip_special && id_is_special_[id]) return {};
  const std::string& tok = id_to_token_[id];
  if (added_tokens_.count(tok)) return tok;
  std::string out;
  out.reserve(tok.size());
  size_t i = 0;
  while (i < tok.size()) {
    uint32_t cp = next_utf8(tok, i);
    auto it = unicode_to_byte_.find(cp);
    if (it != unicode_to_byte_.end()) out.push_back(static_cast<char>(it->second));
  }
  return out;
}

std::string ErnieTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
  std::string out;
  out.reserve(ids.size() * 4);
  for (int32_t id : ids) out += decode_token(id, skip_special);
  return out;
}

}  // namespace htr
