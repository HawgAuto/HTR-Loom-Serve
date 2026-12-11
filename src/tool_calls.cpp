#include "tool_calls.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

namespace htr {

// ----------------------------------------------------------------------------------------------
// JsonValue
// ----------------------------------------------------------------------------------------------

const JsonValue* JsonValue::get(std::string_view key) const {
  if (type != Type::Object) return nullptr;
  for (const auto& kv : obj)
    if (kv.first == key) return &kv.second;
  return nullptr;
}

namespace {

void append_utf8(std::string& out, uint32_t cp) {
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

struct Parser {
  const char* p;
  const char* e;
  std::string err;

  bool fail(const char* m) {
    if (err.empty()) err = m;
    return false;
  }
  void ws() {
    while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
  }
  bool hex4(uint32_t& v) {
    if (e - p < 4) return false;
    v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = p[i];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
      else return false;
    }
    p += 4;
    return true;
  }
  bool str(std::string& out) {
    if (p >= e || *p != '"') return fail("expected string");
    ++p;
    out.clear();
    while (p < e) {
      char c = *p++;
      if (c == '"') return true;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (p >= e) return fail("bad escape");
      char x = *p++;
      switch (x) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          uint32_t cp = 0;
          if (!hex4(cp)) return fail("bad \\u escape");
          if (cp >= 0xD800 && cp < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
            const char* save = p;
            p += 2;
            uint32_t lo = 0;
            if (hex4(lo) && lo >= 0xDC00 && lo < 0xE000) {
              cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            } else {
              p = save;
            }
          }
          append_utf8(out, cp);
          break;
        }
        default: return fail("bad escape");
      }
    }
    return fail("unterminated string");
  }
  bool value(JsonValue& v, int depth) {
    if (depth > 128) return fail("nesting too deep");
    ws();
    if (p >= e) return fail("unexpected end");
    char c = *p;
    if (c == '{') {
      ++p;
      v.type = JsonValue::Type::Object;
      ws();
      if (p < e && *p == '}') { ++p; return true; }
      while (true) {
        ws();
        std::string key;
        if (!str(key)) return false;
        ws();
        if (p >= e || *p != ':') return fail("expected ':'");
        ++p;
        JsonValue child;
        if (!value(child, depth + 1)) return false;
        bool replaced = false;
        for (auto& kv : v.obj) {
          if (kv.first == key) { kv.second = std::move(child); replaced = true; break; }
        }
        if (!replaced) v.obj.emplace_back(std::move(key), std::move(child));
        ws();
        if (p < e && *p == ',') { ++p; continue; }
        if (p < e && *p == '}') { ++p; return true; }
        return fail("expected ',' or '}'");
      }
    }
    if (c == '[') {
      ++p;
      v.type = JsonValue::Type::Array;
      ws();
      if (p < e && *p == ']') { ++p; return true; }
      while (true) {
        JsonValue child;
        if (!value(child, depth + 1)) return false;
        v.arr.push_back(std::move(child));
        ws();
        if (p < e && *p == ',') { ++p; continue; }
        if (p < e && *p == ']') { ++p; return true; }
        return fail("expected ',' or ']'");
      }
    }
    if (c == '"') {
      v.type = JsonValue::Type::String;
      return str(v.s);
    }
    auto lit = [&](const char* w) {
      size_t n = std::strlen(w);
      if (static_cast<size_t>(e - p) >= n && std::memcmp(p, w, n) == 0) { p += n; return true; }
      return false;
    };
    if (lit("true")) { v.type = JsonValue::Type::Bool; v.b = true; return true; }
    if (lit("false")) { v.type = JsonValue::Type::Bool; v.b = false; return true; }
    if (lit("null")) { v.type = JsonValue::Type::Null; return true; }
    if (c == '-' || (c >= '0' && c <= '9')) {
      const char* s = p;
      if (*p == '-') ++p;
      while (p < e && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' || *p == 'E' || *p == '+' || *p == '-')) ++p;
      v.type = JsonValue::Type::Number;
      v.s.assign(s, p);
      if (v.s == "-") return fail("bad number");
      return true;
    }
    return fail("unexpected character");
  }
};

void dump_str(const std::string& s, std::string& out) {
  out.push_back('"');
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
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
  out.push_back('"');
}

// Python repr(float) formatting.
std::string py_float_repr(double d) {
  if (d == 0.0) return std::signbit(d) ? "-0.0" : "0.0";
  if (std::isnan(d)) return "NaN";
  if (std::isinf(d)) return d < 0 ? "-Infinity" : "Infinity";
  char buf[64];
  auto r = std::to_chars(buf, buf + sizeof(buf), d, std::chars_format::scientific);
  std::string sci(buf, r.ptr);
  bool neg = false;
  size_t i = 0;
  if (sci[0] == '-') { neg = true; i = 1; }
  size_t epos = sci.find('e');
  std::string mant = sci.substr(i, epos - i);
  int exp10 = std::atoi(sci.c_str() + epos + 1);
  std::string digits;
  for (char c : mant)
    if (c != '.') digits.push_back(c);
  const int nd = static_cast<int>(digits.size());
  const int decpt = exp10 + 1;
  std::string out;
  if (decpt > 16 || decpt < -3) {
    out += digits.substr(0, 1);
    if (nd > 1) out += "." + digits.substr(1);
    char eb[16];
    std::snprintf(eb, sizeof(eb), "e%c%02d", exp10 < 0 ? '-' : '+', std::abs(exp10));
    out += eb;
  } else if (decpt <= 0) {
    out = "0." + std::string(static_cast<size_t>(-decpt), '0') + digits;
  } else if (decpt >= nd) {
    out = digits + std::string(static_cast<size_t>(decpt - nd), '0') + ".0";
  } else {
    out = digits.substr(0, static_cast<size_t>(decpt)) + "." + digits.substr(static_cast<size_t>(decpt));
  }
  return neg ? "-" + out : out;
}

void dump_value(const JsonValue& v, bool sort_keys, std::string& out) {
  switch (v.type) {
    case JsonValue::Type::Null: out += "null"; break;
    case JsonValue::Type::Bool: out += v.b ? "true" : "false"; break;
    case JsonValue::Type::Number: {
      const bool is_int = v.s.find_first_of(".eE") == std::string::npos;
      if (is_int) {
        out += (v.s == "-0") ? "0" : v.s;
      } else {
        out += py_float_repr(std::strtod(v.s.c_str(), nullptr));
      }
      break;
    }
    case JsonValue::Type::String: dump_str(v.s, out); break;
    case JsonValue::Type::Array: {
      out.push_back('[');
      for (size_t i = 0; i < v.arr.size(); ++i) {
        if (i) out += ", ";
        dump_value(v.arr[i], sort_keys, out);
      }
      out.push_back(']');
      break;
    }
    case JsonValue::Type::Object: {
      std::vector<const std::pair<std::string, JsonValue>*> items;
      items.reserve(v.obj.size());
      for (const auto& kv : v.obj) items.push_back(&kv);
      if (sort_keys)
        std::stable_sort(items.begin(), items.end(), [](const auto* a, const auto* b) { return a->first < b->first; });
      out.push_back('{');
      for (size_t i = 0; i < items.size(); ++i) {
        if (i) out += ", ";
        dump_str(items[i]->first, out);
        out += ": ";
        dump_value(items[i]->second, sort_keys, out);
      }
      out.push_back('}');
      break;
    }
  }
}

}  // namespace

bool json_parse(std::string_view text, JsonValue& out, std::string* err) {
  Parser ps{text.data(), text.data() + text.size(), {}};
  out = JsonValue{};
  bool ok = ps.value(out, 0);
  if (ok) {
    ps.ws();
    if (ps.p != ps.e) { ps.fail("trailing characters"); ok = false; }
  }
  if (!ok && err) *err = ps.err;
  return ok;
}

std::string json_dump(const JsonValue& v, bool sort_keys) {
  std::string out;
  dump_value(v, sort_keys, out);
  return out;
}

// ----------------------------------------------------------------------------------------------
// Chat request parsing
// ----------------------------------------------------------------------------------------------

namespace {

std::string text_of(const JsonValue* c) {
  if (!c) return {};
  if (c->type == JsonValue::Type::String) return c->s;
  std::string out;
  if (c->type == JsonValue::Type::Array) {
    for (const auto& blk : c->arr) {
      if (!blk.is_object()) continue;
      const JsonValue* t = blk.get("type");
      if (!t || !t->is_string() || t->s != "text") continue;  // non-text blocks are omitted (as in the reference)
      const JsonValue* tx = blk.get("text");
      if (tx && tx->is_string()) out += tx->s;
    }
  }
  return out;
}

}  // namespace

bool parse_chat_request(const JsonValue& req, ParsedChatRequest& out, std::string& err) {
  const JsonValue* msgs = req.get("messages");
  if (!msgs || !msgs->is_array() || msgs->arr.empty()) {
    err = "messages must be a non-empty array";
    return false;
  }
  for (size_t mi = 0; mi < msgs->arr.size(); ++mi) {
    const JsonValue& mv = msgs->arr[mi];
    if (!mv.is_object()) {
      err = "messages[" + std::to_string(mi) + "] must be an object";
      return false;
    }
    ChatMessage m;
    const JsonValue* role = mv.get("role");
    if (!role || !role->is_string() ||
        (role->s != "system" && role->s != "user" && role->s != "assistant" && role->s != "tool")) {
      err = "unsupported role at messages[" + std::to_string(mi) + "]";
      return false;
    }
    m.role = role->s;
    m.content = text_of(mv.get("content"));
    const JsonValue* th = mv.get("thoughts");
    const JsonValue* rc = mv.get("reasoning_content");
    if (th && th->is_string()) m.reasoning_content = th->s;
    else if (rc && rc->is_string()) m.reasoning_content = rc->s;
    const JsonValue* tcs = mv.get("tool_calls");
    if (tcs && tcs->is_array()) {
      for (const auto& tc : tcs->arr) {
        if (!tc.is_object()) {
          err = "tool_calls entries must be objects";
          return false;
        }
        const JsonValue* fn = tc.get("function");
        const JsonValue& f = (fn && fn->is_object()) ? *fn : tc;
        const JsonValue* name = f.get("name");
        if (!name || !name->is_string() || name->s.empty()) {
          err = "tool call is missing a function name";
          return false;
        }
        ToolCallSpec spec;
        spec.name = name->s;
        const JsonValue* args = f.get("arguments");
        if (!args || args->type == JsonValue::Type::Null) {
          spec.arguments_json = "{}";
        } else if (args->is_string()) {
          JsonValue parsed;
          std::string perr;
          if (args->s.empty()) {
            spec.arguments_json = "{}";
          } else if (!json_parse(args->s, parsed, &perr) || !parsed.is_object()) {
            err = "tool call arguments must be a JSON object or its JSON string (" + name->s + ")";
            return false;
          } else {
            spec.arguments_json = json_dump(parsed, false);
          }
        } else if (args->is_object()) {
          spec.arguments_json = json_dump(*args, false);
        } else {
          err = "tool call arguments must be a JSON object or its JSON string (" + name->s + ")";
          return false;
        }
        m.tool_calls.push_back(std::move(spec));
      }
    }
    out.messages.push_back(std::move(m));
  }

  const JsonValue* tools = req.get("tools");
  if (tools && !tools->is_array()) {
    err = "tools must be an array of tool schema objects";
    return false;
  }
  if (tools) {
    for (const auto& t : tools->arr) {
      if (!t.is_object()) {
        err = "tools must be an array of tool schema objects";
        return false;
      }
      if (!out.ropts.tool_list.empty()) out.ropts.tool_list += ", ";
      out.ropts.tool_list += json_dump(t, true);
      out.tools.push_back(t);
    }
    out.ropts.has_tools = !tools->arr.empty();
  }

  const JsonValue* ptc = req.get("parallel_tool_calls");
  if (ptc && ptc->type == JsonValue::Type::Bool && !ptc->b) out.ropts.parallel_tool_calls = false;

  // thinking / reasoning effort: top-level reasoning_effort, or chat_template_kwargs.{enable_thinking,reasoning_effort}
  const JsonValue* effort = req.get("reasoning_effort");
  const JsonValue* ctk = req.get("chat_template_kwargs");
  if (ctk && ctk->is_object()) {
    const JsonValue* et = ctk->get("enable_thinking");
    if (et && et->type == JsonValue::Type::Bool) out.ropts.enable_thinking = et->b;
    const JsonValue* ce = ctk->get("reasoning_effort");
    if (ce && ce->is_string()) effort = ce;
  }
  if (effort && effort->is_string()) {
    if (effort->s == "none") {
      out.ropts.enable_thinking = false;
    } else if (effort->s == "low" || effort->s == "medium" || effort->s == "high") {
      out.ropts.reasoning_effort = effort->s;
    } else {
      err = "reasoning_effort must be one of low, medium, high (or none to disable thinking), got '" + effort->s + "'";
      return false;
    }
  }
  return true;
}

// ----------------------------------------------------------------------------------------------
// Tool-call block parsing
// ----------------------------------------------------------------------------------------------

namespace {

bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

std::string new_call_id() {
  static thread_local std::mt19937_64 rng{std::random_device{}()};
  static const char* hexd = "0123456789abcdef";
  std::string id = "call_";
  for (int i = 0; i < 32; ++i) id.push_back(hexd[rng() & 15]);
  return id;
}

bool type_name_ok(const JsonValue& v, const std::string& t) {
  using T = JsonValue::Type;
  if (t == "string") return v.type == T::String;
  if (t == "number") return v.type == T::Number;
  if (t == "integer") {
    if (v.type != T::Number) return false;
    if (v.s.find_first_of(".eE") == std::string::npos) return true;
    double d = std::strtod(v.s.c_str(), nullptr);
    return std::isfinite(d) && d == std::floor(d);
  }
  if (t == "boolean") return v.type == T::Bool;
  if (t == "null") return v.type == T::Null;
  if (t == "array") return v.type == T::Array;
  if (t == "object") return v.type == T::Object;
  return true;  // unknown type names do not constrain
}

bool schema_allows(const JsonValue& v, const JsonValue* prop) {
  if (!prop || !prop->is_object()) return true;
  const JsonValue* t = prop->get("type");
  if (!t) return true;
  if (t->is_string()) return type_name_ok(v, t->s);
  if (t->is_array()) {
    for (const auto& x : t->arr)
      if (x.is_string() && type_name_ok(v, x.s)) return true;
    return false;
  }
  return true;
}

const JsonValue* find_property(const std::vector<JsonValue>& tools, const std::string& tool, const std::string& key) {
  for (const auto& t : tools) {
    const JsonValue* fn = t.get("function");
    const JsonValue& f = (fn && fn->is_object()) ? *fn : t;
    const JsonValue* nm = f.get("name");
    if (!nm || !nm->is_string() || nm->s != tool) continue;
    const JsonValue* params = f.get("parameters");
    const JsonValue* props = params ? params->get("properties") : nullptr;
    return props ? props->get(key) : nullptr;
  }
  return nullptr;
}

JsonValue resolve_value(const std::string& raw, const JsonValue* prop) {
  JsonValue as_string;
  as_string.type = JsonValue::Type::String;
  as_string.s = raw;
  size_t a = 0, b = raw.size();
  while (a < b && is_ws(raw[a])) ++a;
  while (b > a && is_ws(raw[b - 1])) --b;
  JsonValue parsed;
  if (a == b || !json_parse(std::string_view(raw).substr(a, b - a), parsed, nullptr) ||
      parsed.type == JsonValue::Type::String)
    return as_string;
  // The parameter wire format carries no type information: strings are emitted raw and other values as JSON.
  // Prefer the structured interpretation unless the tool schema says the parameter cannot be that type.
  return schema_allows(parsed, prop) ? parsed : as_string;
}

}  // namespace

bool parse_tool_call_block(const std::string& body, const std::vector<JsonValue>& tools,
                           std::vector<ParsedToolCall>& out, std::string& err) {
  const size_t n = body.size();
  size_t i = 0;
  auto skip_ws = [&]() {
    while (i < n && is_ws(body[i])) ++i;
  };
  // Matches <PREFIX\s+name="X"> at i, advances past it.
  auto match_named = [&](const char* prefix, std::string& name) {
    const size_t plen = std::strlen(prefix);
    if (body.compare(i, plen, prefix) != 0) return false;
    size_t k = i + plen;
    const size_t k0 = k;
    while (k < n && is_ws(body[k])) ++k;
    if (k == k0) return false;
    if (body.compare(k, 6, "name=\"") != 0) return false;
    k += 6;
    size_t q = body.find('"', k);
    if (q == std::string::npos || q == k) return false;
    if (q + 1 >= n || body[q + 1] != '>') return false;
    name = body.substr(k, q - k);
    i = q + 2;
    return true;
  };

  out.clear();
  while (skip_ws(), i < n) {
    std::string name;
    if (!match_named("<invoke", name)) {
      err = "expected invoke tag at tool block offset " + std::to_string(i);
      return false;
    }
    std::vector<std::pair<std::string, std::string>> raw;
    while (true) {
      skip_ws();
      if (body.compare(i, 9, "</invoke>") == 0) {
        i += 9;
        break;
      }
      std::string key;
      if (!match_named("<parameter", key)) {
        err = "expected parameter or closing invoke at tool block offset " + std::to_string(i);
        return false;
      }
      for (const auto& kv : raw) {
        if (kv.first == key) {
          err = "duplicate parameter '" + key + "'";
          return false;
        }
      }
      size_t end = body.find("</parameter>", i);
      if (end == std::string::npos) {
        err = "missing closing parameter tag for '" + key + "'";
        return false;
      }
      raw.emplace_back(std::move(key), body.substr(i, end - i));
      i = end + 12;
    }
    JsonValue args;
    args.type = JsonValue::Type::Object;
    for (const auto& kv : raw) {
      args.obj.emplace_back(kv.first, resolve_value(kv.second, find_property(tools, name, kv.first)));
    }
    ParsedToolCall call;
    call.id = new_call_id();
    call.name = name;
    call.arguments_json = json_dump(args, false);
    out.push_back(std::move(call));
  }
  if (out.empty()) {
    err = "empty tool-call block";
    return false;
  }
  return true;
}

}  // namespace htr
