#!/usr/bin/env python3
"""Parity check: HTR Loom Serve tool-call rendering/parsing vs the reference encoding_ernie.py / decoding_ernie.py.

Usage: python3 tests/check_tool_parity.py <model_dir> <build/test_tool_calls>
"""
import importlib, json, os, re, shutil, subprocess, sys, tempfile

model_dir, binary = sys.argv[1], sys.argv[2]

# --- load the reference modules as a package (decoding_ernie uses a relative import)
pkg = tempfile.mkdtemp()
os.makedirs(os.path.join(pkg, "ernie_ref"))
for f in ("encoding_ernie.py", "decoding_ernie.py"):
    shutil.copy(os.path.join(model_dir, f), os.path.join(pkg, "ernie_ref", f))
open(os.path.join(pkg, "ernie_ref", "__init__.py"), "w").close()
sys.path.insert(0, pkg)
enc = importlib.import_module("ernie_ref.encoding_ernie")
dec = importlib.import_module("ernie_ref.decoding_ernie")

from tokenizers import Tokenizer

tj = json.load(open(os.path.join(model_dir, "tokenizer.json")))
mapping = {t["content"]: t["id"] for t in tj["added_tokens"]}
pattern = re.compile("|".join(re.escape(s) for s in sorted(mapping, key=len, reverse=True)))
cfg = dict(tj)
cfg["added_tokens"] = []
cfg["padding"] = None
cfg["truncation"] = None
ordinary = Tokenizer.from_str(json.dumps(cfg))


def encode_segments(segments):
    ids, buf = [], []

    def flush():
        if buf:
            ids.extend(ordinary.encode("".join(buf), add_special_tokens=False).ids)
            buf.clear()

    for seg in segments:
        if not seg.allow_special:
            buf.append(seg.text)
            continue
        pos = 0
        for m in pattern.finditer(seg.text):
            buf.append(seg.text[pos:m.start()])
            flush()
            ids.append(mapping[m.group()])
            pos = m.end()
        buf.append(seg.text[pos:])
    flush()
    return ids


TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Get current weather for a city (température, 天气)",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name"},
            "units": {"type": "string", "enum": ["c", "f"]},
            "days": {"type": "integer", "default": 3}}, "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "run_query", "description": "Run SQL",
        "parameters": {"type": "object", "properties": {
            "sql": {"type": "string"}, "limit": {"type": "number", "default": 0.5},
            "flags": {"type": "array", "items": {"type": "string"}},
            "opts": {"type": "object", "properties": {"b": {"type": "boolean"}, "a": {"type": "null"}}}}}}},
]

CALL_ARGS_DICT = {"sql": "SELECT *\nFROM t WHERE x = 'é'", "limit": 10, "flags": ["a", "b"], "opts": {"b": True, "a": None}}

CASES = {
    "tools_user": dict(messages=[{"role": "user", "content": "What's the weather in Paris?"}], tools=TOOLS),
    "tools_noparallel": dict(messages=[{"role": "user", "content": "hi"}], tools=TOOLS, parallel_tool_calls=False),
    "tools_effort_low": dict(messages=[{"role": "user", "content": "hi"}], tools=TOOLS, reasoning_effort="low"),
    "tools_effort_medium": dict(messages=[{"role": "user", "content": "hi"}], tools=TOOLS, reasoning_effort="medium"),
    "tools_nothink": dict(messages=[{"role": "user", "content": "hi"}], tools=TOOLS, enable_thinking=False),
    "tools_system": dict(messages=[{"role": "system", "content": "You are a terse agent."}, {"role": "user", "content": "go"}], tools=TOOLS),
    "no_tools_effort": dict(messages=[{"role": "user", "content": "hi"}], reasoning_effort="low"),
    "multi_turn_calls": dict(tools=TOOLS, messages=[
        {"role": "user", "content": "Weather in Paris and run a query"},
        {"role": "assistant", "content": "On it.", "reasoning_content": "Need two tools.", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris", "days": 2})}},
            {"id": "c2", "type": "function", "function": {"name": "run_query", "arguments": json.dumps(CALL_ARGS_DICT)}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "{\"temp\": 21}"},
        {"role": "tool", "tool_call_id": "c2", "content": "3 rows"},
        {"role": "user", "content": "thanks, summarize"}]),
    "assistant_args_obj": dict(tools=TOOLS, messages=[
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "run_query", "arguments": CALL_ARGS_DICT}}]},
        {"role": "tool", "content": "ok"}]),
    "tool_no_tools_decl": dict(messages=[
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "calling", "tool_calls": [{"function": {"name": "x", "arguments": "{}"}}]},
        {"role": "tool", "content": "r"}, {"role": "user", "content": "next"}]),
    "content_blocks": dict(messages=[{"role": "user", "content": [{"type": "text", "text": "Hello "}, {"type": "text", "text": "world"}]}], tools=TOOLS),
    "unicode_args": dict(tools=TOOLS, messages=[
        {"role": "user", "content": "天气?"},
        {"role": "assistant", "content": "好的", "tool_calls": [{"function": {"name": "get_weather", "arguments": json.dumps({"city": "北京", "units": "c"}, ensure_ascii=False)}}]},
        {"role": "tool", "content": "晴"}]),
}

fails = 0
for name, case in CASES.items():
    msgs = case["messages"]
    ref_msgs = json.loads(json.dumps(msgs))
    # reference does not understand OpenAI content-block text joining differently; it renders text blocks verbatim
    opts = {}
    if case.get("parallel_tool_calls") is False:
        opts["parallel_tool_calls"] = False
    kwargs = dict(add_generation_prompt=True, options=opts or None)
    if "enable_thinking" in case:
        kwargs["enable_thinking"] = case["enable_thinking"]
    if "reasoning_effort" in case:
        kwargs["reasoning_effort"] = case["reasoning_effort"]
    rendered = enc.render_chat(ref_msgs, case.get("tools"), **kwargs)
    expect = encode_segments(rendered.segments)
    req = dict(case)
    if "enable_thinking" in case:
        req.pop("enable_thinking")
        req["chat_template_kwargs"] = {"enable_thinking": case["enable_thinking"]}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(req, f, ensure_ascii=False)
        path = f.name
    out = subprocess.run([binary, "render", os.path.join(model_dir, "tokenizer.json"), path], capture_output=True, text=True)
    os.unlink(path)
    got = [int(x) for x in out.stdout.split()] if out.returncode == 0 else None
    ok = got == expect
    print(f"[{'PASS' if ok else 'FAIL'}] render {name}: {len(expect)} tokens" + ("" if ok else f" (rc={out.returncode} {out.stderr.strip()})"))
    if not ok:
        fails += 1
        if got:
            for i, (a, b) in enumerate(zip(got, expect)):
                if a != b:
                    print("   first diff at", i, "got", got[max(0, i-3):i+4], "expected", expect[max(0, i-3):i+4]); break
            print("   lens", len(got), len(expect))

# --- parse parity
PARSE = {
    "single_typed": ('<invoke name="get_weather"><parameter name="city">Paris</parameter><parameter name="days">3</parameter></invoke>\n', TOOLS),
    "parallel": ('<invoke name="get_weather"><parameter name="city">Rome</parameter></invoke>\n<invoke name="run_query"><parameter name="sql">SELECT 1</parameter><parameter name="limit">0.25</parameter><parameter name="flags">["x", "y"]</parameter><parameter name="opts">{"b": true, "a": null}</parameter></invoke>\n', TOOLS),
    "string_that_looks_numeric": ('<invoke name="run_query"><parameter name="sql">123</parameter></invoke>\n', TOOLS),
    "multiline_string": ('<invoke name="run_query"><parameter name="sql">SELECT *\nFROM t</parameter></invoke>\n', TOOLS),
    "unicode": ('<invoke name="get_weather"><parameter name="city">北京</parameter></invoke>\n', TOOLS),
}
for name, (block, tools) in PARSE.items():
    completion = "ok<ernie:tool_call>\n" + block + "</ernie:tool_call><|ernie:im_end|>"
    ref = dec.parse_completion(completion, tools=tools, argument_mode="schema")
    exp = [(c["function"]["name"], c["function"]["arguments"]) for c in ref["tool_calls"]]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf, tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as bf:
        json.dump(tools, tf); tf.flush(); bf.write(block); bf.flush()
        tp, bp = tf.name, bf.name
    out = subprocess.run([binary, "parse", tp, bp], capture_output=True, text=True)
    os.unlink(tp); os.unlink(bp)
    got = [tuple(line.split(" ", 1)) for line in out.stdout.strip().split("\n")] if out.returncode == 0 else None
    ok = got == exp
    print(f"[{'PASS' if ok else 'FAIL'}] parse {name}" + ("" if ok else f"\n   got {got}\n   exp {exp}"))
    fails += 0 if ok else 1

print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
sys.exit(1 if fails else 0)
