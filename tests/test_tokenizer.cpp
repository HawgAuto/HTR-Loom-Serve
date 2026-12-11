#include "paths.hpp"
#include "tokenizer.hpp"

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  std::string path = htr::model_dir() + "/tokenizer.json";
  if (argc > 1) path = argv[1];

  htr::ErnieTokenizer tok;
  auto t0 = std::chrono::steady_clock::now();
  if (!tok.load(path)) return 1;
  auto t1 = std::chrono::steady_clock::now();
  double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  std::printf("Loaded ERNIE-5.5 tokenizer: vocab=%zu in %.1f ms (bos=%d eos=%d im_start=%d im_end=%d think=%d/%d)\n",
              tok.vocab_size(), ms, tok.bos_id(), tok.eos_id(),
              tok.im_start_id(), tok.im_end_id(), tok.think_start_id(), tok.think_end_id());

  const char* samples[] = {
      "Hello, world! How are you today?",
      "The number is 1234567890 and pi is 3.14159.",
      "def fib(n):\n    return n if n <= 1 else fib(n-1) + fib(n-2)\n",
      "\xe4\xbd\xa0\xe5\xa5\xbd\xe4\xb8\x96\xe7\x95\x8c\xef\xbc\x81\xe4\xba\xba\xe5\xb7\xa5\xe6\x99\xba\xe8\x83\xbd\xe6\xad\xa3\xe5\x9c\xa8\xe5\xbf\xab\xe9\x80\x9f\xe5\x8f\x91\xe5\xb1\x95\xe3\x80\x82\x32\x30\x32\x36\xe5\xb9\xb4\x31\x32\xe6\x9c\x88\x39\xe6\x97\xa5\xe3\x80\x82",
      "<|ERNIE_BEGIN|><|ernie:im_start|>user\nExplain RDNA 3.5 WMMA.<|ernie:im_end|>\n<|ernie:im_start|>assistant\n<ernie:think>",
  };
  for (int i = 0; i < 5; ++i) {
    auto ids = tok.encode(samples[i]);
    std::string dec = tok.decode(ids, false);
    bool rt = (dec == samples[i]);
    std::printf("SAMPLE %d: len=%zu roundtrip=%s ids=[", i, ids.size(), rt ? "EXACT" : "DIFF");
    for (size_t j = 0; j < ids.size(); ++j) {
      std::printf("%s%d", j ? "," : "", ids[j]);
    }
    std::printf("]\n");
    if (!rt) {
      std::printf("  EXPECTED: [%s]\n  GOT:      [%s]\n", samples[i], dec.c_str());
      return 1;
    }
  }
  return 0;
}
