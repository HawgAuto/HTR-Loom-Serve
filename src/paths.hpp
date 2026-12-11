#pragma once
// Runtime path configuration (no machine-specific defaults).
//   HTR_KERNEL_DIR : directory containing the built *.hsaco files (default: "build")
//   HTR_MODEL_DIR  : ERNIE-5.5 HTR model directory (default: empty; pass --model or set this)
#include <cstdlib>
#include <string>
namespace htr {
inline std::string kernel_dir() { const char* e = std::getenv("HTR_KERNEL_DIR"); return e && *e ? e : "build"; }
inline std::string model_dir()  { const char* e = std::getenv("HTR_MODEL_DIR");  return e && *e ? e : ""; }
}  // namespace htr
