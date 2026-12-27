#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace torch::serving {

// Thread-safe dynamic loader for external C++/CUDA/Triton-AOT operator plugins (.so).
// Plugins register ops into the PyTorch dispatcher (TORCH_LIBRARY / STABLE_TORCH_LIBRARY)
// so both TorchScript models and AOTI .pt2 packages can invoke them without Python.
class CustomOpRegistry {
 public:
  static CustomOpRegistry& Global();

  // Loads a shared library with RTLD_NOW | RTLD_GLOBAL. Idempotent by canonical path.
  bool LoadLibrary(const std::string& path, std::string* error_msg = nullptr);

  // Loads a list of shared libraries; returns true if every library loaded successfully.
  bool LoadLibraries(const std::vector<std::string>& paths, std::string* first_error = nullptr);

  std::vector<std::string> LoadedLibraries() const;
  size_t Count() const;

 private:
  CustomOpRegistry() = default;

  struct Entry {
    void* handle{nullptr};
    std::string canonical_path;
    int64_t loaded_at_us{0};
  };

  mutable std::mutex mutex_;
  std::unordered_map<std::string, Entry> loaded_;
};

}
