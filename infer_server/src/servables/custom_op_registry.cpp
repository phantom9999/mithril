#include "custom_op_registry.h"

#include <dlfcn.h>

#include <absl/strings/str_cat.h>
#include <absl/time/clock.h>
#include <boost/filesystem.hpp>
#include <boost/system/error_code.hpp>
#include <glog/logging.h>

namespace torch::serving {

CustomOpRegistry& CustomOpRegistry::Global() {
  static CustomOpRegistry instance;
  return instance;
}

bool CustomOpRegistry::LoadLibrary(const std::string& path, std::string* error_msg) {
  if (path.empty()) {
    if (error_msg != nullptr) {
      *error_msg = "custom op library path is empty";
    }
    return false;
  }

  boost::system::error_code ec;
  boost::filesystem::path canonical_path = boost::filesystem::canonical(path, ec);
  const std::string key = ec ? path : canonical_path.string();

  std::lock_guard<std::mutex> lock(mutex_);
  if (loaded_.find(key) != loaded_.end()) {
    VLOG(1) << "custom op library already loaded: " << key;
    return true;
  }

  if (ec || !boost::filesystem::is_regular_file(canonical_path, ec)) {
    const std::string msg = absl::StrCat("custom op library not found: ", path);
    LOG(WARNING) << msg;
    if (error_msg != nullptr) {
      *error_msg = msg;
    }
    return false;
  }

  // Clear previous dlerror state before dlopen.
  dlerror();
  void* handle = dlopen(key.c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (handle == nullptr) {
    const char* err = dlerror();
    const std::string msg = absl::StrCat("dlopen failed for ", key, ": ", err != nullptr ? err : "unknown error");
    LOG(ERROR) << msg;
    if (error_msg != nullptr) {
      *error_msg = msg;
    }
    return false;
  }

  loaded_[key] = Entry{handle, key, absl::ToUnixMicros(absl::Now())};
  LOG(INFO) << "Loaded custom op plugin library: " << key;
  return true;
}

bool CustomOpRegistry::LoadLibraries(const std::vector<std::string>& paths, std::string* first_error) {
  bool all_ok = true;
  for (const auto& path : paths) {
    if (path.empty()) {
      continue;
    }
    std::string err;
    if (!LoadLibrary(path, &err)) {
      if (all_ok && first_error != nullptr) {
        *first_error = err;
      }
      all_ok = false;
    }
  }
  return all_ok;
}

std::vector<std::string> CustomOpRegistry::LoadedLibraries() const {
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<std::string> out;
  out.reserve(loaded_.size());
  for (const auto& kv : loaded_) {
    out.push_back(kv.first);
  }
  return out;
}

size_t CustomOpRegistry::Count() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return loaded_.size();
}

}
