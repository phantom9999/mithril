#include "core/operator_registry.h"

#include <algorithm>

namespace feature::core {

OperatorRegistry& OperatorRegistry::Instance() {
  static OperatorRegistry registry;
  return registry;
}

void OperatorRegistry::Register(const std::string& type, Creator creator) {
  std::lock_guard<std::mutex> lock(mutex_);
  creators_[type] = std::move(creator);
}

std::unique_ptr<FeatureOperator> OperatorRegistry::Create(
    const std::string& type) const {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = creators_.find(type);
  if (it == creators_.end()) {
    return nullptr;
  }
  return it->second();
}

bool OperatorRegistry::Has(const std::string& type) const {
  std::lock_guard<std::mutex> lock(mutex_);
  return creators_.find(type) != creators_.end();
}

std::vector<std::string> OperatorRegistry::RegisteredTypes() const {
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<std::string> names;
  names.reserve(creators_.size());
  for (const auto& kv : creators_) {
    names.push_back(kv.first);
  }
  std::sort(names.begin(), names.end());
  return names;
}

}  // namespace feature::core
