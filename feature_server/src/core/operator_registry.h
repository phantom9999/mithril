#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/operator_base.h"

namespace feature::core {

class OperatorRegistry {
 public:
  using Creator = std::function<std::unique_ptr<FeatureOperator>()>;

  static OperatorRegistry& Instance();

  void Register(const std::string& type, Creator creator);
  std::unique_ptr<FeatureOperator> Create(const std::string& type) const;
  bool Has(const std::string& type) const;
  std::vector<std::string> RegisteredTypes() const;

 private:
  OperatorRegistry() = default;

  mutable std::mutex mutex_;
  std::unordered_map<std::string, Creator> creators_;
};

class OperatorRegistrar {
 public:
  OperatorRegistrar(const std::string& type,
                    OperatorRegistry::Creator creator) {
    OperatorRegistry::Instance().Register(type, std::move(creator));
  }
};

#define REGISTER_FEATURE_OPERATOR(OpName, OpClass)                         \
  static ::feature::core::OperatorRegistrar g_register_##OpClass(          \
      OpName, []() -> std::unique_ptr<::feature::core::FeatureOperator> {  \
        return std::make_unique<OpClass>();                                \
      })

}  // namespace feature::core
