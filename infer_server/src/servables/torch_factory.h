#pragma once

#include <string>

#include "model/model_define.h"
#include "servables/servable.h"

namespace torch::serving {

class TorchFactory : public ServableFactory {
 public:
  explicit TorchFactory(TorchRuntimeOptions options = {});

  std::shared_ptr<IServable> New(const std::string& version_path) override;

 private:
  TorchRuntimeOptions options_;
};

}
