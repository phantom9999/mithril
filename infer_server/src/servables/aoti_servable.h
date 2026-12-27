#pragma once

#include <memory>
#include <string>
#include <vector>

#include "model/model_define.h"
#include "servables/servable.h"

namespace torch::serving {

class AotiServable : public IServable {
 public:
  explicit AotiServable(TorchRuntimeOptions options = {});

  bool Init(const std::string& path) override;
  PredictStatus PredictWithoutCheck(const std::shared_ptr<PredictContext>& predict_context) override;
  PredictStatus PredictBatch(const std::vector<std::shared_ptr<PredictContext>>& contexts,
                             uint32_t padded_batch_size = 0,
                             bool pad_variable_length_inputs = false) override;

  const std::string& GetLabel() const override;
  const inference::ModelSpec& GetSpec() const override;
  const CompiledModelSpec& GetCompiledSpec() const override;
  ModelVersion GetVersion() const override;
  std::string GetBackendName() const override { return "aoti"; }

 private:
  struct AotiModule;
  TorchRuntimeOptions options_;
  std::shared_ptr<AotiModule> aoti_module_;
};

}
