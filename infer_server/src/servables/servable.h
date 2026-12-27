#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "model/model_define.h"
#include "model/predict_status.h"
#include "servables/feature_checker.h"

namespace inference {
class ModelSpec;
}

namespace torch::serving {
class PredictContext;

class IServable {
 public:
  virtual ~IServable() = default;
  virtual bool Init(const std::string& path) = 0;
  virtual PredictStatus Predict(const std::shared_ptr<PredictContext>& predict_context);
  virtual void PredictAsync(const std::shared_ptr<PredictContext>& predict_context,
                            std::function<void(PredictStatus)> callback);
  virtual PredictStatus PredictWithoutCheck(const std::shared_ptr<PredictContext>& predict_context) = 0;
  virtual PredictStatus PredictBatch(const std::vector<std::shared_ptr<PredictContext>>& contexts,
                                     uint32_t padded_batch_size = 0,
                                     bool pad_variable_length_inputs = false) = 0;
  virtual const std::string& GetLabel() const = 0;
  virtual const inference::ModelSpec& GetSpec() const = 0;
  virtual const CompiledModelSpec& GetCompiledSpec() const = 0;
  virtual ModelVersion GetVersion() const = 0;
  virtual std::string GetBackendName() const = 0;

  PredictStatus Check(const std::shared_ptr<PredictContext>& predict_context) const;

 protected:
  bool ReadSpec(const std::string& model_dir, inference::ModelSpec* model_spec);
  bool ReadVersion(const std::string& model_dir, ModelVersion* model_version);
  bool Warmup(const std::string& model_dir, bool require_warmup);

 private:
  FeatureChecker checker_;
};

class ServableFactory {
 public:
  virtual ~ServableFactory() = default;
  virtual std::shared_ptr<IServable> New(const std::string& version_path) = 0;
};

}
