#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "servables/servable.h"

namespace torch::serving {

class PredictContext;
class SharedBatchScheduler;
class ServableQueue;

class BatchServable : public IServable {
 public:
  BatchServable(std::shared_ptr<IServable> servable,
                std::shared_ptr<SharedBatchScheduler> scheduler,
                std::shared_ptr<ServableQueue> servable_queue);
  ~BatchServable() override;

  bool Init(const std::string& path) override;
  PredictStatus Predict(const std::shared_ptr<PredictContext>& predict_context) override;
  void PredictAsync(const std::shared_ptr<PredictContext>& predict_context,
                    std::function<void(PredictStatus)> callback) override;
  PredictStatus PredictWithoutCheck(const std::shared_ptr<PredictContext>& predict_context) override;
  PredictStatus PredictBatch(const std::vector<std::shared_ptr<PredictContext>>& contexts,
                             uint32_t padded_batch_size = 0,
                             bool pad_variable_length_inputs = false) override;

  const std::string& GetLabel() const override;
  const inference::ModelSpec& GetSpec() const override;
  const CompiledModelSpec& GetCompiledSpec() const override;
  ModelVersion GetVersion() const override;
  std::string GetBackendName() const override;

 private:
  void PredictLargeSplitAsync(const std::shared_ptr<PredictContext>& predict_context,
                              size_t total_items,
                              size_t max_chunk_size,
                              std::function<void(PredictStatus)> callback);

  std::shared_ptr<IServable> servable_;
  std::shared_ptr<SharedBatchScheduler> scheduler_;
  std::shared_ptr<ServableQueue> servable_queue_;
};

}
