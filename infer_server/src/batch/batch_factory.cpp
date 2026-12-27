#include "batch_factory.h"

#include <utility>

#include "batch/batch_servable.h"

namespace torch::serving {

BatchFactory::BatchFactory(std::shared_ptr<ServableFactory> servable_factory,
                           std::shared_ptr<SharedBatchScheduler> scheduler,
                           BatchQueueOptions queue_options)
    : servable_factory_(std::move(servable_factory)),
      scheduler_(std::move(scheduler)),
      queue_options_(std::move(queue_options)) {}

std::shared_ptr<IServable> BatchFactory::New(const std::string& version_path) {
  auto inner = servable_factory_->New(version_path);
  if (inner == nullptr) {
    return nullptr;
  }
  auto queue = scheduler_ != nullptr ? scheduler_->AddQueue(queue_options_) : nullptr;
  return std::make_shared<BatchServable>(std::move(inner), scheduler_, std::move(queue));
}

}
