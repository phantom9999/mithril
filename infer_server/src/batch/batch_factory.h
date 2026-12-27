#pragma once

#include <memory>
#include <string>

#include "batch/shared_batch_scheduler.h"
#include "servables/servable.h"

namespace torch::serving {

class BatchFactory : public ServableFactory {
 public:
  BatchFactory(std::shared_ptr<ServableFactory> servable_factory,
               std::shared_ptr<SharedBatchScheduler> scheduler,
               BatchQueueOptions queue_options);

  std::shared_ptr<IServable> New(const std::string& version_path) override;

 private:
  std::shared_ptr<ServableFactory> servable_factory_;
  std::shared_ptr<SharedBatchScheduler> scheduler_;
  BatchQueueOptions queue_options_;
};

}
