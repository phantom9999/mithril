#include "item_utils.h"

#include "kserve_predict_v2.pb.h"

namespace torch::serving {

size_t CountItem(const inference::ModelInferRequest& request) {
  if (request.inputs_size() == 0) {
    return 0;
  }
  const auto& entry = request.inputs(0);
  if (entry.shape_size() == 0 || entry.shape(0) <= 0) {
    return 0;
  }
  return static_cast<size_t>(entry.shape(0));
}

}
