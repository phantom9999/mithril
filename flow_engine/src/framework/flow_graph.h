#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "flow_op.h"

namespace flow {

class OpAttr;

// Flattened static graph node holding a reusable stateless operator instance.
struct Node {
  std::size_t id_{0};
  std::string name_;
  std::vector<std::size_t> successors_;
  int32_t dependent_count_{0};
  bool optional_{false};
  std::unique_ptr<Operator> op_;
  std::shared_ptr<const OpAttr> attr_;
};

// Static DAG compiled from configuration with contiguous node storage.
struct Graph {
  std::string name_;
  std::vector<Node> nodes_;
  std::vector<std::size_t> root_indices_;
};

}  // namespace flow
