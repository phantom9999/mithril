#pragma once

#include <cstdint>
#include <memory>

#include "proto/material.pb.h"

namespace material {

using MaterialRecordPtr = std::shared_ptr<const MaterialRecord>;

struct LocalCacheStats {
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t entry_count = 0;
  uint64_t evictions = 0;
};

}  // namespace material
