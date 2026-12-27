#pragma once

#include <string>

#include "proto/material_service.pb.h"

namespace feature::client {

class IMaterialClient {
 public:
  virtual ~IMaterialClient() = default;

  virtual bool BatchGet(const material::BatchGetRequest& request,
                        material::BatchGetResponse* response,
                        std::string* error) = 0;
};

}  // namespace feature::client
