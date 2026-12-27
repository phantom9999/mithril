#pragma once

#include <mutex>
#include <string>
#include <unordered_map>

#include "client/material_client.h"

namespace feature::client {

// In-memory fake material_server matching BatchGet filtering & missing_ids semantics.
class MockMaterialClient final : public IMaterialClient {
 public:
  void PutItem(const std::string& namespace_name,
               const material::MaterialItem& item);

  void SetFailWith(const std::string& error_message);
  void ClearFail();

  bool BatchGet(const material::BatchGetRequest& request,
                material::BatchGetResponse* response,
                std::string* error) override;

 private:
  std::mutex mutex_;
  std::unordered_map<std::string,
                     std::unordered_map<std::string, material::MaterialItem>>
      store_;
  std::string forced_error_;
};

}  // namespace feature::client
