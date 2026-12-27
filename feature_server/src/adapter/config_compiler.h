#pragma once

#include <memory>
#include <string>
#include <unordered_map>

#include "core/extraction_engine.h"
#include "proto/feature_config.pb.h"

namespace feature::adapter {

using ModelCatalog =
    std::unordered_map<std::string, std::shared_ptr<core::CompiledModelPlan>>;

bool LoadServerConfig(const std::string& path,
                      ServerConfig* config,
                      std::string* error);

bool ConvertModelConfig(const ModelFeatureConfig& proto_cfg,
                        const std::string& default_item_namespace,
                        const std::string& default_user_namespace,
                        core::ModelPlanSpec* out,
                        std::string* error);

bool LoadModelConfigFile(const std::string& path,
                         const std::string& default_item_namespace,
                         const std::string& default_user_namespace,
                         std::shared_ptr<core::CompiledModelPlan>* out,
                         std::string* error);

bool LoadModelCatalog(const ServerConfig& config,
                      std::shared_ptr<ModelCatalog>* out,
                      std::string* error);

}  // namespace feature::adapter
