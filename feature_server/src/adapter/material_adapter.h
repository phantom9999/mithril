#pragma once

#include <string>
#include <unordered_map>

#include <google/protobuf/map.h>

#include "core/feature_types.h"
#include "proto/material.pb.h"
#include "proto/material_service.pb.h"

namespace feature::adapter {

bool ConvertMaterialValue(const material::FeatureValue& src,
                          core::RawValue* dst);

void ConvertMaterialItem(const material::MaterialItem& src,
                         core::EntityRecord* dst);

void ConvertContextMap(
    const google::protobuf::Map<std::string, material::FeatureValue>& src,
    std::unordered_map<std::string, core::RawValue>* dst);

}  // namespace feature::adapter
