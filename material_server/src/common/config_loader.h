#pragma once

#include <string>

#include "proto/server_config.pb.h"

namespace material {

bool LoadServerConfig(const std::string& path,
                      ServerConfig* config,
                      std::string* error_msg);

}  // namespace material
