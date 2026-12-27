#include "torch_factory.h"

#include <utility>

#include <boost/filesystem.hpp>
#include <boost/system/error_code.hpp>
#include <glog/logging.h>

#include "servables/aoti_servable.h"
#include "servables/torch_servable.h"

namespace torch::serving {

TorchFactory::TorchFactory(TorchRuntimeOptions options) : options_(std::move(options)) {}

std::shared_ptr<IServable> TorchFactory::New(const std::string& version_path) {
  switch (options_.backend) {
    case RuntimeBackend::AOTI:
      return std::make_shared<AotiServable>(options_);
    case RuntimeBackend::TORCHSCRIPT:
      return std::make_shared<TorchServable>(options_);
    case RuntimeBackend::AUTO:
    default: {
      boost::system::error_code ec;
      boost::filesystem::path dir(version_path);
      if (boost::filesystem::exists(dir / AOTI_MODEL_FILE, ec) &&
          boost::filesystem::is_regular_file(dir / AOTI_MODEL_FILE, ec)) {
        return std::make_shared<AotiServable>(options_);
      }
      if (boost::filesystem::exists(dir / TORCHSCRIPT_MODEL_FILE, ec) &&
          boost::filesystem::is_regular_file(dir / TORCHSCRIPT_MODEL_FILE, ec)) {
        return std::make_shared<TorchServable>(options_);
      }
      LOG(WARNING) << "no model.pt2 or model.pt found in " << version_path;
      return nullptr;
    }
  }
}

}
