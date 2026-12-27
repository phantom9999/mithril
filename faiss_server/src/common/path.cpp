#include "common/path.h"

#include <chrono>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <unistd.h>

#include <absl/strings/numbers.h>
#include <absl/strings/str_cat.h>
#include <boost/filesystem.hpp>
#include <boost/system/error_code.hpp>

#include "common/constants.h"

uint64_t GenTimeVersion() {
  auto now = std::chrono::system_clock::now();
  auto in_time_t = std::chrono::system_clock::to_time_t(now);
  std::tm local_tm{};
  localtime_r(&in_time_t, &local_tm);

  std::stringstream ss;
  ss << std::put_time(&local_tm, "%Y%m%d%H%M%S");
  uint64_t version = 0;
  if (!absl::SimpleAtoi(ss.str(), &version)) {
    return static_cast<uint64_t>(in_time_t);
  }
  return version;
}

std::string GenVersionDir(const std::string& dir, const std::string& model_name, uint64_t version) {
  return absl::StrCat(dir, "/", model_name, "/", version);
}

std::string GenTempVersionDir(const std::string& dir, const std::string& model_name, uint64_t version) {
  return absl::StrCat(dir, "/", model_name, "/", kTempDirPrefix, version, "_", static_cast<long>(getpid()));
}

bool MkdirIfNotExist(const std::string& dir) {
  boost::system::error_code ec;
  if (boost::filesystem::is_directory(dir, ec) && !ec) {
    return true;
  }
  ec.clear();
  boost::filesystem::create_directories(dir, ec);
  if (ec) {
    return false;
  }
  return boost::filesystem::is_directory(dir, ec) && !ec;
}

bool AtomicRenameDir(const std::string& from, const std::string& to) {
  boost::system::error_code ec;
  boost::filesystem::rename(from, to, ec);
  return !ec;
}

bool IsSafeName(const std::string& name) {
  if (name.empty() || name == "." || name == "..") {
    return false;
  }
  if (name.find('/') != std::string::npos || name.find('\\') != std::string::npos) {
    return false;
  }
  return true;
}

std::string GetIndexFileName(const std::string& index_name) {
  return absl::StrCat(index_name, kFaissIndexSuffix);
}
