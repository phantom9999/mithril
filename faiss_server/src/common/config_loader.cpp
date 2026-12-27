#include "common/config_loader.h"

#include <fcntl.h>
#include <fstream>

#include <glog/logging.h>
#include <google/protobuf/io/zero_copy_stream_impl.h>
#include <google/protobuf/message.h>
#include <google/protobuf/text_format.h>

bool ConfigLoader::LoadPb(const std::string& path, google::protobuf::Message* message) {
  if (message == nullptr) {
    LOG(WARNING) << "null message for config path: " << path;
    return false;
  }
  int file = open(path.c_str(), O_RDONLY);
  if (file < 0) {
    LOG(WARNING) << "open " << path << " fail";
    return false;
  }
  google::protobuf::io::FileInputStream reader{file};
  reader.SetCloseOnDelete(true);
  if (!google::protobuf::TextFormat::Parse(&reader, message)) {
    LOG(WARNING) << "parse " << path << " error";
    return false;
  }
  LOG(INFO) << path << " get config: " << message->ShortDebugString();
  return true;
}

bool ConfigLoader::SavePb(const std::string& path, const google::protobuf::Message& message) {
  std::string content;
  if (!google::protobuf::TextFormat::PrintToString(message, &content)) {
    LOG(WARNING) << "serialize pb to text failed for " << path;
    return false;
  }
  std::ofstream writer(path, std::ios::out | std::ios::trunc);
  if (!writer.is_open()) {
    LOG(WARNING) << "open " << path << " for write failed";
    return false;
  }
  writer.write(content.data(), static_cast<std::streamsize>(content.size()));
  writer.flush();
  bool ok = writer.good();
  writer.close();
  if (!ok) {
    LOG(WARNING) << "write " << path << " failed";
    return false;
  }
  return true;
}
