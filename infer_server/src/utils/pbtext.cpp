#include "pbtext.h"

#include <cstdint>
#include <fstream>
#include <limits>
#include <string>

#include <glog/logging.h>
#include <google/protobuf/text_format.h>
#include <google/protobuf/util/json_util.h>

namespace torch::serving {

bool ReadPbText(const std::string& filename, google::protobuf::Message* msg) {
  if (msg == nullptr) {
    return false;
  }
  std::ifstream reader(filename);
  if (!reader.is_open()) {
    LOG(WARNING) << filename << " not found";
    return false;
  }
  std::string content((std::istreambuf_iterator<char>(reader)), std::istreambuf_iterator<char>());
  if (reader.bad()) {
    LOG(WARNING) << "read " << filename << " failed";
    return false;
  }
  return google::protobuf::TextFormat::ParseFromString(content, msg);
}

bool ReadPbBin(const std::string& filename, google::protobuf::Message* msg) {
  if (msg == nullptr) {
    return false;
  }
  std::ifstream reader(filename, std::ios::binary | std::ios::ate);
  if (!reader.is_open()) {
    LOG(WARNING) << filename << " not found";
    return false;
  }
  const std::streampos file_size = reader.tellg();
  if (file_size < static_cast<std::streampos>(sizeof(uint64_t))) {
    LOG(WARNING) << filename << " is too small or unreadable";
    return false;
  }
  reader.seekg(0, std::ios::beg);
  uint64_t len = 0;
  if (!reader.read(reinterpret_cast<char*>(&len), sizeof(uint64_t))) {
    LOG(WARNING) << "failed to read length header from " << filename;
    return false;
  }
  const uint64_t remaining = static_cast<uint64_t>(file_size) - sizeof(uint64_t);
  if (len > remaining || len > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
    LOG(WARNING) << "invalid payload length " << len << " in " << filename
                 << " (remaining bytes: " << remaining << ")";
    return false;
  }
  std::string buffer;
  buffer.resize(static_cast<size_t>(len));
  if (len > 0 && !reader.read(buffer.data(), static_cast<std::streamsize>(len))) {
    LOG(WARNING) << "failed to read payload from " << filename;
    return false;
  }
  if (!msg->ParseFromString(buffer)) {
    LOG(WARNING) << "failed to parse protobuf binary from " << filename;
    return false;
  }
  return true;
}

bool ReadPbJson(const std::string& filename, google::protobuf::Message* msg) {
  if (msg == nullptr) {
    return false;
  }
  std::ifstream reader(filename);
  if (!reader.is_open()) {
    LOG(WARNING) << filename << " not found";
    return false;
  }
  std::string content((std::istreambuf_iterator<char>(reader)), std::istreambuf_iterator<char>());
  if (reader.bad()) {
    LOG(WARNING) << "read " << filename << " failed";
    return false;
  }
  auto status = google::protobuf::util::JsonStringToMessage(content, msg);
  if (!status.ok()) {
    LOG(WARNING) << "parse " << filename << " error: " << status.message();
    return false;
  }
  return true;
}

bool WritePbBin(const std::string& filename, const google::protobuf::Message& msg) {
  std::ofstream writer(filename, std::ios::binary | std::ios::trunc);
  if (!writer.is_open()) {
    LOG(WARNING) << filename << " open failed";
    return false;
  }
  std::string buffer;
  if (!msg.SerializeToString(&buffer)) {
    LOG(WARNING) << "serialize protobuf failed for " << filename;
    return false;
  }
  const uint64_t len = static_cast<uint64_t>(buffer.size());
  writer.write(reinterpret_cast<const char*>(&len), sizeof(uint64_t));
  if (len > 0) {
    writer.write(buffer.data(), static_cast<std::streamsize>(len));
  }
  writer.flush();
  return writer.good();
}

}
