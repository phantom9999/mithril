#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>

#include <absl/strings/str_cat.h>
#include <gflags/gflags.h>

#include "common/constants.h"
#include "source.pb.h"

DEFINE_string(output_dir, ".", "output directory");
DEFINE_uint32(dim, 128, "vector dimension");
DEFINE_uint32(data_size, 200000, "number of database vectors");
DEFINE_uint32(query_size, 10000, "number of query vectors");

bool MakeData(const std::string& path) {
  std::mt19937 rng{std::random_device{}()};
  std::uniform_real_distribution<float> distrib;
  std::ofstream writer{path, std::ios::binary | std::ios::trunc};
  if (!writer.is_open()) {
    std::cerr << "failed to open output file: " << path << std::endl;
    return false;
  }

  {
    proto::SourceMeta meta;
    meta.set_dim(FLAGS_dim);
    meta.set_length(FLAGS_data_size);
    const std::string buffer = meta.SerializeAsString();
    const uint64_t len = static_cast<uint64_t>(buffer.size());
    writer.write(reinterpret_cast<const char*>(&len), sizeof(uint64_t));
    writer.write(buffer.data(), static_cast<std::streamsize>(len));
  }

  for (uint32_t i = 0; i < FLAGS_data_size; ++i) {
    proto::Source source;
    source.set_label(absl::StrCat("label_", i));
    source.mutable_vec()->Reserve(static_cast<int>(FLAGS_dim));
    for (uint32_t j = 0; j < FLAGS_dim; ++j) {
      source.add_vec(distrib(rng));
    }
    const std::string buffer = source.SerializeAsString();
    const uint64_t len = static_cast<uint64_t>(buffer.size());
    writer.write(reinterpret_cast<const char*>(&len), sizeof(uint64_t));
    writer.write(buffer.data(), static_cast<std::streamsize>(len));
    if (!writer.good()) {
      std::cerr << "write failed at record " << i << std::endl;
      return false;
    }
  }
  writer.flush();
  const bool ok = writer.good();
  writer.close();
  return ok;
}

bool MakeTextData() {
  std::mt19937 rng{std::random_device{}()};
  std::uniform_real_distribution<float> distrib;
  {
    const std::string query_path = absl::StrCat(FLAGS_output_dir, "/", kQueryFileName, kSourceFileSuffix);
    std::ofstream writer{query_path, std::ios::out | std::ios::trunc};
    if (!writer.is_open()) {
      std::cerr << "failed to open query file: " << query_path << std::endl;
      return false;
    }
    for (uint32_t i = 0; i < FLAGS_query_size; ++i) {
      proto::Source source;
      source.set_label(absl::StrCat("query_", i));
      source.mutable_vec()->Reserve(static_cast<int>(FLAGS_dim));
      for (uint32_t j = 0; j < FLAGS_dim; ++j) {
        source.add_vec(distrib(rng));
      }
      writer << source.ShortDebugString() << "\n";
    }
    writer.flush();
    if (!writer.good()) {
      return false;
    }
    writer.close();
  }
  {
    const std::string meta_path = absl::StrCat(FLAGS_output_dir, "/", kQueryFileName, kSourceMetaSuffix);
    std::ofstream writer{meta_path, std::ios::out | std::ios::trunc};
    if (!writer.is_open()) {
      std::cerr << "failed to open query meta file: " << meta_path << std::endl;
      return false;
    }
    proto::SourceMeta meta;
    meta.set_dim(FLAGS_dim);
    meta.set_length(FLAGS_query_size);
    writer << meta.ShortDebugString() << "\n";
    writer.flush();
    const bool ok = writer.good();
    writer.close();
    return ok;
  }
}

int main(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);

  const std::string data_path = absl::StrCat(FLAGS_output_dir, "/", kSourceFileName, kSourceBinarySuffix);
  if (!MakeData(data_path)) {
    return 1;
  }
  if (!MakeTextData()) {
    return 1;
  }
  return 0;
}
