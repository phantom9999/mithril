#pragma once

#include <string>
#include <unordered_map>

constexpr char kSourceFileName[] = "database";
constexpr char kQueryFileName[] = "query";
constexpr char kSourceMetaSuffix[] = ".meta.txt";
constexpr char kSourceFileSuffix[] = ".source.txt";
constexpr char kSourceBinarySuffix[] = ".dat";
constexpr char kFaissIndexSuffix[] = ".index";
constexpr char kFaissIdsName[] = "ids.txt";
constexpr char kManifestFileName[] = "manifest.pb_txt";
constexpr char kDefaultIndexName[] = "DEFAULT";
constexpr char kTempDirPrefix[] = ".tmp_";

const std::unordered_map<std::string, std::string>& GetDefaultIndexFactoryMap();

std::string ResolveFactoryDesc(const std::string& index_name, const std::string& factory_desc);
