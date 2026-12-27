#include "common/constants.h"

// https://github.com/facebookresearch/faiss/wiki/The-index-factory
// https://github.com/facebookresearch/faiss/wiki/Faiss-indexes
const std::unordered_map<std::string, std::string>& GetDefaultIndexFactoryMap() {
  static const std::unordered_map<std::string, std::string> kFactoryMap{
      {"DEFAULT", "Flat"},
      {"Flat", "Flat"},
      {"IVF100", "IVF100,Flat"},
      {"PQ32", "PQ32"},
      {"PCA80_Flat", "PCA80,Flat"},
      {"IVF4096_Flat", "IVF4096,Flat"},
      {"IVF4096_PQ8_16", "IVF4096,PQ8+16"},
      {"IVF4096_PQ32", "IVF4096,PQ32"},
      {"IMI2x8_PQ32", "IMI2x8,PQ32"},
      {"IMI2x8_PQ8_16", "IMI2x8,PQ8+16"},
      {"OPQ16_64_IMI2x8_PQ8_16", "OPQ16_64,IMI2x8,PQ8+16"},
      {"HNSW32", "HNSW32"},
      {"HNSW32_SQ8", "HNSW32,SQ8"},
  };
  return kFactoryMap;
}

std::string ResolveFactoryDesc(const std::string& index_name, const std::string& factory_desc) {
  if (!factory_desc.empty()) {
    return factory_desc;
  }
  const auto& factory_map = GetDefaultIndexFactoryMap();
  auto it = factory_map.find(index_name);
  if (it != factory_map.end()) {
    return it->second;
  }
  return index_name;
}
