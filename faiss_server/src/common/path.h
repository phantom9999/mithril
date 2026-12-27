#pragma once

#include <cstdint>
#include <string>

uint64_t GenTimeVersion();

std::string GenVersionDir(const std::string& dir, const std::string& model_name, uint64_t version);

std::string GenTempVersionDir(const std::string& dir, const std::string& model_name, uint64_t version);

bool MkdirIfNotExist(const std::string& dir);

bool AtomicRenameDir(const std::string& from, const std::string& to);

bool IsSafeName(const std::string& name);

std::string GetIndexFileName(const std::string& index_name);
