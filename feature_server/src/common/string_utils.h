#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace feature::common {

std::string_view Trim(std::string_view sv);

// Splits sv by delimiter (supports multi-character delimiter).
// Empty tokens are skipped when skip_empty is true.
std::vector<std::string> SplitString(std::string_view sv,
                                     std::string_view delimiter,
                                     bool skip_empty = true);

bool ParseDouble(std::string_view sv, double* out);
bool ParseInt64(std::string_view sv, int64_t* out);

// Canonical string representation for numbers used in hashing/cross keys
// (avoids trailing zeros like "1.000000" -> "1").
std::string FormatDoubleCanonical(double value);

}  // namespace feature::common
