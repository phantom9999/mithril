#pragma once

namespace feature::ops {

// Explicitly registers all 13 built-in feature operators into OperatorRegistry.
// Safe to call multiple times (guarded by std::call_once).
void RegisterAllBuiltinOperators();

}  // namespace feature::ops
