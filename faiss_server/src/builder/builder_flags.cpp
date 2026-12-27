#include "builder/builder_flags.h"

#include <gflags/gflags.h>

DEFINE_string(conf, "../conf/builder.pb_txt", "path of config");
DEFINE_uint32(omp_threads, 0, "OpenMP threads for building, 0 uses config/default");
DEFINE_string(device_mode, "", "device mode override: cpu | gpu");
