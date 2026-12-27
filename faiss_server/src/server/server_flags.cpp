#include "server/server_flags.h"

#include <gflags/gflags.h>

DEFINE_uint32(port, 8080, "port");
DEFINE_string(server_config, "../conf/server.pb_txt", "path of server config");
DEFINE_uint32(omp_threads, 0, "OpenMP thread count override; 0 uses config (default 1)");
DEFINE_string(device_mode, "", "device mode override: cpu | gpu");
