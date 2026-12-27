#define BOOST_TEST_MODULE pools_and_profiler
#ifndef BAZEL_BUILD
#define BOOST_TEST_DYN_LINK
#endif
#include <boost/test/unit_test.hpp>

#include <cstring>
#include <fstream>
#include <memory>
#include <string>

#include "kserve_predict_v2.pb.h"
#include "model/predict_context.h"
#include "profile/profiler.h"
#include "servables/custom_op_registry.h"
#include "utils/buffer_pool.h"
#include "utils/object_pool.h"

namespace {
struct DummyObj {
  int val{0};
  void Reset() { val = 0; }
};
}  // namespace

BOOST_AUTO_TEST_CASE(object_pool_reuse) {
  torch::serving::ObjectPool<DummyObj> pool(4);
  {
    auto p1 = pool.Acquire();
    p1->val = 42;
    BOOST_CHECK_EQUAL(pool.Misses(), 1u);
    BOOST_CHECK_EQUAL(pool.Hits(), 0u);
  }
  // Returned object must be reset and reused.
  BOOST_CHECK_EQUAL(pool.Size(), 1u);
  auto p2 = pool.Acquire();
  BOOST_CHECK_EQUAL(p2->val, 0);
  BOOST_CHECK_EQUAL(pool.Hits(), 1u);
}

BOOST_AUTO_TEST_CASE(host_buffer_pool_reuse_and_clear) {
  torch::serving::HostBufferPool pool(1024 * 1024);
  void* first_ptr = nullptr;
  {
    auto buf = pool.Acquire(5000, /*pinned=*/false);
    BOOST_REQUIRE(buf != nullptr);
    first_ptr = buf.get();
    std::memset(first_ptr, 0xAB, 5000);
  }
  auto stats_after_return = pool.Stats();
  BOOST_CHECK_EQUAL(stats_after_return.cached_bytes, 8192u);  // rounded up to 8 KB bucket

  auto buf2 = pool.Acquire(6000, /*pinned=*/false);
  BOOST_REQUIRE(buf2 != nullptr);
  BOOST_CHECK_EQUAL(buf2.get(), first_ptr);
  BOOST_CHECK_EQUAL(pool.Stats().hits, 1u);

  pool.Clear();
  BOOST_CHECK_EQUAL(pool.Stats().cached_bytes, 0u);
}

BOOST_AUTO_TEST_CASE(predict_context_pool_acquire) {
  inference::ModelInferRequest req;
  inference::ModelInferResponse resp;
  auto ctx = torch::serving::PredictContext::Acquire(&req, &resp);
  BOOST_REQUIRE(ctx != nullptr);
  BOOST_CHECK(ctx->Check());
  BOOST_CHECK(ctx->time_state_.start_us > 0);
}

BOOST_AUTO_TEST_CASE(profile_manager_cpu_trace_lifecycle) {
  auto& mgr = torch::serving::ProfileManager::Global();
  const std::string out_path = "/tmp/infer_server_unit_test_trace.json";
  torch::serving::ProfileStartOptions opts;
  opts.target = inference::PROFILE_TARGET_CPU;
  opts.output_path = out_path;
  opts.max_duration_sec = 10;

  auto start_res = mgr.StartProfile(opts);
  BOOST_REQUIRE(start_res.started);

  {
    torch::serving::ScopedTraceSpan span("unit_test.Span", "test", "{\"k\":\"v\"}");
    (void)span;
  }

  inference::GetProfileStatusResponse status;
  mgr.GetStatus(&status);
  BOOST_CHECK(status.cpu_gpu_profiling());

  auto stop_res = mgr.StopProfile(inference::PROFILE_TARGET_CPU);
  BOOST_REQUIRE(stop_res.stopped);
  BOOST_CHECK_GE(stop_res.recorded_events, 1u);
  BOOST_REQUIRE(!stop_res.output_files.empty());

  std::ifstream ifs(out_path);
  BOOST_REQUIRE(ifs.is_open());
  std::string json((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  BOOST_CHECK(json.find("unit_test.Span") != std::string::npos);

  mgr.Shutdown();
}

BOOST_AUTO_TEST_CASE(custom_op_registry_missing_lib) {
  auto& reg = torch::serving::CustomOpRegistry::Global();
  std::string err;
  BOOST_CHECK(!reg.LoadLibrary("/tmp/definitely_missing_custom_op.so", &err));
  BOOST_CHECK(!err.empty());
}
