#define BOOST_TEST_MODULE torch_batch
#ifndef BAZEL_BUILD
#define BOOST_TEST_DYN_LINK
#endif
#include <boost/test/unit_test.hpp>

#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "batch/batch_servable.h"
#include "batch/shared_batch_scheduler.h"
#include "batch_config.pb.h"
#include "kserve_predict_v2.pb.h"
#include "model/predict_context.h"
#include "model_spec.pb.h"
#include "servables/feature_checker.h"
#include "servables/servable.h"

namespace {

class MockServable : public torch::serving::IServable {
 public:
  MockServable() {
    auto* f = spec_.add_feature_specs();
    f->set_name("x");
    f->set_dtype(inference::DT_FLOAT);
    f->add_shape(2);
    auto* o = spec_.add_output_specs();
    o->set_name("y");
    o->set_dtype(inference::DT_FLOAT);
    o->add_shape(2);
    compiled_ = torch::serving::CompiledModelSpec::Build(spec_);
  }

  bool Init(const std::string& /*path*/) override { return true; }

  torch::serving::PredictStatus PredictWithoutCheck(
      const std::shared_ptr<torch::serving::PredictContext>& ctx) override {
    return PredictBatch({ctx}, 0, false);
  }

  torch::serving::PredictStatus PredictBatch(
      const std::vector<std::shared_ptr<torch::serving::PredictContext>>& contexts,
      uint32_t padded_batch_size,
      bool /*pad_variable_length_inputs*/) override {
    if (delay_ms_ > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms_));
    }
    size_t total_items = 0;
    for (const auto& ctx : contexts) {
      const auto& in = ctx->request_->inputs(0);
      const int64_t items = in.shape(0);
      total_items += static_cast<size_t>(items);

      auto* out = ctx->response_->add_outputs();
      out->set_name("y");
      out->set_datatype(inference::DT_FLOAT);
      out->add_shape(items);
      out->add_shape(2);
      for (int i = 0; i < in.contents().fp32_contents_size(); ++i) {
        out->mutable_contents()->add_fp32_contents(in.contents().fp32_contents(i) * 2.0f);
      }
      ctx->response_->set_model_name(ctx->request_->model_name());
      ctx->response_->set_model_version(1);
    }

    std::lock_guard<std::mutex> lock(mu_);
    recorded_batch_sizes_.push_back(total_items);
    recorded_padded_sizes_.push_back(padded_batch_size);
    return {torch::serving::PredictStatus::OK};
  }

  const std::string& GetLabel() const override { return label_; }
  const inference::ModelSpec& GetSpec() const override { return spec_; }
  const torch::serving::CompiledModelSpec& GetCompiledSpec() const override { return compiled_; }
  torch::serving::ModelVersion GetVersion() const override { return 1; }
  std::string GetBackendName() const override { return "mock"; }

  void SetDelayMs(int ms) { delay_ms_ = ms; }

  std::vector<size_t> GetRecordedBatchSizes() {
    std::lock_guard<std::mutex> lock(mu_);
    return recorded_batch_sizes_;
  }

  std::vector<uint32_t> GetRecordedPaddedSizes() {
    std::lock_guard<std::mutex> lock(mu_);
    return recorded_padded_sizes_;
  }

 private:
  inference::ModelSpec spec_;
  torch::serving::CompiledModelSpec compiled_;
  std::string label_{"stable"};
  int delay_ms_{0};
  std::mutex mu_;
  std::vector<size_t> recorded_batch_sizes_;
  std::vector<uint32_t> recorded_padded_sizes_;
};

inference::ModelInferRequest MakeRequest(int64_t batch_size, float start_val) {
  inference::ModelInferRequest req;
  req.set_model_name("mock");
  auto* in = req.add_inputs();
  in->set_name("x");
  in->set_datatype(inference::DT_FLOAT);
  in->add_shape(batch_size);
  in->add_shape(2);
  for (int64_t i = 0; i < batch_size * 2; ++i) {
    in->mutable_contents()->add_fp32_contents(start_val + static_cast<float>(i));
  }
  return req;
}

}  // namespace

BOOST_AUTO_TEST_CASE(batch_formation_and_allowed_sizes) {
  torch::serving::BatchConfig cfg;
  cfg.set_enable(true);
  cfg.set_max_batch_size(4);
  cfg.set_batch_timeout_micros(50000);
  cfg.set_max_enqueued_batches(16);
  cfg.set_num_batch_threads(1);
  cfg.add_allowed_batch_sizes(2);
  cfg.add_allowed_batch_sizes(4);

  auto scheduler = std::make_shared<torch::serving::SharedBatchScheduler>(cfg);
  auto opts = torch::serving::BatchQueueOptions::FromConfig(cfg, "mock");
  auto queue = scheduler->AddQueue(opts);
  auto mock = std::make_shared<MockServable>();
  torch::serving::BatchServable batch_servable(mock, scheduler, queue);

  // Send 4 concurrent single-item requests -> should coalesce into batch of 4.
  std::vector<std::future<bool>> results;
  for (int i = 0; i < 4; ++i) {
    results.push_back(std::async(std::launch::async, [&batch_servable, i]() {
      auto req = MakeRequest(1, static_cast<float>(i * 10));
      inference::ModelInferResponse resp;
      auto ctx = std::make_shared<torch::serving::PredictContext>(&req, &resp);
      auto st = batch_servable.Predict(ctx);
      if (!st.Ok() || resp.outputs_size() != 1) {
        return false;
      }
      const auto& out = resp.outputs(0).contents().fp32_contents();
      return out.size() == 2 &&
             out.Get(0) == static_cast<float>(i * 10) * 2.0f &&
             out.Get(1) == static_cast<float>(i * 10 + 1) * 2.0f;
    }));
  }
  for (auto& fu : results) {
    BOOST_CHECK(fu.get());
  }

  // Send a single request and verify timeout + allowed_batch_sizes padding (1 -> 2).
  auto req = MakeRequest(1, 7.0f);
  inference::ModelInferResponse resp;
  auto ctx = std::make_shared<torch::serving::PredictContext>(&req, &resp);
  auto st = batch_servable.Predict(ctx);
  BOOST_CHECK(st.Ok());
  auto padded = mock->GetRecordedPaddedSizes();
  BOOST_REQUIRE(!padded.empty());
  BOOST_CHECK_EQUAL(padded.back(), 2u);

  scheduler->Stop();
}

BOOST_AUTO_TEST_CASE(large_batch_splitting_and_backpressure) {
  torch::serving::BatchConfig cfg;
  cfg.set_enable(true);
  cfg.set_max_batch_size(2);
  cfg.set_batch_timeout_micros(20000);
  cfg.set_max_enqueued_batches(8);
  cfg.set_num_batch_threads(1);
  cfg.set_enable_large_batch_splitting(true);

  auto scheduler = std::make_shared<torch::serving::SharedBatchScheduler>(cfg);
  auto opts = torch::serving::BatchQueueOptions::FromConfig(cfg, "mock");
  auto queue = scheduler->AddQueue(opts);
  auto mock = std::make_shared<MockServable>();
  torch::serving::BatchServable batch_servable(mock, scheduler, queue);

  // Request with 5 items should be split into chunks of <= 2 and stitched back together.
  auto req = MakeRequest(5, 1.0f);
  inference::ModelInferResponse resp;
  auto ctx = std::make_shared<torch::serving::PredictContext>(&req, &resp);
  BOOST_REQUIRE(batch_servable.Predict(ctx).Ok());
  BOOST_REQUIRE_EQUAL(resp.outputs_size(), 1);
  BOOST_CHECK_EQUAL(resp.outputs(0).shape(0), 5);
  BOOST_REQUIRE_EQUAL(resp.outputs(0).contents().fp32_contents_size(), 10);
  for (int i = 0; i < 10; ++i) {
    BOOST_CHECK_CLOSE(resp.outputs(0).contents().fp32_contents(i), (1.0f + i) * 2.0f, 1e-5);
  }
  for (size_t bs : mock->GetRecordedBatchSizes()) {
    BOOST_CHECK_LE(bs, 2u);
  }

  scheduler->Stop();
}

BOOST_AUTO_TEST_CASE(backpressure_queue_full) {
  torch::serving::BatchConfig cfg;
  cfg.set_enable(true);
  cfg.set_max_batch_size(1);
  cfg.set_batch_timeout_micros(50000);
  cfg.set_max_enqueued_batches(1);
  cfg.set_num_batch_threads(1);

  auto scheduler = std::make_shared<torch::serving::SharedBatchScheduler>(cfg);
  auto opts = torch::serving::BatchQueueOptions::FromConfig(cfg, "mock");
  auto queue = scheduler->AddQueue(opts);
  auto mock = std::make_shared<MockServable>();
  mock->SetDelayMs(100);
  torch::serving::BatchServable batch_servable(mock, scheduler, queue);

  std::atomic<int> queue_full_count{0};
  std::atomic<int> ok_count{0};
  std::vector<std::future<void>> futs;
  for (int i = 0; i < 6; ++i) {
    futs.push_back(std::async(std::launch::async, [&]() {
      auto req = MakeRequest(1, 1.0f);
      inference::ModelInferResponse resp;
      auto ctx = std::make_shared<torch::serving::PredictContext>(&req, &resp);
      auto st = batch_servable.Predict(ctx);
      if (st.Ok()) {
        ++ok_count;
      } else if (st.Code() == torch::serving::PredictStatus::QUEUE_FULL) {
        ++queue_full_count;
      }
    }));
  }
  for (auto& fu : futs) {
    fu.get();
  }
  BOOST_CHECK_GE(ok_count.load(), 1);
  BOOST_CHECK_GE(queue_full_count.load(), 1);

  scheduler->Stop();
}

BOOST_AUTO_TEST_CASE(async_predict_and_large_split) {
  torch::serving::BatchConfig cfg;
  cfg.set_enable(true);
  cfg.set_max_batch_size(2);
  cfg.set_batch_timeout_micros(20000);
  cfg.set_max_enqueued_batches(16);
  cfg.set_num_batch_threads(2);
  cfg.set_enable_large_batch_splitting(true);

  auto scheduler = std::make_shared<torch::serving::SharedBatchScheduler>(cfg);
  auto opts = torch::serving::BatchQueueOptions::FromConfig(cfg, "mock");
  auto queue = scheduler->AddQueue(opts);
  auto mock = std::make_shared<MockServable>();
  torch::serving::BatchServable batch_servable(mock, scheduler, queue);

  // Async callback completion for oversized request (5 items split across chunks of <= 2).
  auto req = MakeRequest(5, 3.0f);
  inference::ModelInferResponse resp;
  auto ctx = torch::serving::PredictContext::Acquire(&req, &resp);
  auto done = std::make_shared<std::promise<torch::serving::PredictStatus>>();
  auto fut = done->get_future();

  batch_servable.PredictAsync(ctx, [done](torch::serving::PredictStatus st) {
    done->set_value(std::move(st));
  });

  auto st = fut.get();
  BOOST_REQUIRE(st.Ok());
  BOOST_REQUIRE_EQUAL(resp.outputs_size(), 1);
  BOOST_CHECK_EQUAL(resp.outputs(0).shape(0), 5);
  BOOST_REQUIRE_EQUAL(resp.outputs(0).contents().fp32_contents_size(), 10);
  for (int i = 0; i < 10; ++i) {
    BOOST_CHECK_CLOSE(resp.outputs(0).contents().fp32_contents(i), (3.0f + i) * 2.0f, 1e-5);
  }

  scheduler->Stop();
}

BOOST_AUTO_TEST_CASE(deadline_shedding_and_cancellation) {
  torch::serving::BatchConfig cfg;
  cfg.set_enable(true);
  cfg.set_max_batch_size(2);
  cfg.set_batch_timeout_micros(50000);
  cfg.set_max_enqueued_batches(8);
  cfg.set_num_batch_threads(1);

  std::atomic<int> shed_count{0};
  auto scheduler = std::make_shared<torch::serving::SharedBatchScheduler>(
      cfg, nullptr, [&](const std::string&, const std::string&) { ++shed_count; });
  auto opts = torch::serving::BatchQueueOptions::FromConfig(cfg, "mock");
  auto queue = scheduler->AddQueue(opts);
  auto mock = std::make_shared<MockServable>();
  torch::serving::BatchServable batch_servable(mock, scheduler, queue);

  // Already expired request must be shed immediately without running PredictBatch.
  auto req = MakeRequest(1, 1.0f);
  inference::ModelInferResponse resp;
  auto expired_ctx = torch::serving::PredictContext::Acquire(&req, &resp);
  expired_ctx->SetDeadline(std::chrono::system_clock::now() - std::chrono::milliseconds(10));
  auto st_exp = batch_servable.Predict(expired_ctx);
  BOOST_CHECK_EQUAL(st_exp.Code(), torch::serving::PredictStatus::DEADLINE_EXCEEDED);

  // Cancelled request must be shed immediately.
  inference::ModelInferResponse resp2;
  auto cancelled_ctx = torch::serving::PredictContext::Acquire(&req, &resp2);
  cancelled_ctx->MarkCancelled();
  auto st_cancel = batch_servable.Predict(cancelled_ctx);
  BOOST_CHECK_EQUAL(st_cancel.Code(), torch::serving::PredictStatus::CANCELLED);

  BOOST_CHECK(mock->GetRecordedBatchSizes().empty());
  scheduler->Stop();
}

BOOST_AUTO_TEST_CASE(sequence_length_bucketing_and_adaptive_timeout) {
  torch::serving::BatchConfig cfg;
  cfg.set_enable(true);
  cfg.set_max_batch_size(4);
  cfg.set_batch_timeout_micros(20000);
  cfg.set_min_batch_timeout_micros(1000);
  cfg.set_enable_adaptive_batching(true);
  cfg.set_max_enqueued_batches(8);
  cfg.set_num_batch_threads(1);
  cfg.add_length_buckets(4);
  cfg.add_length_buckets(16);

  auto opts = torch::serving::BatchQueueOptions::FromConfig(cfg, "mock");
  BOOST_CHECK_EQUAL(opts.SelectLengthBucket(2), 4u);
  BOOST_CHECK_EQUAL(opts.SelectLengthBucket(4), 4u);
  BOOST_CHECK_EQUAL(opts.SelectLengthBucket(10), 16u);
  BOOST_CHECK_GT(opts.SelectLengthBucket(64), 16u);

  torch::serving::ServableQueue queue(opts);
  const uint32_t initial_timeout = queue.EffectiveTimeoutMicros();
  BOOST_CHECK_GE(initial_timeout, 1000u);
  BOOST_CHECK_LE(initial_timeout, 20000u);
  queue.RecordBatchExecuted(4);
  const uint32_t loaded_timeout = queue.EffectiveTimeoutMicros();
  BOOST_CHECK_GE(loaded_timeout, initial_timeout);
}
