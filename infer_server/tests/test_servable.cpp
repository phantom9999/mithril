#define BOOST_TEST_MODULE torch
#ifndef BAZEL_BUILD
#define BOOST_TEST_DYN_LINK
#endif
#include <boost/test/unit_test.hpp>

#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <glog/logging.h>
#include <google/protobuf/util/json_util.h>

#include "kserve_predict_v2.pb.h"
#include "mock.pb.h"
#include "model/predict_context.h"
#include "model_spec.pb.h"
#include "servables/aoti_servable.h"
#include "servables/feature_checker.h"
#include "servables/servable.h"
#include "servables/torch_servable.h"

namespace {

bool ReadRequest(const std::string& filename, torch::serving::MockRequest* mock_request) {
  std::ifstream reader(filename);
  if (!reader.is_open()) {
    LOG(WARNING) << filename << " not found";
    return false;
  }
  std::string content((std::istreambuf_iterator<char>(reader)), std::istreambuf_iterator<char>());
  auto status = google::protobuf::util::JsonStringToMessage(content, mock_request);
  if (!status.ok()) {
    LOG(WARNING) << status.message();
    return false;
  }
  return true;
}

void Trans(const torch::serving::MockRequest& mock_request, inference::ModelInferRequest* request) {
  auto* tensor_proto = request->add_inputs();
  tensor_proto->set_name("img");
  tensor_proto->set_datatype(inference::DT_FLOAT);
  tensor_proto->mutable_shape()->Add(mock_request.shape().begin(), mock_request.shape().end());
  tensor_proto->mutable_contents()->mutable_fp32_contents()->Add(
      mock_request.data().begin(), mock_request.data().end());
}

}  // namespace

BOOST_AUTO_TEST_CASE(feature_checker_validation) {
  inference::ModelSpec spec;
  auto* f1 = spec.add_feature_specs();
  f1->set_name("x");
  f1->set_dtype(inference::DT_FLOAT);
  f1->add_shape(-1);  // dynamic length

  auto* f2 = spec.add_feature_specs();
  f2->set_name("mask");
  f2->set_dtype(inference::DT_BOOL);
  f2->add_shape(2);

  auto compiled = torch::serving::CompiledModelSpec::Build(spec);
  torch::serving::FeatureChecker checker;

  // Valid typed request with dynamic dim + DT_BOOL.
  inference::ModelInferRequest req;
  auto* i1 = req.add_inputs();
  i1->set_name("x");
  i1->set_datatype(inference::DT_FLOAT);
  i1->add_shape(2);
  i1->add_shape(3);
  for (int i = 0; i < 6; ++i) {
    i1->mutable_contents()->add_fp32_contents(static_cast<float>(i));
  }
  auto* i2 = req.add_inputs();
  i2->set_name("mask");
  i2->set_datatype(inference::DT_BOOL);
  i2->add_shape(2);
  i2->add_shape(2);
  for (int i = 0; i < 4; ++i) {
    i2->mutable_contents()->add_bool_contents(true);
  }
  BOOST_CHECK(checker.Check(req, compiled).Ok());

  // Duplicate feature name must fail.
  inference::ModelInferRequest dup_req = req;
  dup_req.mutable_inputs(1)->set_name("x");
  BOOST_CHECK(!checker.Check(dup_req, compiled).Ok());

  // Valid raw_input_contents request.
  inference::ModelInferRequest raw_req;
  auto* r1 = raw_req.add_inputs();
  r1->set_name("x");
  r1->set_datatype(inference::DT_FLOAT);
  r1->add_shape(1);
  r1->add_shape(4);
  std::vector<float> fvals = {1.0f, 2.0f, 3.0f, 4.0f};
  raw_req.add_raw_input_contents(reinterpret_cast<const char*>(fvals.data()), fvals.size() * sizeof(float));

  auto* r2 = raw_req.add_inputs();
  r2->set_name("mask");
  r2->set_datatype(inference::DT_BOOL);
  r2->add_shape(1);
  r2->add_shape(2);
  bool bvals[2] = {true, false};
  raw_req.add_raw_input_contents(reinterpret_cast<const char*>(bvals), sizeof(bvals));
  BOOST_CHECK(checker.Check(raw_req, compiled).Ok());

  // Wrong raw byte count must fail.
  raw_req.set_raw_input_contents(0, "bad");
  BOOST_CHECK(!checker.Check(raw_req, compiled).Ok());
}

BOOST_AUTO_TEST_CASE(torchscript_servable) {
  std::string path = "../data/model_1/20220101";
  torch::serving::TorchServable servable;
  BOOST_REQUIRE(servable.Init(path));
  BOOST_CHECK_EQUAL(servable.GetBackendName(), "torchscript");
  BOOST_CHECK_EQUAL(servable.GetVersion(), 20220101u);

  std::string filename = "../../example/request_2.json";
  torch::serving::MockRequest mock_request;
  BOOST_REQUIRE(ReadRequest(filename, &mock_request));

  inference::ModelInferRequest request;
  inference::ModelInferResponse response;
  Trans(mock_request, &request);

  auto context = std::make_shared<torch::serving::PredictContext>(&request, &response);
  BOOST_REQUIRE(servable.Predict(context).Ok());
  BOOST_CHECK_EQUAL(response.outputs_size(), 1);
  BOOST_CHECK_EQUAL(response.model_version(), 20220101u);
  LOG(INFO) << "expect " << mock_request.result();
  LOG(INFO) << response.DebugString();
  LOG(INFO) << context->time_state_.ToString();
}

#ifdef ENABLE_AOTI
BOOST_AUTO_TEST_CASE(aoti_servable_missing_dir) {
  torch::serving::AotiServable servable;
  BOOST_CHECK_EQUAL(servable.GetBackendName(), "aoti");
  BOOST_CHECK(!servable.Init("../data/nonexistent_aoti/20260101"));
}
#endif
