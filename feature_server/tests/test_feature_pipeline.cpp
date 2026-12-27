#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>

#include "adapter/config_compiler.h"
#include "client/mock_material_client.h"
#include "common/fp16_utils.h"
#include "core/extraction_engine.h"
#include "operators/register_all_ops.h"
#include "service/feature_pipeline.h"

namespace {

int g_failed = 0;

void Check(bool cond, const char* expr, int line) {
  if (!cond) {
    std::cerr << "FAIL line " << line << ": " << expr << std::endl;
    ++g_failed;
  }
}

void CheckNear(double actual, double expected, double tol, int line) {
  if (std::fabs(actual - expected) > tol) {
    std::cerr << "FAIL line " << line << ": actual=" << actual
              << " expected=" << expected << " tol=" << tol << std::endl;
    ++g_failed;
  }
}

#define EXPECT_TRUE(expr) Check((expr), #expr, __LINE__)
#define EXPECT_EQ(a, b) Check(((a) == (b)), #a " == " #b, __LINE__)
#define EXPECT_NEAR(a, b, tol) CheckNear((a), (b), (tol), __LINE__)

const inference::ModelInferRequest::InferInputTensor* FindInput(
    const inference::ModelInferRequest& req,
    const std::string& name,
    int* out_index = nullptr) {
  for (int i = 0; i < req.inputs_size(); ++i) {
    if (req.inputs(i).name() == name) {
      if (out_index != nullptr) {
        *out_index = i;
      }
      return &req.inputs(i);
    }
  }
  return nullptr;
}

void TestCtrDeepFmEndToEnd() {
  auto mock = std::make_shared<feature::client::MockMaterialClient>();

  // User record.
  material::MaterialItem user;
  user.set_id("u100");
  (*user.mutable_features())["age"].set_int32_val(28);
  (*user.mutable_features())["city"].set_string_val("beijing");
  (*user.mutable_features())["avg_spend"].set_double_val(100.0);
  (*user.mutable_features())["interests"].set_string_val("tech,gaming,music");
  {
    auto* clicks = (*user.mutable_features())["recent_clicks"].mutable_string_list();
    clicks->add_values("item_a");
    clicks->add_values("item_x");
    clicks->add_values("item_b");
  }
  {
    auto* uemb = (*user.mutable_features())["user_emb"].mutable_float_list();
    uemb->add_values(1.0f);
    uemb->add_values(0.0f);
    uemb->add_values(0.0f);
    uemb->add_values(0.0f);
  }
  mock->PutItem("user", user);

  // Item 1 record.
  material::MaterialItem item1;
  item1.set_id("i1");
  (*item1.mutable_features())["price"].set_double_val(150.0);
  (*item1.mutable_features())["ctr_30d"].set_double_val(0.15);
  (*item1.mutable_features())["brand"].set_string_val("apple");
  (*item1.mutable_features())["tags"].set_string_val("tech,phone,gaming");
  (*item1.mutable_features())["categories"].set_string_val("phone,unknown_cat");
  {
    auto* hs = (*item1.mutable_features())["hist_scores"].mutable_float_list();
    hs->add_values(0.2f);
    hs->add_values(0.8f);
  }
  {
    auto* emb = (*item1.mutable_features())["item_emb"].mutable_float_list();
    emb->add_values(3.0f);
    emb->add_values(4.0f);
    emb->add_values(0.0f);
    emb->add_values(0.0f);
  }
  mock->PutItem("item", item1);

  feature::ServerConfig server_cfg;
  server_cfg.mutable_service()->set_max_items_per_request(100);
  server_cfg.mutable_service()->set_default_item_namespace("item");
  server_cfg.mutable_service()->set_default_user_namespace("user");
  server_cfg.add_model_config_files(
      std::string(FEATURE_SERVER_SOURCE_DIR) + "/conf/models/ctr_deepfm.pb_txt");

  feature::service::FeaturePipeline pipeline(server_cfg, mock);
  std::string err;
  EXPECT_TRUE(pipeline.Init(&err));
  if (!err.empty()) {
    std::cerr << err << std::endl;
    return;
  }

  feature::ExtractFeatureRequest req;
  req.set_trace_id("trace-123");
  req.set_model_name("ctr_deepfm");
  req.set_user_id("u100");
  req.add_item_ids("i1");
  req.add_item_ids("i_missing");

  feature::ExtractFeatureResponse resp;
  const auto status = pipeline.Extract(req, &resp);
  EXPECT_TRUE(status.ok());
  EXPECT_EQ(resp.missing_item_ids_size(), 1);
  EXPECT_EQ(resp.missing_item_ids(0), "i_missing");
  EXPECT_EQ(resp.item_ids_size(), 2);  // FILL_DEFAULT keeps batch aligned
  EXPECT_TRUE(resp.stats().user_found());

  const auto& infer = resp.infer_request();
  EXPECT_EQ(infer.model_name(), "ctr_deepfm");
  EXPECT_EQ(infer.model_version(), 20261227ULL);
  EXPECT_EQ(infer.id(), "trace-123");
  EXPECT_EQ(infer.raw_input_contents_size(), 0);  // typed contents mode

  // intermediate_only & grouped features must be omitted from ModelInferRequest.
  EXPECT_TRUE(FindInput(infer, "item_price_bucket") == nullptr);
  EXPECT_TRUE(FindInput(infer, "item_price_zscore") == nullptr);

  const auto* age_bucket = FindInput(infer, "user_age_bucket");
  EXPECT_TRUE(age_bucket != nullptr);
  EXPECT_EQ(age_bucket->datatype(), inference::DT_INT64);
  EXPECT_EQ(age_bucket->shape_size(), 1);  // squeeze_unit_dim: true
  EXPECT_EQ(age_bucket->shape(0), 2);
  EXPECT_EQ(age_bucket->contents().int64_contents(0), 2);

  const auto* dense = FindInput(infer, "dense_features");
  EXPECT_TRUE(dense != nullptr);
  EXPECT_EQ(dense->datatype(), inference::DT_FLOAT);
  EXPECT_EQ(dense->shape(0), 2);
  EXPECT_EQ(dense->shape(1), 8);
  // Row 0: zscore=1.0, log1p(0.15), pool=(0.5, 0.8, 2.0), ratio=0.5, cos=0.6, jaccard=2/4=0.5
  EXPECT_NEAR(dense->contents().fp32_contents(0), 1.0, 1e-4);
  EXPECT_NEAR(dense->contents().fp32_contents(1), std::log1p(0.15), 1e-4);
  EXPECT_NEAR(dense->contents().fp32_contents(2), 0.5, 1e-4);
  EXPECT_NEAR(dense->contents().fp32_contents(3), 0.8, 1e-4);
  EXPECT_NEAR(dense->contents().fp32_contents(4), 2.0, 1e-4);
  EXPECT_NEAR(dense->contents().fp32_contents(5), 0.5, 1e-4);
  EXPECT_NEAR(dense->contents().fp32_contents(6), 0.6, 1e-4);
  EXPECT_NEAR(dense->contents().fp32_contents(7), 0.5, 1e-4);

  // Verify raw_input_contents override.
  req.set_use_raw_input_contents(true);
  feature::ExtractFeatureResponse raw_resp;
  EXPECT_TRUE(pipeline.Extract(req, &raw_resp).ok());
  EXPECT_EQ(raw_resp.infer_request().raw_input_contents_size(),
            raw_resp.infer_request().inputs_size());
}

void TestFp16AutoRawPacking() {
  feature::ops::RegisterAllBuiltinOperators();
  auto mock = std::make_shared<feature::client::MockMaterialClient>();
  material::MaterialItem item;
  item.set_id("i1");
  (*item.mutable_features())["x"].set_float_val(1.5f);
  mock->PutItem("item", item);

  feature::core::ModelPlanSpec spec;
  spec.model_name = "fp16_model";
  spec.item_namespace = "item";
  spec.user_namespace = "user";
  {
    feature::core::FeatureSpec f;
    f.name = "x_fp16";
    f.operator_type = "raw_identity";
    f.inputs = {{feature::core::EntitySource::ITEM, "x"}};
    f.output_dtype = feature::core::ScalarType::FP16;
    spec.features.push_back(f);
  }
  {
    feature::core::FeatureSpec f;
    f.name = "x_i64";
    f.operator_type = "raw_identity";
    f.inputs = {{feature::core::EntitySource::ITEM, "x"}};
    f.output_dtype = feature::core::ScalarType::INT64;
    spec.features.push_back(f);
  }

  std::shared_ptr<feature::core::CompiledModelPlan> plan;
  std::string err;
  EXPECT_TRUE(feature::core::ExtractionEngine::CompileModel(spec, &plan, &err));
  EXPECT_TRUE(plan->requires_raw_input_contents);

  feature::ServerConfig cfg;
  feature::service::FeaturePipeline pipeline(cfg, mock);
  auto catalog = std::make_shared<feature::adapter::ModelCatalog>();
  (*catalog)[plan->model_name] = plan;
  pipeline.SetCatalog(catalog);

  feature::ExtractFeatureRequest req;
  req.set_model_name("fp16_model");
  req.add_item_ids("i1");

  feature::ExtractFeatureResponse resp;
  EXPECT_TRUE(pipeline.Extract(req, &resp).ok());
  const auto& infer = resp.infer_request();
  EXPECT_EQ(infer.raw_input_contents_size(), 2);

  int idx = -1;
  const auto* t_fp16 = FindInput(infer, "x_fp16", &idx);
  EXPECT_TRUE(t_fp16 != nullptr && idx >= 0);
  EXPECT_EQ(t_fp16->datatype(), inference::DT_FP16);
  EXPECT_EQ(infer.raw_input_contents(idx).size(), 2U);
  uint16_t bits = 0;
  std::memcpy(&bits, infer.raw_input_contents(idx).data(), sizeof(bits));
  EXPECT_NEAR(feature::common::Fp16ToFloat(bits), 1.5f, 1e-3);
}

}  // namespace

int main() {
  TestCtrDeepFmEndToEnd();
  TestFp16AutoRawPacking();

  if (g_failed == 0) {
    std::cout << "ALL FEATURE PIPELINE TESTS PASSED" << std::endl;
    return 0;
  }
  std::cerr << "FAILED TESTS: " << g_failed << std::endl;
  return 1;
}
