#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "common/fp16_utils.h"
#include "common/hash_utils.h"
#include "common/string_utils.h"
#include "core/extraction_engine.h"
#include "core/operator_registry.h"
#include "operators/register_all_ops.h"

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

using namespace feature;

void TestHashAndStringUtils() {
  const uint64_t h1 = common::MurmurHash64A("hello_world", 42);
  const uint64_t h2 = common::MurmurHash64A("hello_world", 42);
  const uint64_t h3 = common::MurmurHash64A("hello_world", 43);
  EXPECT_EQ(h1, h2);
  EXPECT_TRUE(h1 != h3);

  const uint64_t b = common::HashToBucket("city:bj", 100, 7, 1);
  EXPECT_TRUE(b >= 1 && b <= 100);

  auto parts = common::SplitString(" a, b ,, c ", ",");
  EXPECT_EQ(parts.size(), 3U);
  EXPECT_EQ(parts[0], "a");
  EXPECT_EQ(parts[1], "b");
  EXPECT_EQ(parts[2], "c");

  EXPECT_EQ(common::FormatDoubleCanonical(42.0), "42");
  EXPECT_EQ(common::FormatDoubleCanonical(-0.0), "0");
}

void TestFp16AndBf16() {
  EXPECT_EQ(common::FloatToFp16(0.0f), 0x0000U);
  EXPECT_EQ(common::FloatToFp16(1.0f), 0x3c00U);
  EXPECT_EQ(common::FloatToFp16(-2.0f), 0xc000U);
  EXPECT_NEAR(common::Fp16ToFloat(common::FloatToFp16(3.14f)), 3.14f, 0.002);
  EXPECT_NEAR(common::Fp16ToFloat(common::FloatToFp16(1e-5f)), 1e-5f, 1e-6);

  // Overflow -> +Inf, NaN -> quiet NaN.
  EXPECT_EQ(common::FloatToFp16(1e10f), 0x7c00U);
  EXPECT_TRUE(std::isnan(common::Fp16ToFloat(common::FloatToFp16(NAN))));

  // BF16 checks.
  EXPECT_EQ(common::FloatToBf16(1.0f), 0x3f80U);
  EXPECT_EQ(common::FloatToBf16(-2.0f), 0xc000U);
  EXPECT_NEAR(common::Bf16ToFloat(common::FloatToBf16(3.14159f)), 3.14159f, 0.02);
  EXPECT_TRUE(std::isnan(common::Bf16ToFloat(common::FloatToBf16(NAN))));
}

void TestAllSingleValueOps() {
  // Prepare a temp vocab file.
  const std::string vocab_path = "/tmp/feature_server_test_vocab.txt";
  {
    std::ofstream ofs(vocab_path);
    ofs << "# comment line\n";
    ofs << "apple\t10\n";
    ofs << "banana 20\n";
    ofs << "cherry\n";
  }

  core::ModelPlanSpec plan_spec;
  plan_spec.model_name = "single_test";

  // 1. raw_identity with linear scaling and squeeze_unit_dim.
  {
    core::FeatureSpec f;
    f.name = "id_scaled";
    f.operator_type = "raw_identity";
    f.inputs = {{core::EntitySource::ITEM, "score"}};
    f.output_dtype = core::ScalarType::FLOAT;
    f.squeeze_unit_dim = true;
    core::RawIdentityParams p;
    p.default_value = -1.0;
    p.apply_linear = true;
    p.scale = 2.0;
    p.offset = 1.0;
    f.params = p;
    plan_spec.features.push_back(f);
  }
  // 2. numeric_transform ZSCORE + clip.
  {
    core::FeatureSpec f;
    f.name = "price_z";
    f.operator_type = "numeric_transform";
    f.inputs = {{core::EntitySource::ITEM, "price"}};
    f.output_dtype = core::ScalarType::FLOAT;
    core::NumericTransformParams p;
    p.transform = core::NumericTransformType::ZSCORE;
    p.mean = 100.0;
    p.std = 20.0;
    p.has_clip_min = true;
    p.clip_min = -2.0;
    p.has_clip_max = true;
    p.clip_max = 2.0;
    f.params = p;
    plan_spec.features.push_back(f);
  }
  // 3. numeric_transform SIGNED_LOG1P.
  {
    core::FeatureSpec f;
    f.name = "delta_slog";
    f.operator_type = "numeric_transform";
    f.inputs = {{core::EntitySource::ITEM, "delta"}};
    f.output_dtype = core::ScalarType::FLOAT;
    core::NumericTransformParams p;
    p.transform = core::NumericTransformType::SIGNED_LOG1P;
    f.params = p;
    plan_spec.features.push_back(f);
  }
  // 4. bucketize (id) & one_hot.
  {
    core::FeatureSpec f;
    f.name = "age_bucket";
    f.operator_type = "bucketize";
    f.inputs = {{core::EntitySource::USER, "age"}};
    f.output_dtype = core::ScalarType::INT64;
    core::BucketizeParams p;
    p.boundaries = {18.0, 30.0, 50.0};
    p.missing_to_zero_bucket = true;
    f.params = p;
    plan_spec.features.push_back(f);

    f.name = "age_onehot";
    f.output_dtype = core::ScalarType::FLOAT;
    p.one_hot = true;
    f.params = p;
    plan_spec.features.push_back(f);
  }
  // 5. hash_bucket.
  {
    core::FeatureSpec f;
    f.name = "city_hash";
    f.operator_type = "hash_bucket";
    f.inputs = {{core::EntitySource::USER, "city"}};
    f.output_dtype = core::ScalarType::INT64;
    core::HashBucketParams p;
    p.num_buckets = 500;
    p.seed = 11;
    p.id_offset = 1;
    p.missing_id = 0;
    p.prefix = "c";
    f.params = p;
    plan_spec.features.push_back(f);
  }
  // 6. vocab_lookup with file & hash_oov.
  {
    core::FeatureSpec f;
    f.name = "brand_id";
    f.operator_type = "vocab_lookup";
    f.inputs = {{core::EntitySource::ITEM, "brand"}};
    f.output_dtype = core::ScalarType::INT64;
    core::VocabLookupParams p;
    p.vocab_file = vocab_path;
    p.missing_id = 0;
    p.hash_oov = true;
    p.oov_buckets = 50;
    p.oov_bucket_offset = 100;
    f.params = p;
    plan_spec.features.push_back(f);
  }

  std::shared_ptr<core::CompiledModelPlan> plan;
  std::string err;
  EXPECT_TRUE(core::ExtractionEngine::CompileModel(plan_spec, &plan, &err));
  if (!plan) {
    std::cerr << err << std::endl;
    return;
  }

  core::EntityRecord item0;
  item0.id = "i0";
  item0.features["score"].data = 3.5;
  item0.features["price"].data = 200.0;  // z=5 -> clipped to 2.0
  item0.features["delta"].data = -9.0;   // -log(10)
  item0.features["brand"].data = std::string("apple");

  core::EntityRecord item1;
  item1.id = "i1";
  item1.features["price"].data = 80.0;  // z=-1.0
  item1.features["brand"].data = std::string("unknown_brand");

  core::EntityRecord user;
  user.id = "u0";
  user.features["age"].data = 30;
  user.features["city"].data = std::string("beijing");

  std::vector<core::FeatureTensor> outs;
  EXPECT_TRUE(core::ExtractionEngine::Extract(
      *plan, {&item0, &item1, nullptr}, &user, nullptr, &outs, &err));
  EXPECT_EQ(outs.size(), 7U);

  auto find = [&](const std::string& name) -> const core::FeatureTensor* {
    for (const auto& t : outs) {
      if (t.name == name) return &t;
    }
    return nullptr;
  };

  const auto* id_scaled = find("id_scaled");
  EXPECT_TRUE(id_scaled != nullptr);
  EXPECT_EQ(id_scaled->shape.size(), 1U);  // squeezed [3]
  EXPECT_EQ(id_scaled->shape[0], 3);
  EXPECT_NEAR(id_scaled->float_data[0], 8.0, 1e-5);   // 3.5*2+1
  EXPECT_NEAR(id_scaled->float_data[1], -1.0, 1e-5);  // (-1)*2+1
  EXPECT_NEAR(id_scaled->float_data[2], -1.0, 1e-5);  // missing -> default -1 -> *2+1

  const auto* price_z = find("price_z");
  EXPECT_NEAR(price_z->float_data[0], 2.0, 1e-5);
  EXPECT_NEAR(price_z->float_data[1], -1.0, 1e-5);
  EXPECT_NEAR(price_z->float_data[2], 0.0, 1e-5);

  const auto* delta_slog = find("delta_slog");
  EXPECT_NEAR(delta_slog->float_data[0], -std::log1p(9.0), 1e-5);

  const auto* age_bucket = find("age_bucket");
  EXPECT_EQ(age_bucket->int64_data[0], 2);  // upper_bound(30) skips 30 -> index 2

  const auto* age_onehot = find("age_onehot");
  EXPECT_EQ(age_onehot->shape[1], 4);
  EXPECT_NEAR(age_onehot->float_data[2], 1.0, 1e-6);

  const auto* city_hash = find("city_hash");
  EXPECT_EQ(city_hash->int64_data[0],
            static_cast<int64_t>(common::HashToken("c", "beijing", 500, 11, 1)));

  const auto* brand_id = find("brand_id");
  EXPECT_EQ(brand_id->int64_data[0], 10);  // from vocab_file
  EXPECT_TRUE(brand_id->int64_data[1] >= 100 && brand_id->int64_data[1] < 150);
  EXPECT_EQ(brand_id->int64_data[2], 0);  // missing

  std::remove(vocab_path.c_str());
}

void TestAllMultiValueOps() {
  core::ModelPlanSpec plan_spec;
  plan_spec.model_name = "multi_test";

  // 1. multi_hash_bucket (delimiter + dedup + truncate_tail).
  {
    core::FeatureSpec f;
    f.name = "tags_hash";
    f.operator_type = "multi_hash_bucket";
    f.inputs = {{core::EntitySource::ITEM, "tags"}};
    f.output_dtype = core::ScalarType::INT64;
    core::MultiHashBucketParams p;
    p.num_buckets = 1000;
    p.max_length = 3;
    p.id_offset = 1;
    p.pad_id = 0;
    p.delimiter = ",";
    p.deduplicate = true;
    p.truncate_tail = true;
    f.params = p;
    plan_spec.features.push_back(f);
  }
  // 2. multi_vocab_lookup.
  {
    core::FeatureSpec f;
    f.name = "clicks_vocab";
    f.operator_type = "multi_vocab_lookup";
    f.inputs = {{core::EntitySource::ITEM, "clicks"}};
    f.output_dtype = core::ScalarType::INT64;
    core::MultiVocabLookupParams p;
    p.vocab = {{"a", 2}, {"b", 3}};
    p.max_length = 4;
    p.pad_id = 0;
    p.oov_id = 1;
    f.params = p;
    plan_spec.features.push_back(f);
  }
  // 3. multi_hot with count_mode & oov slot.
  {
    core::FeatureSpec f;
    f.name = "cats_hot";
    f.operator_type = "multi_hot";
    f.inputs = {{core::EntitySource::ITEM, "cats"}};
    f.output_dtype = core::ScalarType::FLOAT;
    core::MultiHotParams p;
    p.vocab_tokens = {"x", "y", "z"};
    p.count_mode = true;
    p.include_oov_slot = true;
    f.params = p;
    plan_spec.features.push_back(f);
  }
  // 4. sequence_pool (mean, sum, max, min, count, l2_norm).
  {
    core::FeatureSpec f;
    f.name = "seq_pool";
    f.operator_type = "sequence_pool";
    f.inputs = {{core::EntitySource::ITEM, "seq"}};
    f.output_dtype = core::ScalarType::FLOAT;
    core::SequencePoolParams p;
    p.pool_types = {core::SequencePoolType::MEAN,
                    core::SequencePoolType::SUM,
                    core::SequencePoolType::MAX,
                    core::SequencePoolType::MIN,
                    core::SequencePoolType::COUNT,
                    core::SequencePoolType::L2_NORM};
    f.params = p;
    plan_spec.features.push_back(f);
  }
  // 5. dense_vector with l2_normalize.
  {
    core::FeatureSpec f;
    f.name = "emb";
    f.operator_type = "dense_vector";
    f.inputs = {{core::EntitySource::ITEM, "raw_emb"}};
    f.output_dtype = core::ScalarType::FLOAT;
    core::DenseVectorParams p;
    p.dim = 4;
    p.l2_normalize = true;
    f.params = p;
    plan_spec.features.push_back(f);
  }

  std::shared_ptr<core::CompiledModelPlan> plan;
  std::string err;
  EXPECT_TRUE(core::ExtractionEngine::CompileModel(plan_spec, &plan, &err));

  core::EntityRecord item;
  item.id = "m0";
  item.features["tags"].data = std::string("t1,t2,t1,t3,t4");  // dedup -> t1,t2,t3,t4 -> tail3: t2,t3,t4
  item.features["clicks"].data = std::vector<std::string>{"a", "zzz", "b"};
  item.features["cats"].data = std::vector<std::string>{"x", "x", "z", "oov1"};
  item.features["seq"].data = std::vector<double>{3.0, 4.0};
  item.features["raw_emb"].data = std::vector<float>{3.0f, 4.0f};  // padded to [3,4,0,0] -> [0.6,0.8,0,0]

  std::vector<core::FeatureTensor> outs;
  EXPECT_TRUE(
      core::ExtractionEngine::Extract(*plan, {&item}, nullptr, nullptr, &outs, &err));

  EXPECT_EQ(outs[0].int64_data[0],
            static_cast<int64_t>(common::HashToBucket("t2", 1000, 0, 1)));
  EXPECT_EQ(outs[0].int64_data[2],
            static_cast<int64_t>(common::HashToBucket("t4", 1000, 0, 1)));

  EXPECT_EQ(outs[1].int64_data[0], 2);
  EXPECT_EQ(outs[1].int64_data[1], 1);
  EXPECT_EQ(outs[1].int64_data[2], 3);
  EXPECT_EQ(outs[1].int64_data[3], 0);  // pad

  EXPECT_NEAR(outs[2].float_data[0], 2.0, 1e-6);  // x count=2
  EXPECT_NEAR(outs[2].float_data[1], 0.0, 1e-6);  // y
  EXPECT_NEAR(outs[2].float_data[2], 1.0, 1e-6);  // z
  EXPECT_NEAR(outs[2].float_data[3], 1.0, 1e-6);  // oov

  EXPECT_NEAR(outs[3].float_data[0], 3.5, 1e-5);  // mean
  EXPECT_NEAR(outs[3].float_data[1], 7.0, 1e-5);  // sum
  EXPECT_NEAR(outs[3].float_data[2], 4.0, 1e-5);  // max
  EXPECT_NEAR(outs[3].float_data[3], 3.0, 1e-5);  // min
  EXPECT_NEAR(outs[3].float_data[4], 2.0, 1e-5);  // count
  EXPECT_NEAR(outs[3].float_data[5], 5.0, 1e-5);  // l2_norm

  EXPECT_NEAR(outs[4].float_data[0], 0.6, 1e-5);
  EXPECT_NEAR(outs[4].float_data[1], 0.8, 1e-5);
  EXPECT_NEAR(outs[4].float_data[2], 0.0, 1e-5);
  EXPECT_NEAR(outs[4].float_data[3], 0.0, 1e-5);
}

void TestCrossDagAndGroups() {
  core::ModelPlanSpec plan_spec;
  plan_spec.model_name = "cross_dag_test";

  // Derived intermediate feature intentionally placed AFTER its consumer to test topo sort!
  core::FeatureSpec cross_derived;
  cross_derived.name = "city_x_bucket";
  cross_derived.operator_type = "cross_hash";
  cross_derived.inputs = {{core::EntitySource::USER, "city"},
                          {core::EntitySource::DERIVED, "price_bucket"}};
  cross_derived.output_dtype = core::ScalarType::INT64;
  {
    core::CrossHashParams p;
    p.num_buckets = 10000;
    p.id_offset = 1;
    p.separator = "#";
    p.max_length = 1;
    p.skip_if_any_missing = true;
    cross_derived.params = p;
  }
  plan_spec.features.push_back(cross_derived);

  core::FeatureSpec price_bucket;
  price_bucket.name = "price_bucket";
  price_bucket.operator_type = "bucketize";
  price_bucket.inputs = {{core::EntitySource::ITEM, "price"}};
  price_bucket.output_dtype = core::ScalarType::INT64;
  price_bucket.intermediate_only = true;
  {
    core::BucketizeParams p;
    p.boundaries = {50.0, 100.0};
    price_bucket.params = p;
  }
  plan_spec.features.push_back(price_bucket);

  // Multi x multi cross with max_combinations.
  core::FeatureSpec cross_mm;
  cross_mm.name = "u_x_i_tags";
  cross_mm.operator_type = "cross_hash";
  cross_mm.inputs = {{core::EntitySource::USER, "u_tags"},
                     {core::EntitySource::ITEM, "i_tags"}};
  cross_mm.output_dtype = core::ScalarType::INT64;
  {
    core::CrossHashParams p;
    p.num_buckets = 10000;
    p.id_offset = 1;
    p.max_length = 4;
    p.max_combinations = 3;
    p.delimiter = ",";
    p.deduplicate = true;
    cross_mm.params = p;
  }
  plan_spec.features.push_back(cross_mm);

  // cross_numeric cosine & ratio_diff.
  core::FeatureSpec cos_f;
  cos_f.name = "emb_cos";
  cos_f.operator_type = "cross_numeric";
  cos_f.inputs = {{core::EntitySource::USER, "u_emb"},
                  {core::EntitySource::ITEM, "i_emb"}};
  cos_f.output_dtype = core::ScalarType::FLOAT;
  {
    core::CrossNumericParams p;
    p.op = core::CrossNumericOpType::COSINE_SIMILARITY;
    cos_f.params = p;
  }
  plan_spec.features.push_back(cos_f);

  // cross_set_intersect jaccard & intersect_hash_ids.
  core::FeatureSpec jac_f;
  jac_f.name = "tag_jaccard";
  jac_f.operator_type = "cross_set_intersect";
  jac_f.inputs = {{core::EntitySource::USER, "u_tags"},
                  {core::EntitySource::ITEM, "i_tags"}};
  jac_f.output_dtype = core::ScalarType::FLOAT;
  {
    core::CrossSetIntersectParams p;
    p.mode = core::CrossSetMode::JACCARD;
    p.delimiter = ",";
    jac_f.params = p;
  }
  plan_spec.features.push_back(jac_f);

  core::FeatureSpec inter_f;
  inter_f.name = "tag_inter_ids";
  inter_f.operator_type = "cross_set_intersect";
  inter_f.inputs = {{core::EntitySource::USER, "u_tags"},
                    {core::EntitySource::ITEM, "i_tags"}};
  inter_f.output_dtype = core::ScalarType::INT64;
  {
    core::CrossSetIntersectParams p;
    p.mode = core::CrossSetMode::INTERSECT_HASH_IDS;
    p.delimiter = ",";
    p.max_length = 3;
    p.num_buckets = 1000;
    p.id_offset = 1;
    p.pad_id = 0;
    inter_f.params = p;
  }
  plan_spec.features.push_back(inter_f);

  // Tensor group concatenating emb_cos + tag_jaccard -> [B, 2].
  core::TensorGroupSpec grp;
  grp.name = "dense_group";
  grp.feature_names = {"emb_cos", "tag_jaccard"};
  grp.output_dtype = core::ScalarType::FLOAT;
  plan_spec.tensor_groups.push_back(grp);

  std::shared_ptr<core::CompiledModelPlan> plan;
  std::string err;
  EXPECT_TRUE(core::ExtractionEngine::CompileModel(plan_spec, &plan, &err));
  if (!plan) {
    std::cerr << err << std::endl;
    return;
  }

  // Verify derived raw feature requirements.
  EXPECT_EQ(plan->required_item_features.size(), 3U);  // i_emb, i_tags, price
  EXPECT_EQ(plan->required_user_features.size(), 3U);  // city, u_emb, u_tags

  core::EntityRecord user;
  user.id = "u1";
  user.features["city"].data = std::string("sh");
  user.features["u_tags"].data = std::string("a,b");
  user.features["u_emb"].data = std::vector<float>{1.0f, 0.0f};

  core::EntityRecord item;
  item.id = "i1";
  item.features["price"].data = 75.0;  // bucket 1
  item.features["i_tags"].data = std::string("b,c");
  item.features["i_emb"].data = std::vector<float>{0.0f, 2.0f};

  std::vector<core::FeatureTensor> outs;
  EXPECT_TRUE(
      core::ExtractionEngine::Extract(*plan, {&item}, &user, nullptr, &outs, &err));

  auto find = [&](const std::string& name) -> const core::FeatureTensor* {
    for (const auto& t : outs) {
      if (t.name == name) return &t;
    }
    return nullptr;
  };

  // intermediate_only & group members must NOT appear as standalone outputs.
  EXPECT_TRUE(find("price_bucket") == nullptr);
  EXPECT_TRUE(find("emb_cos") == nullptr);
  EXPECT_TRUE(find("tag_jaccard") == nullptr);

  const auto* cb = find("city_x_bucket");
  EXPECT_TRUE(cb != nullptr);
  EXPECT_EQ(cb->int64_data[0],
            static_cast<int64_t>(common::HashToBucket("sh#1", 10000, 0, 1)));

  const auto* mm = find("u_x_i_tags");
  EXPECT_TRUE(mm != nullptr);
  EXPECT_EQ(mm->shape[1], 4);
  EXPECT_TRUE(mm->int64_data[0] != 0);
  EXPECT_TRUE(mm->int64_data[2] != 0);
  EXPECT_EQ(mm->int64_data[3], 0);  // capped by max_combinations=3 -> pad

  const auto* inter = find("tag_inter_ids");
  EXPECT_TRUE(inter != nullptr);
  EXPECT_EQ(inter->int64_data[0],
            static_cast<int64_t>(common::HashToBucket("b", 1000, 0, 1)));
  EXPECT_EQ(inter->int64_data[1], 0);

  const auto* dense = find("dense_group");
  EXPECT_TRUE(dense != nullptr);
  EXPECT_EQ(dense->shape[0], 1);
  EXPECT_EQ(dense->shape[1], 2);
  EXPECT_NEAR(dense->float_data[0], 0.0, 1e-5);        // orthogonal
  EXPECT_NEAR(dense->float_data[1], 1.0 / 3.0, 1e-5);  // |{b}| / |{a,b,c}|
}

void TestCycleDetection() {
  core::ModelPlanSpec bad;
  bad.model_name = "cycle_model";

  core::FeatureSpec a;
  a.name = "a";
  a.operator_type = "raw_identity";
  a.inputs = {{core::EntitySource::DERIVED, "b"}};
  a.output_dtype = core::ScalarType::FLOAT;

  core::FeatureSpec b;
  b.name = "b";
  b.operator_type = "raw_identity";
  b.inputs = {{core::EntitySource::DERIVED, "a"}};
  b.output_dtype = core::ScalarType::FLOAT;

  bad.features = {a, b};

  std::shared_ptr<core::CompiledModelPlan> plan;
  std::string err;
  EXPECT_TRUE(!core::ExtractionEngine::CompileModel(bad, &plan, &err));
  EXPECT_TRUE(err.find("cycle") != std::string::npos);
}

}  // namespace

int main() {
  ops::RegisterAllBuiltinOperators();
  EXPECT_EQ(core::OperatorRegistry::Instance().RegisteredTypes().size(), 13U);

  TestHashAndStringUtils();
  TestFp16AndBf16();
  TestAllSingleValueOps();
  TestAllMultiValueOps();
  TestCrossDagAndGroups();
  TestCycleDetection();

  if (g_failed == 0) {
    std::cout << "ALL CORE OPERATOR TESTS PASSED" << std::endl;
    return 0;
  }
  std::cerr << "FAILED TESTS: " << g_failed << std::endl;
  return 1;
}
