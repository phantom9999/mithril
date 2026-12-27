#define BOOST_TEST_MODULE torch
#ifndef BAZEL_BUILD
#define BOOST_TEST_DYN_LINK
#endif
#include <boost/test/unit_test.hpp>

#include <string>
#include <vector>

#include "model/model_manager.h"
#include "model/servable_model.h"
#include "server_config.pb.h"

BOOST_AUTO_TEST_CASE(model_manager_basic_and_labels) {
  torch::serving::ModelManagerConfig config;
  config.set_poll_interval_sec(60);
  auto* model_config = config.add_model_configs();
  model_config->set_name("MODEL_1");
  model_config->set_path("../data/model_1");
  model_config->set_backend(torch::serving::TORCH_BACKEND_AUTO);
  model_config->mutable_policy()->mutable_latest()->set_num_versions(1);
  (*model_config->mutable_version_labels())["stable"] = 20220101;

  torch::serving::ModelManager model_manager;
  BOOST_REQUIRE(model_manager.Init(config));

  auto servable = model_manager.GetServableByVersion("MODEL_1");
  BOOST_REQUIRE(servable != nullptr);
  BOOST_CHECK_EQUAL(servable->GetVersion(), 20220101u);

  auto by_label = model_manager.GetServableByLabel("MODEL_1", "stable");
  BOOST_REQUIRE(by_label != nullptr);
  BOOST_CHECK_EQUAL(by_label->GetVersion(), 20220101u);

  std::vector<torch::serving::ServableStateInfo> states;
  model_manager.GetAllModelStates(&states);
  BOOST_CHECK(!states.empty());
  BOOST_CHECK_EQUAL(states[0].state, torch::serving::ServableState::AVAILABLE);

  // Hot-update version_labels via ReloadConfig without reloading model weights.
  torch::serving::ModelConfigList updated;
  auto* mc2 = updated.add_model_configs();
  *mc2 = *model_config;
  mc2->clear_version_labels();
  (*mc2->mutable_version_labels())["canary"] = 20220101;
  BOOST_REQUIRE(model_manager.ReloadConfig(updated));

  BOOST_CHECK(model_manager.GetServableByLabel("MODEL_1", "stable") == nullptr);
  BOOST_REQUIRE(model_manager.GetServableByLabel("MODEL_1", "canary") != nullptr);

  // Unload model dynamically.
  BOOST_CHECK(model_manager.UnloadModel("MODEL_1"));
  BOOST_CHECK(model_manager.GetServableByVersion("MODEL_1") == nullptr);
  BOOST_CHECK(!model_manager.UnloadModel("MODEL_1"));

  model_manager.Stop();
}

BOOST_AUTO_TEST_CASE(model_manager_specific_policy_and_dynamic_repo) {
  torch::serving::ModelManagerConfig config;
  config.set_poll_interval_sec(60);
  config.set_model_repository_path("../data");

  auto* model_config = config.add_model_configs();
  model_config->set_name("MODEL_SPECIFIC");
  model_config->set_path("../data/model_1");
  model_config->set_backend(torch::serving::TORCH_BACKEND_TORCHSCRIPT);
  model_config->mutable_policy()->mutable_specific()->add_versions(99999999);

  torch::serving::ModelManager model_manager;
  BOOST_REQUIRE(model_manager.Init(config));
  BOOST_CHECK(model_manager.GetServableByVersion("MODEL_SPECIFIC") == nullptr);

  // Dynamically load model_1 from repository path.
  BOOST_CHECK(model_manager.LoadModel("model_1"));
  auto loaded = model_manager.GetServableByVersion("model_1");
  BOOST_REQUIRE(loaded != nullptr);
  BOOST_CHECK_EQUAL(loaded->GetVersion(), 20220101u);

  model_manager.Stop();
}
