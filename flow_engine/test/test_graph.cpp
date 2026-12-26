#include <unistd.h>
#include <cassert>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "framework/flow_context.h"
#include "framework/flow_executor.h"

struct TT {
  int a = 1;
};

namespace {
const flow::ContextKey<TT> kValueKey;
const flow::ContextKey<std::shared_ptr<TT>> kSharedKey;

std::string ResolveConfigPath() {
  if (access("config/graph.txt", R_OK) == 0) {
    return "config/graph.txt";
  }
  return "../config/graph.txt";
}
}  // namespace

void ContextTest() {
  std::string filename = ResolveConfigPath();
  auto graph_executor = std::make_shared<flow::GraphExecutor>();
  if (!graph_executor->Init(filename)) {
    return;
  }

  // Index-based pointer/shared_ptr API.
  auto index_session = graph_executor->BuildGraphSession("GRAPH_2", 5);
  if (index_session == nullptr) {
    std::cerr << "GRAPH_2 not found" << std::endl;
    return;
  }
  auto index_ctx = index_session->GetContext();

  // Missing slot returns nullptr without crashing.
  const bool missing_is_null = (index_ctx->Get<TT*>(4) == nullptr);
  assert(missing_is_null);
  (void)missing_is_null;

  TT t1;
  auto t2 = std::make_shared<TT>();
  const TT* t3 = &t1;
  TT* const t4 = &t1;

  index_ctx->Put(0, &t1);
  auto* d1 = index_ctx->Get<TT*>(0);
  std::cout << d1->a << std::endl;

  index_ctx->Put(1, t2);
  auto d2 = index_ctx->Get<std::shared_ptr<TT>>(1);
  std::cout << d2->a << std::endl;

  index_ctx->Put(2, t3);
  const auto* d3 = index_ctx->Get<const TT*>(2);
  std::cout << d3->a << std::endl;

  index_ctx->Put(3, t4);
  auto* d4 = index_ctx->Get<TT*>(3);
  std::cout << d4->a << std::endl;

  // Type-safe ContextKey API in an isolated session.
  auto key_session = graph_executor->BuildGraphSession("GRAPH_2");
  if (key_session == nullptr) {
    std::cerr << "GRAPH_2 not found" << std::endl;
    return;
  }
  auto key_ctx = key_session->GetContext();

  const bool put_val_ok = key_ctx->Put(kValueKey, TT{42});
  const auto* v1 = key_ctx->Get(kValueKey);
  assert(put_val_ok && v1 != nullptr && v1->a == 42);
  (void)put_val_ok;
  (void)v1;

  const bool put_shared_ok = key_ctx->Put(kSharedKey, t2);
  const auto* v2 = key_ctx->Get(kSharedKey);
  assert(put_shared_ok && v2 != nullptr && (*v2)->a == 1);
  (void)put_shared_ok;
  (void)v2;
}

void GraphTest() {
  std::string filename = ResolveConfigPath();
  auto graph_executor = std::make_shared<flow::GraphExecutor>();
  if (!graph_executor->Init(filename)) {
    return;
  }
  std::vector<std::thread> workers;
  for (int i = 0; i < 1; ++i) {
    workers.emplace_back([&]() {
      for (int j = 0; j < 1; ++j) {
        auto session = graph_executor->BuildGraphSession("GRAPH_2");
        if (session != nullptr) {
          const bool ok = session->Run();
          assert(ok);
          (void)ok;
        }
      }
    });
  }
  for (auto&& work : workers) {
    work.join();
  }
}

int main() {
  ContextTest();
  GraphTest();
  return 0;
}
