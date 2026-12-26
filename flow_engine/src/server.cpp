#include <unistd.h>
#include <memory>
#include <string>
#include <utility>
#include <boost/log/trivial.hpp>
#include "framework/fiber_grpc.h"
#include "framework/flow_context.h"
#include "framework/flow_executor.h"
#include "protos/service.grpc.pb.h"

namespace {
const flow::ContextKey<const ::Request*> kRequestKey;
const flow::ContextKey<::Response*> kResponseKey;

std::string ResolveConfigPath(int argc, char** argv) {
  if (argc > 1 && argv[1] != nullptr && argv[1][0] != '\0') {
    return argv[1];
  }
  if (access("config/graph.txt", R_OK) == 0) {
    return "config/graph.txt";
  }
  return "../config/graph.txt";
}
}  // namespace

class ServiceImpl : public GraphService::Service {
 public:
  explicit ServiceImpl(std::shared_ptr<flow::GraphExecutor> executor)
      : executor_(std::move(executor)) {}

  grpc::Status Call(::grpc::ServerContext* /*context*/,
                    const ::Request* request,
                    ::Response* response) override {
    auto session = executor_->BuildGraphSession(request->graph_name());
    if (session == nullptr) {
      BOOST_LOG_TRIVIAL(warning) << "graph not found: " << request->graph_name();
      return grpc::Status(grpc::StatusCode::NOT_FOUND, "graph not found");
    }
    auto data = session->GetContext();
    data->Put(kRequestKey, request);
    data->Put(kResponseKey, response);
    if (!session->Run()) {
      return grpc::Status(grpc::StatusCode::INTERNAL, "graph execution failed");
    }
    return grpc::Status::OK;
  }

 private:
  std::shared_ptr<flow::GraphExecutor> executor_;
};

static ::flow::GrpcRegister register_method{
    "server", "method",
    []() -> std::unique_ptr<::flow::PackedCall> {
      return std::make_unique<::flow::GrpcCall<::GraphService, ::Request, ::Response>>(
          &::GraphService::Stub::AsyncCall);
    }};

REGISTER_METHOD(GraphService, ::Request, ::Response, AsyncCall, method1, "grpc");
REGISTER_METHOD(GraphService, ::Request, ::Response, AsyncCall, method2, "grpc");

int main(int argc, char** argv) {
  std::string filename = ResolveConfigPath(argc, argv);
  auto graph_executor = std::make_shared<flow::GraphExecutor>();
  if (!graph_executor->Init(filename)) {
    return -1;
  }

  ServiceImpl service(graph_executor);
  grpc::ServerBuilder builder;
  builder.AddListeningPort("0.0.0.0:8080", grpc::InsecureServerCredentials());
  builder.RegisterService(&service);
  std::unique_ptr<grpc::Server> server(builder.BuildAndStart());
  BOOST_LOG_TRIVIAL(info) << "start server";
  server->Wait();
  return 0;
}
