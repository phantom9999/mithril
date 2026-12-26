#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#include <boost/fiber/all.hpp>
#include <boost/noncopyable.hpp>
#include <google/protobuf/message.h>
#include <grpcpp/grpcpp.h>
#include "protos/rpc_config.pb.h"

namespace flow {

struct RpcResult {
  grpc::Status status{};
  std::unique_ptr<google::protobuf::Message> response{};
};

struct AsyncCallBase {
  virtual ~AsyncCallBase() = default;
  grpc::ClientContext context;
  grpc::Status status;
  std::unique_ptr<google::protobuf::Message> response;
  boost::fibers::promise<RpcResult> promise;
};

template <typename ResponseType>
struct AsyncCall : public AsyncCallBase {
  // Kept alive until CompletionQueue::Next() returns this call's tag.
  std::unique_ptr<grpc::ClientAsyncResponseReader<ResponseType>> rpc;
};

class PackedCall {
 public:
  virtual ~PackedCall() = default;
  virtual void Init(const std::shared_ptr<grpc::Channel>& channel, int64_t timeout_ms) = 0;
  virtual boost::fibers::future<RpcResult> Call(const google::protobuf::Message& request,
                                                grpc::CompletionQueue* completion_queue) = 0;
};

template <typename ServiceType, typename RequestType, typename ResponseType>
class GrpcCall : public PackedCall {
  using MethodType = std::unique_ptr<grpc::ClientAsyncResponseReader<ResponseType>> (
      ServiceType::Stub::*)(grpc::ClientContext*, const RequestType&, grpc::CompletionQueue*);

 public:
  explicit GrpcCall(MethodType method) : method_(method) {}

  void Init(const std::shared_ptr<grpc::Channel>& channel, int64_t timeout_ms) override {
    timeout_ms_ = timeout_ms;
    stub_ = ServiceType::NewStub(channel);
  }

  boost::fibers::future<RpcResult> Call(const google::protobuf::Message& request,
                                        grpc::CompletionQueue* completion_queue) override {
    auto call = std::make_unique<AsyncCall<ResponseType>>();
    auto future = call->promise.get_future();

    const auto* t_request = dynamic_cast<const RequestType*>(&request);
    if (t_request == nullptr || stub_ == nullptr || completion_queue == nullptr) {
      call->promise.set_exception(
          std::make_exception_ptr(std::runtime_error("invalid grpc request, stub, or cq")));
      return future;
    }

    if (timeout_ms_ > 0) {
      call->context.set_deadline(std::chrono::system_clock::now() +
                                 std::chrono::milliseconds(timeout_ms_));
    }

    auto response_msg = std::make_unique<ResponseType>();
    auto* t_response = response_msg.get();
    call->response = std::move(response_msg);
    call->rpc = ((*stub_).*method_)(&call->context, *t_request, completion_queue);
    if (call->rpc == nullptr) {
      call->promise.set_exception(
          std::make_exception_ptr(std::runtime_error("failed to create grpc async rpc")));
      return future;
    }

    auto* raw_call = call.release();
    raw_call->rpc->Finish(t_response, &raw_call->status, static_cast<void*>(raw_call));
    return future;
  }

 private:
  MethodType method_;
  std::unique_ptr<typename ServiceType::Stub> stub_;
  int64_t timeout_ms_{0};
};

using CallFactory = std::function<std::unique_ptr<PackedCall>()>;

class GrpcCollector : public boost::noncopyable {
 public:
  static GrpcCollector& Get() {
    static GrpcCollector grpc_collector;
    return grpc_collector;
  }

  void Add(const std::string& server, const std::string& method, CallFactory factory);

 private:
  GrpcCollector() = default;
  std::map<std::pair<std::string, std::string>, CallFactory> data_{};
  friend class GrpcClient;
};

struct GrpcRegister {
  GrpcRegister(const std::string& server, const std::string& method, CallFactory factory);
};

#define REGISTER_METHOD(GService, ReqMsg, ResMsg, AsyncMethod, method, server) \
  static ::flow::GrpcRegister register_##method{                               \
      server, #method,                                                         \
      []() -> std::unique_ptr<::flow::PackedCall> {                            \
        return std::make_unique<::flow::GrpcCall<GService, ReqMsg, ResMsg>>(   \
            &GService::Stub::AsyncMethod);                                     \
      }}

class GrpcClient : public boost::noncopyable {
 public:
  explicit GrpcClient(std::size_t cq_count = 1);
  ~GrpcClient();

  bool Init(const std::string& filename);
  bool Init(const flow::GrpcClientConfig& config);

  void Register(const std::string& name, std::unique_ptr<PackedCall> rpc_call);

  boost::fibers::future<RpcResult> Call(const std::string& name,
                                        const google::protobuf::Message& request);

  boost::fibers::future<RpcResult> Call(const std::string& server,
                                        const std::string& method,
                                        const google::protobuf::Message& request);

  static std::string MakeCallKey(const std::string& server, const std::string& method);

 private:
  grpc::CompletionQueue* PickCompletionQueue() noexcept;
  static void Poll(grpc::CompletionQueue* cq);

 private:
  std::vector<std::unique_ptr<grpc::CompletionQueue>> completion_queues_;
  std::vector<std::thread> workers_;
  std::atomic<std::size_t> next_cq_{0};
  std::unordered_map<std::string, std::unique_ptr<PackedCall>> rpc_calls_;
  std::unordered_map<std::string, std::shared_ptr<grpc::Channel>> channels_;
};

}  // namespace flow
