#include "fiber_grpc.h"

#include <fcntl.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include <boost/log/trivial.hpp>
#include <google/protobuf/io/zero_copy_stream_impl.h>
#include <google/protobuf/text_format.h>
#include <grpcpp/grpcpp.h>

namespace flow {

GrpcClient::GrpcClient(std::size_t cq_count) {
  const std::size_t count = std::max<std::size_t>(cq_count, 1);
  completion_queues_.reserve(count);
  workers_.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    auto cq = std::make_unique<grpc::CompletionQueue>();
    auto* cq_ptr = cq.get();
    completion_queues_.push_back(std::move(cq));
    workers_.emplace_back(&GrpcClient::Poll, cq_ptr);
  }
}

GrpcClient::~GrpcClient() {
  for (auto& cq : completion_queues_) {
    if (cq != nullptr) {
      cq->Shutdown();
    }
  }
  for (auto& worker : workers_) {
    if (worker.joinable()) {
      worker.join();
    }
  }
}

std::string GrpcClient::MakeCallKey(const std::string& server, const std::string& method) {
  return server + "/" + method;
}

void GrpcClient::Register(const std::string& name, std::unique_ptr<PackedCall> rpc_call) {
  rpc_calls_[name] = std::move(rpc_call);
}

boost::fibers::future<RpcResult> GrpcClient::Call(const std::string& name,
                                                  const google::protobuf::Message& request) {
  auto it = rpc_calls_.find(name);
  if (it == rpc_calls_.end() || it->second == nullptr) {
    boost::fibers::promise<RpcResult> promise;
    auto fu = promise.get_future();
    promise.set_exception(std::make_exception_ptr(std::runtime_error("miss " + name)));
    return fu;
  }
  return it->second->Call(request, PickCompletionQueue());
}

boost::fibers::future<RpcResult> GrpcClient::Call(const std::string& server,
                                                  const std::string& method,
                                                  const google::protobuf::Message& request) {
  return Call(MakeCallKey(server, method), request);
}

grpc::CompletionQueue* GrpcClient::PickCompletionQueue() noexcept {
  const std::size_t idx =
      next_cq_.fetch_add(1, std::memory_order_relaxed) % completion_queues_.size();
  return completion_queues_[idx].get();
}

void GrpcClient::Poll(grpc::CompletionQueue* cq) {
  void* tag = nullptr;
  bool ok = false;
  while (cq->Next(&tag, &ok)) {
    std::unique_ptr<AsyncCallBase> call(static_cast<AsyncCallBase*>(tag));
    if (call == nullptr) {
      continue;
    }
    if (!ok) {
      call->promise.set_exception(
          std::make_exception_ptr(std::runtime_error("grpc completion queue event not ok")));
      continue;
    }
    RpcResult rpc_result;
    rpc_result.status = std::move(call->status);
    rpc_result.response = std::move(call->response);
    call->promise.set_value(std::move(rpc_result));
  }
}

void GrpcCollector::Add(const std::string& server, const std::string& method, CallFactory factory) {
  if (factory) {
    data_[std::make_pair(server, method)] = std::move(factory);
  }
}

GrpcRegister::GrpcRegister(const std::string& server,
                           const std::string& method,
                           CallFactory factory) {
  GrpcCollector::Get().Add(server, method, std::move(factory));
}

bool GrpcClient::Init(const std::string& filename) {
  GrpcClientConfig config;
  const int file = open(filename.c_str(), O_RDONLY);
  if (file < 0) {
    BOOST_LOG_TRIVIAL(warning) << "open " << filename << " fail";
    return false;
  }
  google::protobuf::io::FileInputStream reader{file};
  reader.SetCloseOnDelete(true);
  if (!google::protobuf::TextFormat::Parse(&reader, &config)) {
    BOOST_LOG_TRIVIAL(warning) << "parse " << filename << " error";
    return false;
  }
  return Init(config);
}

bool GrpcClient::Init(const flow::GrpcClientConfig& config) {
  std::unordered_map<std::string, std::shared_ptr<grpc::Channel>> new_channels;
  std::unordered_map<std::string, const ChannelConfig*> config_map;
  for (const auto& sub_config : config.channel_configs()) {
    new_channels[sub_config.name()] =
        grpc::CreateChannel(sub_config.address(), grpc::InsecureChannelCredentials());
    config_map[sub_config.name()] = &sub_config;
  }

  std::unordered_map<std::string, std::unique_ptr<PackedCall>> new_calls;
  for (const auto& entry : GrpcCollector::Get().data_) {
    const auto& channel_name = entry.first.first;
    const auto& method_name = entry.first.second;
    const auto& factory = entry.second;
    if (!factory) {
      continue;
    }
    auto it = config_map.find(channel_name);
    if (it == config_map.end()) {
      BOOST_LOG_TRIVIAL(warning) << "miss config for server: " << channel_name;
      return false;
    }
    auto channel = new_channels[channel_name];
    const auto& method_map = it->second->method_timeout();
    auto sub_it = method_map.find(method_name);
    const int64_t timeout_ms =
        (sub_it == method_map.end()) ? it->second->timeout() : sub_it->second;
    auto rpc = factory();
    if (rpc == nullptr) {
      BOOST_LOG_TRIVIAL(warning) << "failed to create rpc call for " << channel_name << "/"
                                 << method_name;
      return false;
    }
    rpc->Init(channel, timeout_ms);
    new_calls[MakeCallKey(channel_name, method_name)] = std::move(rpc);
  }

  channels_ = std::move(new_channels);
  rpc_calls_ = std::move(new_calls);
  return true;
}

}  // namespace flow
