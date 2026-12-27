#include "server/service_impl.h"

#include <glog/logging.h>

#include "common/timer.h"
#include "server/index_manager.h"
#include "server/search_param.h"

namespace {

grpc::StatusCode ToGrpcStatusCode(SearchStatus status) {
  switch (status) {
    case SearchStatus::OK:
      return grpc::StatusCode::OK;
    case SearchStatus::INVALID_PARAM:
    case SearchStatus::DIM_ERROR:
      return grpc::StatusCode::INVALID_ARGUMENT;
    case SearchStatus::MODEL_NOT_FOUND:
    case SearchStatus::INDEX_NOT_FOUND:
      return grpc::StatusCode::NOT_FOUND;
    case SearchStatus::FAISS_ERROR:
    default:
      return grpc::StatusCode::INTERNAL;
  }
}

proto::RetrievalResponse::Status ToResponseStatus(SearchStatus status) {
  switch (status) {
    case SearchStatus::OK:
      return proto::RetrievalResponse::OK;
    case SearchStatus::INVALID_PARAM:
    case SearchStatus::DIM_ERROR:
      return proto::RetrievalResponse::INVALID_ARGUMENT;
    case SearchStatus::MODEL_NOT_FOUND:
      return proto::RetrievalResponse::MODEL_NOT_FOUND;
    case SearchStatus::INDEX_NOT_FOUND:
      return proto::RetrievalResponse::INDEX_NOT_FOUND;
    case SearchStatus::FAISS_ERROR:
    default:
      return proto::RetrievalResponse::INTERNAL_ERROR;
  }
}

}  // namespace

ServiceImpl::ServiceImpl(IndexManager* index_manager) : index_manager_{index_manager} {}

grpc::Status ServiceImpl::Retrieval(::grpc::ServerContext* context,
                                    const ::proto::RetrievalRequest* request,
                                    ::proto::RetrievalResponse* response) {
  (void)context;
  if (index_manager_ == nullptr) {
    response->set_status(proto::RetrievalResponse::INTERNAL_ERROR);
    response->set_msg("index manager not initialized");
    return {grpc::StatusCode::INTERNAL, "index manager not initialized"};
  }

  SearchParam param{};
  param.model_name = request->model_name();
  param.index_name = request->index_name();
  param.topk = request->topk();
  param.query_size = request->query_size();
  param.vec = request->query_vec().data();
  param.vec_size = static_cast<size_t>(request->query_vec_size());

  Timer timer;
  SearchResult result{};
  const SearchStatus status = index_manager_->Search(param, &result);
  if (status != SearchStatus::OK) {
    const std::string msg = ToString(status);
    response->set_status(ToResponseStatus(status));
    response->set_msg(msg);
    return {ToGrpcStatusCode(status), msg};
  }
  const uint64_t recall_cost = timer.UsCost();

  response->set_status(proto::RetrievalResponse::OK);
  response->set_version(result.version);
  response->mutable_batches()->Reserve(static_cast<int>(result.batches.size()));
  for (size_t i = 0; i < result.batches.size(); ++i) {
    auto* batch = response->add_batches();
    batch->set_id(static_cast<uint32_t>(i));
    const auto& hits = result.batches[i];
    batch->mutable_items()->Reserve(static_cast<int>(hits.size()));
    for (const auto& hit : hits) {
      auto* item = batch->add_items();
      item->set_label(hit.label.data(), hit.label.size());
      item->set_score(hit.score);
    }
  }
  const uint64_t res_cost = timer.UsCost();

  VLOG(1) << "model: " << param.model_name << " index: " << param.index_name
          << " query_size: " << param.query_size << " topk: " << param.topk
          << " total_cost: " << res_cost << "us recall_cost: " << recall_cost << "us";

  return grpc::Status::OK;
}

grpc::Status ServiceImpl::Status(::grpc::ServerContext* context,
                                 const ::proto::StatusRequest* request,
                                 ::proto::StatusResponse* response) {
  (void)context;
  (void)request;
  if (index_manager_ == nullptr) {
    return {grpc::StatusCode::INTERNAL, "index manager not initialized"};
  }

  std::vector<ModelStatusInfo> models;
  index_manager_->GetAllStatus(&models);
  response->mutable_model_status()->Reserve(static_cast<int>(models.size()));
  for (const auto& model : models) {
    auto* model_status = response->add_model_status();
    model_status->set_model_name(model.model_name);
    model_status->set_version(model.version);
    model_status->mutable_index_status()->Reserve(static_cast<int>(model.indexes.size()));
    for (const auto& idx : model.indexes) {
      auto* index_status = model_status->add_index_status();
      index_status->set_index_name(idx.index_name);
      index_status->set_length(idx.length);
      index_status->set_dim(idx.dim);
      index_status->set_metric_type(idx.metric_type);
      index_status->set_on_gpu(idx.on_gpu);
    }
  }
  return grpc::Status::OK;
}
