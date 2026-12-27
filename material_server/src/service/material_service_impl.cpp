#include "service/material_service_impl.h"

#include <utility>

namespace material {

MaterialServiceImpl::MaterialServiceImpl(std::shared_ptr<MaterialEngine> engine)
    : engine_(std::move(engine)) {}

grpc::Status MaterialServiceImpl::BatchGet(grpc::ServerContext* context,
                                           const BatchGetRequest* request,
                                           BatchGetResponse* response) {
  (void)context;
  if (!engine_) {
    return grpc::Status(grpc::StatusCode::UNAVAILABLE,
                        "material engine is not initialized");
  }

  engine_->BatchGet(*request, response);
  if (response->code() == 400) {
    return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT,
                        response->message());
  }
  return grpc::Status::OK;
}

grpc::Status MaterialServiceImpl::GetStats(grpc::ServerContext* context,
                                           const GetStatsRequest* request,
                                           GetStatsResponse* response) {
  (void)context;
  (void)request;
  if (!engine_) {
    return grpc::Status(grpc::StatusCode::UNAVAILABLE,
                        "material engine is not initialized");
  }

  engine_->GetStats(response);
  return grpc::Status::OK;
}

}  // namespace material
