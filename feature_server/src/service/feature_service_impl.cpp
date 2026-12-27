#include "service/feature_service_impl.h"

namespace feature::service {
namespace {

grpc::Status ToGrpcStatus(const PipelineStatus& status) {
  switch (status.kind) {
    case PipelineErrorKind::OK:
      return grpc::Status::OK;
    case PipelineErrorKind::INVALID_ARGUMENT:
      return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, status.message);
    case PipelineErrorKind::NOT_FOUND:
      return grpc::Status(grpc::StatusCode::NOT_FOUND, status.message);
    case PipelineErrorKind::UNAVAILABLE:
      return grpc::Status(grpc::StatusCode::UNAVAILABLE, status.message);
    case PipelineErrorKind::INTERNAL:
    default:
      return grpc::Status(grpc::StatusCode::INTERNAL, status.message);
  }
}

}  // namespace

FeatureServiceImpl::FeatureServiceImpl(
    std::shared_ptr<FeaturePipeline> pipeline)
    : pipeline_(std::move(pipeline)) {}

grpc::Status FeatureServiceImpl::ExtractFeature(
    grpc::ServerContext* /*context*/,
    const ExtractFeatureRequest* request,
    ExtractFeatureResponse* response) {
  const PipelineStatus st = pipeline_->Extract(*request, response);
  if (!st.ok()) {
    response->set_code(static_cast<int32_t>(st.kind));
    response->set_message(st.message);
  }
  return ToGrpcStatus(st);
}

grpc::Status FeatureServiceImpl::ListModels(grpc::ServerContext* /*context*/,
                                            const ListModelsRequest* /*request*/,
                                            ListModelsResponse* response) {
  pipeline_->ListModels(response);
  return grpc::Status::OK;
}

grpc::Status FeatureServiceImpl::GetModelSchema(
    grpc::ServerContext* /*context*/,
    const GetModelSchemaRequest* request,
    GetModelSchemaResponse* response) {
  return ToGrpcStatus(pipeline_->GetModelSchema(*request, response));
}

grpc::Status FeatureServiceImpl::ReloadConfig(
    grpc::ServerContext* /*context*/,
    const ReloadConfigRequest* /*request*/,
    ReloadConfigResponse* response) {
  pipeline_->ReloadConfig(response);
  return grpc::Status::OK;
}

grpc::Status FeatureServiceImpl::GetStats(grpc::ServerContext* /*context*/,
                                          const GetStatsRequest* /*request*/,
                                          GetStatsResponse* response) {
  pipeline_->GetStats(response);
  return grpc::Status::OK;
}

}  // namespace feature::service
