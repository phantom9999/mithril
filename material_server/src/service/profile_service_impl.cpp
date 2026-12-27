#include "service/profile_service_impl.h"

#include "profile/profiler.h"

namespace material {

grpc::Status ProfileServiceImpl::StartProfile(grpc::ServerContext* context,
                                              const StartProfileRequest* request,
                                              StartProfileResponse* response) {
  (void)context;
  ProfileManager::Global().StartProfile(*request, response);
  return grpc::Status::OK;
}

grpc::Status ProfileServiceImpl::StopProfile(grpc::ServerContext* context,
                                             const StopProfileRequest* request,
                                             StopProfileResponse* response) {
  (void)context;
  ProfileManager::Global().StopProfile(*request, response);
  return grpc::Status::OK;
}

grpc::Status ProfileServiceImpl::DumpHeapProfile(
    grpc::ServerContext* context,
    const DumpHeapProfileRequest* request,
    DumpHeapProfileResponse* response) {
  (void)context;
  ProfileManager::Global().DumpHeapProfile(*request, response);
  return grpc::Status::OK;
}

grpc::Status ProfileServiceImpl::GetProfileStatus(
    grpc::ServerContext* context,
    const GetProfileStatusRequest* request,
    GetProfileStatusResponse* response) {
  (void)context;
  (void)request;
  ProfileManager::Global().GetStatus(response);
  return grpc::Status::OK;
}

}  // namespace material
