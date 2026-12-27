#pragma once

#include <grpcpp/grpcpp.h>

#include "proto/profile_service.grpc.pb.h"

namespace material {

class ProfileServiceImpl final : public ProfileService::Service {
 public:
  grpc::Status StartProfile(grpc::ServerContext* context,
                            const StartProfileRequest* request,
                            StartProfileResponse* response) override;

  grpc::Status StopProfile(grpc::ServerContext* context,
                           const StopProfileRequest* request,
                           StopProfileResponse* response) override;

  grpc::Status DumpHeapProfile(grpc::ServerContext* context,
                               const DumpHeapProfileRequest* request,
                               DumpHeapProfileResponse* response) override;

  grpc::Status GetProfileStatus(grpc::ServerContext* context,
                                const GetProfileStatusRequest* request,
                                GetProfileStatusResponse* response) override;
};

}  // namespace material
