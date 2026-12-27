#pragma once

#include <memory>

#include "profile_service.grpc.pb.h"

namespace torch::serving {

class ProfileManager;

class ProfileServiceImpl final : public inference::ProfileService::CallbackService {
 public:
  explicit ProfileServiceImpl(ProfileManager* manager = nullptr);

  grpc::ServerUnaryReactor* StartProfile(grpc::CallbackServerContext* context,
                                         const inference::StartProfileRequest* request,
                                         inference::StartProfileResponse* response) override;

  grpc::ServerUnaryReactor* StopProfile(grpc::CallbackServerContext* context,
                                        const inference::StopProfileRequest* request,
                                        inference::StopProfileResponse* response) override;

  grpc::ServerUnaryReactor* DumpHeapProfile(grpc::CallbackServerContext* context,
                                            const inference::DumpHeapProfileRequest* request,
                                            inference::DumpHeapProfileResponse* response) override;

  grpc::ServerUnaryReactor* GetProfileStatus(grpc::CallbackServerContext* context,
                                             const inference::GetProfileStatusRequest* request,
                                             inference::GetProfileStatusResponse* response) override;

 private:
  ProfileManager* manager_;
};

}
