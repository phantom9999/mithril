#include "profile_service_impl.h"

#include "profile/profiler.h"

namespace torch::serving {

ProfileServiceImpl::ProfileServiceImpl(ProfileManager* manager)
    : manager_(manager != nullptr ? manager : &ProfileManager::Global()) {}

grpc::ServerUnaryReactor* ProfileServiceImpl::StartProfile(grpc::CallbackServerContext* context,
                                                           const inference::StartProfileRequest* request,
                                                           inference::StartProfileResponse* response) {
  auto* reactor = context->DefaultReactor();
  if (request == nullptr || response == nullptr) {
    reactor->Finish({grpc::INVALID_ARGUMENT, "null request or response"});
    return reactor;
  }

  ProfileStartOptions opts;
  opts.target = request->target();
  opts.output_path = request->output_path();
  opts.record_shapes = request->record_shapes();
  opts.profile_memory = request->profile_memory();
  opts.with_stack = request->with_stack();
  opts.max_duration_sec = request->max_duration_sec() > 0 ? request->max_duration_sec() : 60;
  opts.reset_heap_before_start = request->reset_heap_before_start();

  auto result = manager_->StartProfile(opts);
  response->set_started(result.started);
  response->set_message(result.message);
  response->set_session_id(result.session_id);
  response->set_output_path(result.output_path);

  if (!result.started) {
    reactor->Finish({grpc::FAILED_PRECONDITION, result.message});
    return reactor;
  }
  reactor->Finish(grpc::Status::OK);
  return reactor;
}

grpc::ServerUnaryReactor* ProfileServiceImpl::StopProfile(grpc::CallbackServerContext* context,
                                                          const inference::StopProfileRequest* request,
                                                          inference::StopProfileResponse* response) {
  auto* reactor = context->DefaultReactor();
  if (request == nullptr || response == nullptr) {
    reactor->Finish({grpc::INVALID_ARGUMENT, "null request or response"});
    return reactor;
  }

  auto result = manager_->StopProfile(request->target(), request->output_path());
  response->set_stopped(result.stopped);
  response->set_message(result.message);
  for (const auto& file : result.output_files) {
    response->add_output_files(file);
  }
  response->set_duration_ms(result.duration_ms);
  response->set_recorded_events(result.recorded_events);
  *response->mutable_heap_stats() = result.heap_stats;

  if (!result.stopped) {
    reactor->Finish({grpc::FAILED_PRECONDITION, result.message});
    return reactor;
  }
  reactor->Finish(grpc::Status::OK);
  return reactor;
}

grpc::ServerUnaryReactor* ProfileServiceImpl::DumpHeapProfile(grpc::CallbackServerContext* context,
                                                              const inference::DumpHeapProfileRequest* request,
                                                              inference::DumpHeapProfileResponse* response) {
  auto* reactor = context->DefaultReactor();
  if (request == nullptr || response == nullptr) {
    reactor->Finish({grpc::INVALID_ARGUMENT, "null request or response"});
    return reactor;
  }

  auto result = manager_->DumpHeapProfile(request->output_path(), request->reset_after_dump());
  response->set_dumped(result.dumped);
  response->set_message(result.message);
  response->set_output_path(result.output_path);
  *response->mutable_heap_stats() = result.heap_stats;

  if (!result.dumped) {
    reactor->Finish({grpc::FAILED_PRECONDITION, result.message});
    return reactor;
  }
  reactor->Finish(grpc::Status::OK);
  return reactor;
}

grpc::ServerUnaryReactor* ProfileServiceImpl::GetProfileStatus(grpc::CallbackServerContext* context,
                                                               const inference::GetProfileStatusRequest* /*request*/,
                                                               inference::GetProfileStatusResponse* response) {
  auto* reactor = context->DefaultReactor();
  if (response == nullptr) {
    reactor->Finish({grpc::INVALID_ARGUMENT, "null response"});
    return reactor;
  }
  manager_->GetStatus(response);
  reactor->Finish(grpc::Status::OK);
  return reactor;
}

}
