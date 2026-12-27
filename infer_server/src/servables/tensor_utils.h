#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <torch/torch.h>

#include "data_type.pb.h"
#include "model/model_define.h"
#include "model/predict_context.h"
#include "model/predict_status.h"
#include "servables/feature_checker.h"

namespace inference {
class ModelInferRequest;
class ModelInferRequest_InferInputTensor;
class ModelInferResponse;
}

namespace torch::serving {

bool DataTypeToScalarType(inference::DataType dtype, torch::ScalarType* scalar_type);
bool ScalarTypeToDataType(torch::ScalarType scalar_type, inference::DataType* dtype);
size_t DataTypeByteSize(inference::DataType dtype);

PredictStatus BuildSingleInputTensor(
    const inference::ModelInferRequest_InferInputTensor& proto,
    const std::string* raw_bytes,
    const torch::Device& device,
    torch::Tensor* out_tensor);

PredictStatus BuildBatchedInputTensors(
    const std::vector<PredictContextPtr>& contexts,
    const CompiledModelSpec& compiled_spec,
    const torch::Device& device,
    uint32_t padded_batch_size,
    bool pad_variable_length_inputs,
    std::vector<torch::Tensor>* out_tensors,
    std::vector<size_t>* out_item_sizes);

PredictStatus UnpackBatchedOutputTensors(
    const std::vector<std::pair<std::string, torch::Tensor>>& named_outputs,
    const std::vector<PredictContextPtr>& contexts,
    const std::vector<size_t>& item_sizes,
    ModelVersion version);

}
