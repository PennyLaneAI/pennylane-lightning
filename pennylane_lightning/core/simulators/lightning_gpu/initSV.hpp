// Copyright 2026 Xanadu Quantum Technologies Inc.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
/**
 * @file initSV.hpp
 * Declarations of the state-vector initialization functions defined in
 * initSV.cu.
 */
#pragma once
#include <cstddef>
#include <cstdint>

#include <cuComplex.h>
#include <cuda_runtime.h>

namespace Pennylane::LightningGPU {

/**
 * @brief Explicitly set state vector data on GPU device from the input values
 * (on device) and their corresponding indices (on device) information.
 *
 * @param sv Complex data pointer of state vector on device.
 * @param num_indices Number of elements of the value array.
 * @param value Complex data pointer of input values (on device).
 * @param indices Integer data pointer of the indices (on device) of sv elements
 * to be set with corresponding elements in values.
 * @param thread_per_block Number of threads set per block.
 * @param stream_id Stream id of CUDA calls
 */
void setStateVector_CUDA(cuComplex *sv, int32_t &num_indices, cuComplex *value,
                         int32_t *indices, std::size_t thread_per_block,
                         cudaStream_t stream_id);
void setStateVector_CUDA(cuDoubleComplex *sv, int64_t &num_indices,
                         cuDoubleComplex *value, int64_t *indices,
                         std::size_t thread_per_block, cudaStream_t stream_id);

/**
 * @brief Explicitly set basis state data on GPU device from the input values
 * (on device) and their corresponding indices (on device) information.
 *
 * @param sv Complex data pointer of state vector on device.
 * @param value Complex data of the input value.
 * @param index Integer data of the sv index to be set with the value.
 * @param async Use an asynchronous memory copy.
 * @param stream_id Stream id of CUDA calls
 */
void setBasisState_CUDA(cuComplex *sv, cuComplex &value, std::size_t index,
                        bool async, cudaStream_t stream_id);
void setBasisState_CUDA(cuDoubleComplex *sv, cuDoubleComplex &value,
                        std::size_t index, bool async, cudaStream_t stream_id);

} // namespace Pennylane::LightningGPU
