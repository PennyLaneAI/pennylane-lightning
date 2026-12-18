// Copyright 2022-2023 Xanadu Quantum Technologies Inc.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include "cuError.hpp"
#include "cuda.h"
#include <iostream>
#include <type_traits>

namespace Pennylane::LightningGPU {

/**
 * @brief Utility class to hold device ID and associated stream ID.
 *
 */
template <class IDType = int,
          std::enable_if_t<std::is_assignable_v<IDType &, int>, bool> = true>
class DevTag {
  public:
    DevTag() : device_id_{0}, stream_id_{nullptr} {}

    explicit DevTag(IDType device_id)
        : device_id_{device_id}, stream_id_{nullptr} {}

    DevTag(IDType device_id, cudaStream_t stream_id)
        : device_id_{device_id}, stream_id_{stream_id} {}

    DevTag(const DevTag &other) = default;
    DevTag(DevTag &&other) noexcept = default;
    auto operator=(const DevTag &other) -> DevTag & = default;
    auto operator=(DevTag &&other) noexcept -> DevTag & = default;

    virtual ~DevTag() = default;

    [[nodiscard]] auto getDeviceID() const -> IDType { return device_id_; }
    [[nodiscard]] auto getStreamID() const -> cudaStream_t {
        return stream_id_;
    }

    bool operator==(const DevTag &other) {
        return (getDeviceID() == other.getDeviceID()) &&
               (getStreamID() == other.getStreamID());
    }

    void refresh() { PL_CUDA_IS_SUCCESS(cudaSetDevice(device_id_)); }

  private:
    IDType device_id_;
    cudaStream_t stream_id_;
};

template <class T>
inline std::ostream &operator<<(std::ostream &out, const DevTag<T> &dev_tag) {
    out << "dev_tag={device_id=" << dev_tag.getDeviceID()
        << ", stream_id=" << static_cast<void *>(dev_tag.getStreamID()) << "}";
    return out;
}

} // namespace Pennylane::LightningGPU
