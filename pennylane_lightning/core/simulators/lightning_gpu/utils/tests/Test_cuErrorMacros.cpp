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
 * @file
 * Regression tests for the CUDA, cuBLAS, cuSPARSE and cuStateVec error-check
 * macros. Verifies single evaluation of the macro argument on both success and
 * failure, exception type/message, and namespace independence without requiring
 * a GPU device.
 */

#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <cusparse_v2.h>
#include <custatevec.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "Error.hpp"
#include "cuError.hpp"
#include "cuStateVecError.hpp"

TEST_CASE("PL_CUDA_IS_SUCCESS evaluates its argument once", "[cuError]") {
    int calls = 0;

    SECTION("Success status") {
        auto fn = [&]() {
            ++calls;
            return cudaSuccess;
        };
        REQUIRE_NOTHROW([&]() { PL_CUDA_IS_SUCCESS(fn()); }());
        REQUIRE(calls == 1);
    }

    SECTION("Failure status") {
        auto fn = [&]() {
            ++calls;
            return cudaErrorInvalidValue;
        };
#ifndef CUDA_UNSAFE
        REQUIRE_THROWS_AS([&]() { PL_CUDA_IS_SUCCESS(fn()); }(),
                          Pennylane::Util::LightningException);
#else
        REQUIRE_NOTHROW([&]() { PL_CUDA_IS_SUCCESS(fn()); }());
#endif
        REQUIRE(calls == 1);
    }

#ifndef CUDA_UNSAFE
    SECTION("Failure message") {
        REQUIRE_THROWS_WITH(
            []() { PL_CUDA_IS_SUCCESS(cudaErrorInvalidValue); }(),
            Catch::Matchers::ContainsSubstring(
                cudaGetErrorString(cudaErrorInvalidValue)));
    }
#endif
}

TEST_CASE("PL_CUBLAS_IS_SUCCESS evaluates its argument once", "[cuError]") {
    int calls = 0;

    SECTION("Success status") {
        auto fn = [&]() {
            ++calls;
            return CUBLAS_STATUS_SUCCESS;
        };
        REQUIRE_NOTHROW([&]() { PL_CUBLAS_IS_SUCCESS(fn()); }());
        REQUIRE(calls == 1);
    }

    SECTION("Failure status") {
        auto fn = [&]() {
            ++calls;
            return CUBLAS_STATUS_INVALID_VALUE;
        };
#ifndef CUDA_UNSAFE
        REQUIRE_THROWS_AS([&]() { PL_CUBLAS_IS_SUCCESS(fn()); }(),
                          Pennylane::Util::LightningException);
#else
        REQUIRE_NOTHROW([&]() { PL_CUBLAS_IS_SUCCESS(fn()); }());
#endif
        REQUIRE(calls == 1);
    }

#ifndef CUDA_UNSAFE
    SECTION("Failure message") {
        REQUIRE_THROWS_WITH(
            []() { PL_CUBLAS_IS_SUCCESS(CUBLAS_STATUS_INVALID_VALUE); }(),
            Catch::Matchers::ContainsSubstring("cuBLAS invalid value"));
    }
#endif
}

TEST_CASE("PL_CUSPARSE_IS_SUCCESS evaluates its argument once", "[cuError]") {
    int calls = 0;

    SECTION("Success status") {
        auto fn = [&]() {
            ++calls;
            return CUSPARSE_STATUS_SUCCESS;
        };
        REQUIRE_NOTHROW([&]() { PL_CUSPARSE_IS_SUCCESS(fn()); }());
        REQUIRE(calls == 1);
    }

    SECTION("Failure status") {
        auto fn = [&]() {
            ++calls;
            return CUSPARSE_STATUS_INVALID_VALUE;
        };
#ifndef CUDA_UNSAFE
        REQUIRE_THROWS_AS([&]() { PL_CUSPARSE_IS_SUCCESS(fn()); }(),
                          Pennylane::Util::LightningException);
#else
        REQUIRE_NOTHROW([&]() { PL_CUSPARSE_IS_SUCCESS(fn()); }());
#endif
        REQUIRE(calls == 1);
    }

#ifndef CUDA_UNSAFE
    SECTION("Failure message") {
        REQUIRE_THROWS_WITH(
            []() { PL_CUSPARSE_IS_SUCCESS(CUSPARSE_STATUS_INVALID_VALUE); }(),
            Catch::Matchers::ContainsSubstring("Invalid value"));
    }
#endif
}

TEST_CASE("PL_CUSTATEVEC_IS_SUCCESS evaluates its argument once", "[cuError]") {
    int calls = 0;

    SECTION("Success status") {
        auto fn = [&]() {
            ++calls;
            return CUSTATEVEC_STATUS_SUCCESS;
        };
        REQUIRE_NOTHROW([&]() { PL_CUSTATEVEC_IS_SUCCESS(fn()); }());
        REQUIRE(calls == 1);
    }

    SECTION("Failure status") {
        auto fn = [&]() {
            ++calls;
            return CUSTATEVEC_STATUS_INVALID_VALUE;
        };
#ifndef CUDA_UNSAFE
        REQUIRE_THROWS_AS([&]() { PL_CUSTATEVEC_IS_SUCCESS(fn()); }(),
                          Pennylane::Util::LightningException);
#else
        REQUIRE_NOTHROW([&]() { PL_CUSTATEVEC_IS_SUCCESS(fn()); }());
#endif
        REQUIRE(calls == 1);
    }

#ifndef CUDA_UNSAFE
    SECTION("Failure message") {
        REQUIRE_THROWS_WITH(
            []() {
                PL_CUSTATEVEC_IS_SUCCESS(CUSTATEVEC_STATUS_INVALID_VALUE);
            }(),
            Catch::Matchers::ContainsSubstring("custatevec invalid value"));
    }
#endif
}
