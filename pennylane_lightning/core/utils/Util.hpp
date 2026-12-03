// Copyright 2018-2023 Xanadu Quantum Technologies Inc.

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
 * Defines utility functions for Bitwise operations.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts> // integral, floating_point
#include <numbers>
#include <numeric> // transform_reduce
#include <set>
#include <type_traits> // is_same_v
#include <vector>

#include "Error.hpp"
#include "TypeTraits.hpp" // remove_complex_t

namespace Pennylane::Util {
/**
 * @brief Compile-time scalar real times complex number.
 *
 * @tparam U Precision of real value `a`.
 * @tparam T Precision of complex value `b` and result.
 * @param a Real scalar value.
 * @param b Complex scalar value.
 * @return constexpr std::complex<T>
 */
template <class T, class U = T>
    requires std::integral<U> || std::floating_point<U>
static constexpr auto ConstMult(U a, std::complex<T> b) -> std::complex<T> {
    return {a * b.real(), a * b.imag()};
}

/**
 * @brief Compile-time scalar complex times complex.
 *
 * @tparam U Precision of complex value `a`.
 * @tparam T Precision of complex value `b` and result.
 * @param a Complex scalar value.
 * @param b Complex scalar value.
 * @return constexpr std::complex<T>
 */
template <class T, class U = T>
static constexpr auto ConstMult(std::complex<U> a, std::complex<T> b)
    -> std::complex<T> {
    return {a.real() * b.real() - a.imag() * b.imag(),
            a.real() * b.imag() + a.imag() * b.real()};
}
template <class T, class U = T>
static constexpr auto ConstMultConj(std::complex<U> a, std::complex<T> b)
    -> std::complex<T> {
    return {a.real() * b.real() + a.imag() * b.imag(),
            -a.imag() * b.real() + a.real() * b.imag()};
}

/**
 * @brief Compile-time scalar complex summation.
 *
 * @tparam T Precision of complex value `a` and result.
 * @tparam U Precision of complex value `b`.
 * @param a Complex scalar value.
 * @param b Complex scalar value.
 * @return constexpr std::complex<T>
 */
template <class T, class U = T>
static constexpr auto ConstSum(std::complex<U> a, std::complex<T> b)
    -> std::complex<T> {
    return a + b;
}

/**
 * @brief Return complex value 0.5+0i in the given precision.
 *
 * @tparam T Floating point precision type. Accepts `double` and `float`.
 * @return constexpr std::complex<T>{0.5,0}
 */
template <class T> static constexpr auto HALF() -> std::complex<T> {
    return {0.5, 0}; // NOLINT(cppcoreguidelines-avoid-magic-numbers)
}

/**
 * @brief Return complex value 0.5+0i in the given precision.
 *
 * @tparam ComplexT Complex type.
 * @tparam T Floating point precision type. Accepts `double` and `float`.
 * @return constexpr ComplexT<T>{0.5,0}
 */
template <template <class> class ComplexT, class T>
static constexpr auto HALF() -> ComplexT<T> {
    return {0.5, 0}; // NOLINT(cppcoreguidelines-avoid-magic-numbers)
}

/**
 * @brief Return complex value -1+0i in the given precision.
 *
 * @tparam T Floating point precision type. Accepts `double` and `float`.
 * @return constexpr std::complex<T>{-1,0}
 */
template <class T> static constexpr auto NEGONE() -> std::complex<T> {
    return {-1, 0};
}

/**
 * @brief Return complex value -1+0i in the given precision.
 *
 * @tparam ComplexT Complex type.
 * @tparam T Floating point precision type. Accepts `double` and `float`.
 * @return constexpr ComplexT<T>{-1,0}
 */
template <template <class> class ComplexT, class T>
static constexpr auto NEGONE() -> ComplexT<T> {
    return {-1, 0};
}

/**
 * @brief Return complex value 1+0i in the given precision.
 *
 * @tparam T Floating point precision type. Accepts `double` and `float`.
 * @return constexpr std::complex<T>{1,0}
 */
template <class T> static constexpr auto ONE() -> std::complex<T> {
    return {1, 0};
}

/**
 * @brief Return complex value 1+0i in the given precision.
 *
 * @tparam ComplexT Complex type.
 * @tparam T Floating point precision type. Accepts `double` and `float`.
 * @return constexpr std::complex<T>{1,0}
 */
template <template <class> class ComplexT, class T>
static constexpr auto ONE() -> ComplexT<T> {
    return {1, 0};
}

/**
 * @brief Return complex value 0+0i in the given precision.
 *
 * @tparam T Floating point precision type. Accepts `double` and `float`.
 * @return constexpr std::complex<T>{0,0}
 */
template <class T> static constexpr auto ZERO() -> std::complex<T> {
    return {0, 0};
}

/**
 * @brief Return complex value 0+0i in the given precision.
 *
 * @tparam ComplexT Complex type.
 * @tparam T Floating point precision type. Accepts `double` and `float`.
 * @return constexpr std::complex<T>{0,0}
 */
template <template <class> class ComplexT, class T>
static constexpr auto ZERO() -> ComplexT<T> {
    return {0, 0};
}

/**
 * @brief Return complex value 0+1i in the given precision.
 *
 * @tparam T Floating point precision type. Accepts `double` and `float`.
 * @return constexpr std::complex<T>{0,1}
 */
template <class T> static constexpr auto IMAG() -> std::complex<T> {
    return {0, 1};
}

/**
 * @brief Return complex value 0+1i in the given precision.
 *
 * @tparam ComplexT Complex type.
 * @tparam T Floating point precision type. Accepts `double` and `float`.
 * @return constexpr std::complex<T>{0,1}
 */
template <template <class> class ComplexT, class T>
static constexpr auto IMAG() -> ComplexT<T> {
    return {0, 1};
}

/**
 * @brief Returns sqrt(2) as a compile-time constant.
 *
 * @tparam T Precision of result. `double`, `float` are accepted values.
 * @return constexpr T sqrt(2)
 */
template <class T> static constexpr auto SQRT2() -> T {
#if __cpp_lib_math_constants >= 201907L
    return std::numbers::sqrt2_v<T>;
#else
    if constexpr (std::is_same_v<T, float>) {
        return 0x1.6a09e6p+0F; // NOLINT: To be replaced in C++20
    } else {
        return 0x1.6a09e667f3bcdp+0; // NOLINT: To be replaced in C++20
    }
#endif
}

/**
 * @brief Returns sqrt(2) as a compile-time constant.
 *
 * @tparam ComplexT Complex type.
 * @tparam T Precision of result. `double`, `float` are accepted values.
 * @return constexpr T sqrt(2)
 */
template <template <class> class ComplexT, class T>
static constexpr auto SQRT2() -> ComplexT<T> {
#if __cpp_lib_math_constants >= 201907L
    return std::numbers::sqrt2_v<T>;
#else
    if constexpr (std::is_same_v<T, float>) {
        return 0x1.6a09e6p+0F; // NOLINT: To be replaced in C++20
    } else {
        return 0x1.6a09e667f3bcdp+0; // NOLINT: To be replaced in C++20
    }
#endif
}

/**
 * @brief Returns inverse sqrt(2) as a compile-time constant.
 *
 * @tparam T Precision of result. `double`, `float` are accepted values.
 * @return constexpr T 1/sqrt(2)
 */
template <class T> static constexpr auto INVSQRT2() -> T {
    return {1 / SQRT2<T>()};
}

/**
 * @brief Returns inverse sqrt(2) as a compile-time constant.
 *
 * @tparam ComplexT Complex type.
 * @tparam T Precision of result. `double`, `float` are accepted values.
 * @return constexpr T 1/sqrt(2)
 */
template <template <class> class ComplexT, class T>
static constexpr auto INVSQRT2() -> ComplexT<T> {
    return static_cast<ComplexT<T>>(INVSQRT2<T>());
}

/**
 * @brief Calculates 2^n for some integer n > 0 using bitshifts.
 *
 * @param n the exponent
 * @return value of 2^n
 */
inline auto exp2(const std::size_t &n) -> std::size_t {
    return static_cast<std::size_t>(1) << n;
}

/**
 * @brief Log2 calculation.
 *
 * @param value Value to calculate for.
 * @return std::size_t
 */
inline auto log2(std::size_t value) -> std::size_t {
    return static_cast<std::size_t>(std::log2(value));
}

/**
 * @brief Calculates the decimal value for a qubit, assuming a big-endian
 * convention.
 *
 * @param qubitIndex the index of the qubit in the range [0, qubits)
 * @param qubits the number of qubits in the circuit
 * @return decimal value for the qubit at specified index
 */
inline auto maxDecimalForQubit(std::size_t qubitIndex, std::size_t qubits)
    -> std::size_t {
    PL_ASSERT(qubitIndex < qubits);
    return exp2(qubits - qubitIndex - 1);
}

/**
 * @brief Define a hash function for std::pair
 */
struct PairHash {
    /**
     * @brief A hash function for std::pair
     *
     * @tparam T The type of the first element of the pair
     * @tparam U The type of the first element of the pair
     * @param p A pair to compute hash
     */
    template <typename T, typename U>
    std::size_t operator()(const std::pair<T, U> &p) const {
        return std::hash<T>()(p.first) ^ std::hash<U>()(p.second);
    }
};

/**
 * @brief Iterate over all enum values (if BEGIN and END are defined).
 *
 * @tparam T enum type
 * @tparam Func function to execute
 */
template <class T, class Func> void for_each_enum(Func &&func) {
    for (auto e = T::BEGIN; e != T::END;
         e = static_cast<T>(std::underlying_type_t<T>(e) + 1)) {
        func(e);
    }
}
template <class T, class U, class Func> void for_each_enum(Func &&func) {
    for (auto e1 = T::BEGIN; e1 != T::END;
         e1 = static_cast<T>(std::underlying_type_t<T>(e1) + 1)) {
        for (auto e2 = U::BEGIN; e2 != U::END;
             e2 = static_cast<U>(std::underlying_type_t<U>(e2) + 1)) {
            func(e1, e2);
        }
    }
}

/**
 * @brief Streaming operator for vector data.
 *
 * @tparam T Vector data type.
 * @param os Output stream.
 * @param vec Vector data.
 * @return std::ostream&
 */
template <class T>
inline auto operator<<(std::ostream &os, const std::vector<T> &vec)
    -> std::ostream & {
    os << '[';
    if (!vec.empty()) {
        for (std::size_t i = 0; i < vec.size() - 1; i++) {
            os << vec[i] << ", ";
        }
        os << vec.back();
    }
    os << ']';
    return os;
}

/**
 * @brief Streaming operator for set data.
 *
 * @tparam T Vector data type.
 * @param os Output stream.
 * @param s Set data.
 * @return std::ostream&
 */
template <class T>
inline auto operator<<(std::ostream &os, const std::set<T> &s)
    -> std::ostream & {
    os << '{';
    for (const auto &e : s) {
        os << e << ",";
    }
    os << '}';
    return os;
}

/**
 * @brief @rst
 * Compute the squared norm of a real/complex vector :math:`\sum_k |v_k|^2`
 * @endrst
 *
 * @param data Data pointer
 * @param data_size Size of the data
 */
template <class T>
auto squaredNorm(const T *data, std::size_t data_size) -> remove_complex_t<T> {
    if constexpr (is_complex_v<T>) {
        // complex type
        using PrecisionT = remove_complex_t<T>;
        return std::transform_reduce(
            data, data + data_size, PrecisionT{}, std::plus<PrecisionT>(),
            static_cast<PrecisionT (*)(const std::complex<PrecisionT> &)>(
                &std::norm<PrecisionT>));
    } else {
        using PrecisionT = T;
        return std::transform_reduce(
            data, data + data_size, PrecisionT{}, std::plus<PrecisionT>(),
            static_cast<PrecisionT (*)(PrecisionT)>(std::norm));
    }
}

/**
 * @brief @rst
 * Compute the squared norm of a real/complex vector :math:`\sum_k |v_k|^2`
 * @endrst
 *
 * @param vec std::vector containing data
 */
template <class T, class Alloc>
auto squaredNorm(const std::vector<T, Alloc> &vec) -> remove_complex_t<T> {
    return squaredNorm(vec.data(), vec.size());
}

/**
 * @brief Determines the indices that would sort an array.
 *
 * @tparam T Vector data type.
 * @param arr Array to be inspected.
 * @param length Size of the array
 * @return a vector with indices that would sort the array.
 */
template <typename T>
inline auto sorting_indices(const T *arr, std::size_t length)
    -> std::vector<std::size_t> {
    std::vector<std::size_t> indices(length);
    iota(indices.begin(), indices.end(), 0);

    // indices will be sorted in accordance to the array provided.
    sort(indices.begin(), indices.end(),
         [&arr](std::size_t i1, std::size_t i2) { return arr[i1] < arr[i2]; });

    return indices;
}

/**
 * @brief Determines the indices that would sort a vector.
 *
 * @tparam T Array data type.
 * @param vec Vector to be inspected.
 * @return a vector with indices that would sort the vector.
 */
template <typename T>
inline auto sorting_indices(const std::vector<T> &vec)
    -> std::vector<std::size_t> {
    return sorting_indices(vec.data(), vec.size());
}

/**
 * @brief Generate indices for applying operations.
 *
 * This method will return the statevector indices participating in the
 * application of a gate to a given set of qubits.
 *
 * @param qubitIndices Indices of the qubits to apply operations.
 * @param num_qubits Number of qubits in register.
 * @return std::vector<std::size_t>
 */

inline auto
getIndicesAfterExclusion(const std::vector<std::size_t> &indicesToExclude,
                         std::size_t num_qubits) -> std::vector<std::size_t> {
    std::vector<std::size_t> indices;
    indices.reserve(num_qubits);
    for (std::size_t i = 0; i < num_qubits; i++) {
        indices.emplace_back(i);
    }

    for (auto j : indicesToExclude) {
        for (std::size_t i = 0; i < indices.size(); i++) {
            if (j == indices[i]) {
                indices.erase(indices.begin() + static_cast<int>(i));
            }
        }
    }
    return indices;
}

/**
 * @brief Generate indices for applying operations.
 *
 * This method will return the statevector indices participating in the
 * application of a gate to a given set of qubits.
 *
 * @param qubitIndices Indices of the qubits to apply operations.
 * @param num_qubits Number of qubits in register.
 * @return std::vector<std::size_t>
 */

inline auto generateBitsPatterns(const std::vector<std::size_t> &qubitIndices,
                                 std::size_t num_qubits)
    -> std::vector<std::size_t> {
    std::vector<std::size_t> indices;
    indices.reserve(exp2(qubitIndices.size()));
    indices.emplace_back(0);

    for (std::size_t index_it0 = 0; index_it0 < qubitIndices.size();
         index_it0++) {
        std::size_t index_it = qubitIndices.size() - 1 - index_it0;
        const std::size_t value =
            maxDecimalForQubit(qubitIndices[index_it], num_qubits);

        const std::size_t currentSize = indices.size();
        for (std::size_t j = 0; j < currentSize; j++) {
            indices.emplace_back(indices[j] + value);
        }
    }
    return indices;
}
/**
 * @brief Determines the transposed index of a tensor stored linearly.
 *  This function assumes each axis will have a length of 2 (|0>, |1>).
 *
 * @param ind index after transposition.
 * @param new_axes new axes distribution.
 * @return unsigned int with the new transposed index.
 */
inline auto transposed_state_index(std::size_t ind,
                                   const std::vector<std::size_t> &new_axes)
    -> std::size_t {
    std::size_t new_index = 0;
    const std::size_t max_axis = new_axes.size() - 1;
    // NOLINTNEXTLINE(modernize-loop-convert)
    for (auto axis = new_axes.rbegin(); axis != new_axes.rend(); ++axis) {
        new_index += (ind % 2) << (max_axis - *axis);
        ind /= 2;
    }
    return new_index;
}

/**
 * @brief Template for the transposition of state tensors,
 * axes are assumed to have a length of 2 (|0>, |1>).
 *
 * @tparam T Tensor data type.
 * @param tensor Tensor to be transposed.
 * @param new_axes new axes distribution.
 * @return Transposed Tensor.
 */
template <typename T>
auto transpose_state_tensor(const std::vector<T> &tensor,
                            const std::vector<std::size_t> &new_axes)
    -> std::vector<T> {
    std::vector<T> transposed_tensor(tensor.size());
    for (std::size_t ind = 0; ind < tensor.size(); ind++) {
        transposed_tensor[ind] = tensor[transposed_state_index(ind, new_axes)];
    }
    return transposed_tensor;
}

/**
 * @brief Kronecker product of two diagonal matrices. Only diagonal elements are
 * stored.
 *
 * @tparam T Data type.
 * @param diagA A vector containing the values of a diagonal matrix.
 * @param diagB A vector containing the values of a diagonal matrix.
 * @return kronAB A vector containing the diagonal values of the Kronecker
 * product.
 */
template <typename T>
auto kronProd(const std::vector<T> &diagA, const std::vector<T> &diagB)
    -> std::vector<T> {
    std::vector<T> result(diagA.size() * diagB.size(), 0);

    for (std::size_t i = 0; i < diagA.size(); i++) {
        for (std::size_t j = 0; j < diagB.size(); j++) {
            result[i * diagB.size() + j] = diagA[i] * diagB[j];
        }
    }

    return result;
}

/**
 * @brief Check if a matrix is a Hermitian matrix.
 *
 * @tparam T Data type.
 *
 * @param n Number of columns.
 * @param lda Number of rows.
 * @param mat A matrix to be checked.
 *
 * @return is_Hermitian Is the matrix a Hermitian matrix or not.
 */
template <typename T>
bool is_Hermitian(std::size_t n, std::size_t lda,
                  const std::vector<std::complex<T>> &mat) {
    // TODO OMP support
    for (std::size_t i = 0; i < n; i++) {
        for (std::size_t j = i + 1; j < lda; j++) {
            if (mat[j + i * lda] != std::conj(mat[i + j * n])) {
                return false;
            }
        }
    }
    return true;
}

template <typename T0, typename T1>
std::vector<T1> cast_vector(const std::vector<T0> &vec) {
    std::vector<T1> result(vec.size());
    std::transform(vec.begin(), vec.end(), result.begin(),
                   [&](T0 x) { return static_cast<T1>(x); });
    return result;
}

/**
 * @brief Check if two vectors are disjoint.
 * @tparam T Data type.
 * @param v1 First vector.
 * @param v2 Second vector.
 *
 * @return bool True if the vectors are disjoint, false otherwise.
 */
template <typename T = std::size_t>
inline bool areVecsDisjoint(const std::vector<T> &v1,
                            const std::vector<T> &v2) {
    std::set<T> s0(v1.begin(), v1.end());
    for (const auto &element : v2) {
        if (s0.find(element) != s0.end()) {
            return false;
        }
    }
    return true;
}

/**
 * @brief Check if an element is in a vector.
 * @tparam T Data type.
 * @param vec Vector to check.
 * @param element Element to check for.
 *
 * @return bool True if the element is in the vector, false otherwise.
 */
template <typename T>
inline bool isElementInVector(const std::vector<T> &vec, const T &element) {
    return std::any_of(vec.begin(), vec.end(), [&](const T &current_element) {
        return current_element == element;
    });
}

/**
 * @brief Find an element in a vector.
 * @tparam T Data type.
 * @param vec Vector to check.
 * @param element Element to find.
 *
 * @return std::vector<T>::const_iterator Iterator to the found element, or
 * vec.end() if the element is not found.
 */
template <typename T>
inline auto findElementInVector(const std::vector<T> &vec, const T &element) {
    return std::find(vec.begin(), vec.end(), element);
}

/**
 * @brief Get the index of an element in a vector.
 * @tparam T Data type.
 * @param vec Vector to check.
 * @param element Element to find.
 *
 * @return std::size_t Index of the found element.
 * @throws Error if the element is not found in the vector.
 */
template <typename T>
inline std::size_t getElementIndexInVector(const std::vector<T> &vec,
                                           const T &element) {
    auto it = findElementInVector(vec, element);
    if (it != vec.end()) {
        return std::distance(vec.begin(), it);
    }
    PL_ABORT("Element not in vector");
}

inline std::size_t getRevWireIndex(const std::vector<std::size_t> &wires,
                                   std::size_t element_index) {
    PL_ABORT_IF(element_index >= wires.size(),
                "Element index is out of bounds for the given wires.");
    return wires.size() - 1 - element_index;
}

/**
 * @brief Helper function to safely reinterpret const data pointers
 *
 * This function assumes that DestType and SrcType have compatible memory
 * layouts
 *
 * @tparam DestType Destination type
 * @tparam SrcType Source type
 * @param src_ptr Pointer to source data
 * @return const DestType* Reinterpreted pointer to the same data
 */
template <typename DestType, typename SrcType>
inline auto PL_reinterpret_cast(const SrcType *src_ptr) -> const DestType * {
    static_assert(sizeof(DestType) == sizeof(SrcType),
                  "Types must have the same size for reinterpretation");
    static_assert(alignof(DestType) == alignof(SrcType),
                  "Types must have the same alignment for reinterpretation");
    return reinterpret_cast<const DestType *>(src_ptr);
}

/**
 * @brief Helper function to safely reinterpret non-const data pointers
 *
 * This function assumes that DestType and SrcType have compatible memory
 * layouts
 *
 * @tparam DestType Destination type
 * @tparam SrcType Source type
 * @param src_ptr Pointer to source data
 * @return DestType* Reinterpreted pointer to the same data
 */
template <typename DestType, typename SrcType>
inline auto PL_reinterpret_cast(SrcType *src_ptr) -> DestType * {
    static_assert(sizeof(DestType) == sizeof(SrcType),
                  "Types must have the same size for reinterpretation");
    static_assert(alignof(DestType) == alignof(SrcType),
                  "Types must have the same alignment for reinterpretation");
    return reinterpret_cast<DestType *>(src_ptr);
}

/**
 * @brief Compute purity of the released subsystem from released parts.
 *
 * Purity Tr(ρ^2) measures how pure a quantum state is:
 *   - Tr(ρ^2) = 1: pure state (not entangled with active qubits)
 *   - Tr(ρ^2) < 1: mixed state (entangled)
 *
 * See https://en.wikipedia.org/wiki/Purity_(quantum_mechanics) for details.
 *
 * Formula: Tr(ρ^2) = Σ_i,j |Σ_a released_parts[a][i] *
 * conj(released_parts[a][j])|^2 Where a indexes over active states.
 *
 * @tparam ComplexT Complex number type
 * @param released_parts Vector of released parts indexed by active state
 *                       {active -> [released] for all active \in active states}
 * @return Purity value
 */
template <class ComplexT>
inline auto
computePurityFromParts(const std::vector<std::vector<ComplexT>> &released_parts)
    -> std::decay_t<decltype(std::declval<ComplexT>().real())> {
    if (released_parts.empty()) {
        return 0.0;
    }

    using PrecisionT = std::decay_t<decltype(std::declval<ComplexT>().real())>;
    const size_t active_space_size = released_parts.size();

    const size_t released_space_size = released_parts[0].size();

    PrecisionT purity = 0.0;

    for (size_t i = 0; i < released_space_size; i++) {
        for (size_t j = 0; j < released_space_size; j++) {
            ComplexT rho_ij{0.0, 0.0};
            for (size_t a = 0; a < active_space_size; a++) {
                rho_ij +=
                    released_parts[a][i] * std::conj(released_parts[a][j]);
            }
            purity += std::norm(rho_ij);
        }
    }

    return purity;
}
} // namespace Pennylane::Util
