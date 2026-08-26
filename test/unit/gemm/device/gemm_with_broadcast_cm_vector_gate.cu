/***************************************************************************************************
 * Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
/*! \file
    \brief Tests that ColumnMajor outputs with broadcast operands are rejected by
           GemmUniversalWithBroadcast / GemmUniversalStreamkWithBroadcast
*/

#include "../../common/cutlass_unit_test.h"

#include "cutlass/cutlass.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/gemm/device/gemm_universal_with_broadcast.h"
#include "cutlass/gemm/device/gemm_universal_streamk_with_broadcast.h"

#if defined(CUTLASS_ARCH_MMA_SM80_SUPPORTED)

/////////////////////////////////////////////////////////////////////////////////////////////////

using ElementInput = cutlass::half_t;
using ElementOutput = cutlass::half_t;
using ElementAccumulator = float;

using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::RowMajor;
// ColumnMajor output selects the wrapper specialization that formulates a
// transposed problem for the underlying RowMajor operator.
using LayoutOutput = cutlass::layout::ColumnMajor;

using MMAOp = cutlass::arch::OpClassTensorOp;
using SmArch = cutlass::arch::Sm80;
using ThreadblockShape = cutlass::gemm::GemmShape<128, 128, 32>;
using WarpShape = cutlass::gemm::GemmShape<64, 64, 32>;
using InstructionShape = cutlass::gemm::GemmShape<16, 8, 16>;
using SwizzleThreadBlock = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
constexpr int NumStages = 4;
constexpr int AlignmentA = 8;
constexpr int AlignmentB = 8;

using EpilogueOp =
    cutlass::epilogue::thread::LinearCombinationBiasElementwise<ElementOutput,
                                                                ElementAccumulator,
                                                                ElementAccumulator,
                                                                ElementOutput,
                                                                ElementOutput,
                                                                8>;

struct Config {
  using Basic = cutlass::gemm::device::GemmUniversalWithBroadcast<
    ElementInput, LayoutA,
    ElementInput, LayoutB,
    ElementOutput, LayoutOutput,
    ElementAccumulator,
    MMAOp,
    SmArch,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    EpilogueOp,
    SwizzleThreadBlock,
    NumStages,
    AlignmentA,
    AlignmentB>;

  // The stream-K fused-epilogue kernel requires the stream-K swizzle.
  using StreamKSwizzle = cutlass::gemm::threadblock::ThreadblockSwizzleStreamK;

  using StreamK = cutlass::gemm::device::GemmUniversalStreamkWithBroadcast<
    ElementInput, LayoutA,
    ElementInput, LayoutB,
    ElementOutput, LayoutOutput,
    ElementAccumulator,
    MMAOp,
    SmArch,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    EpilogueOp,
    StreamKSwizzle,
    NumStages,
    AlignmentA,
    AlignmentB>;
};

template <typename Operator>
static cutlass::Status try_can_implement(void *vector_ptr, void *tensor_ptr) {
  cutlass::device_memory::allocation<uint8_t> dummy_a(4096);
  cutlass::device_memory::allocation<uint8_t> dummy_b(4096);
  cutlass::device_memory::allocation<uint8_t> dummy_c(4096);
  cutlass::device_memory::allocation<uint8_t> dummy_d(4096);

  typename Operator::Arguments args(
    cutlass::gemm::GemmUniversalMode::kGemm,
    {256, 256, 256},
    1,
    typename Operator::EpilogueOutputOp::Params(),
    dummy_a.get(),
    dummy_b.get(),
    dummy_c.get(),
    dummy_d.get(),
    vector_ptr,
    tensor_ptr,
    0, 0, 0, 0, 0, 0,
    256, 256, 256, 256, 0, 0);

  return Operator::can_implement(args);
}

/////////////////////////////////////////////////////////////////////////////////////////////////

TEST(SM80_Device_GemmUniversalWithBroadcast_VectorGate_CM,
     column_major_output_rejects_broadcast_vector_basic) {
  EXPECT_EQ(try_can_implement<Config::Basic>(
                reinterpret_cast<void *>(0x1000), nullptr),
            cutlass::Status::kErrorNotSupported);

  EXPECT_EQ(try_can_implement<
                Config::Basic>(
                reinterpret_cast<void *>(0x1000), reinterpret_cast<void *>(0x1000)),
            cutlass::Status::kErrorNotSupported);
}

TEST(SM80_Device_GemmUniversalWithBroadcast_VectorGate_CM,
     column_major_output_without_operands_allowed_basic) {
  EXPECT_EQ(try_can_implement<
                Config::Basic>(
                nullptr, nullptr),
            cutlass::Status::kSuccess);
}

TEST(SM80_Device_GemmUniversalWithBroadcast_VectorGate_CM,
     column_major_output_vector_gate_streamk) {
  EXPECT_EQ(try_can_implement<Config::StreamK>(reinterpret_cast<void *>(0x1000), nullptr),
            cutlass::Status::kErrorNotSupported);

  EXPECT_EQ(try_can_implement<Config::StreamK>(nullptr, reinterpret_cast<void *>(0x1000)),
            cutlass::Status::kErrorNotSupported);

  EXPECT_EQ(try_can_implement<Config::StreamK>(nullptr, nullptr),
            cutlass::Status::kSuccess);
}

/////////////////////////////////////////////////////////////////////////////////////////////////

#endif  // #if defined(CUTLASS_ARCH_MMA_SM80_SUPPORTED)

/////////////////////////////////////////////////////////////////////////////////////////////////
