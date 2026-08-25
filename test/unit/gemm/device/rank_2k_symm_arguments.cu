/***************************************************************************************************
 * Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#include "../../common/cutlass_unit_test.h"

#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/kernel/rank_2k_universal.h"
#include "cutlass/gemm/kernel/symm_universal.h"
#include "cutlass/layout/matrix.h"

using namespace cutlass;

namespace {

// Minimal scaffolding so the Arguments constructors can be instantiated
//   without a full kernel configuration. Only the type-level surface the
//   kernel struct derives at class scope is provided.
struct DummyOutputOp {
  using Params = int;
};

struct DummyAccessType {
  static int const kElements = 4;
};

struct DummyIteratorA {
  using Element = float;
  using Layout = layout::ColumnMajor;
  using AccessType = DummyAccessType;
};

struct DummyIteratorB {
  using Element = float;
  using Layout = layout::RowMajor;
  using AccessType = DummyAccessType;
};

struct DummyOperatorClassTag { };
struct DummyArchTag { };

struct DummyOperator {
  using OperatorClass = DummyOperatorClassTag;
  using Shape = gemm::GemmShape<1, 1, 1>;
};

struct DummyPolicyOperation {
  using InstructionShape = gemm::GemmShape<1, 1, 1>;
};

struct DummyPolicy {
  using Operator = DummyPolicyOperation;
};

struct DummyMma {
  using IteratorA = DummyIteratorA;
  using IteratorB = DummyIteratorB;
  static ComplexTransform const kTransformA = ComplexTransform::kNone;
  static ComplexTransform const kTransformB = ComplexTransform::kNone;
  using Operator = DummyOperator;
  using Shape = gemm::GemmShape<64, 64, 32>;
  using Policy = DummyPolicy;
  using ArchTag = DummyArchTag;
  static int const kStages = 2;
  using WarpCount = gemm::GemmShape<1, 1, 1>;
};

struct DummyOutputTileIterator {
  using Layout = layout::ColumnMajor;
  using Element = float;
  static int const kElementsPerAccess = 1;
};

struct DummyEpilogue {
  using OutputOp = DummyOutputOp;
  using OutputTileIterator = DummyOutputTileIterator;
};

struct DummySwizzle { };

constexpr int64_t kStrideA = 128;
constexpr int64_t kStrideB = 200;

} // namespace

TEST(Rank2KArguments, stores_batch_stride_B)
{
  using Kernel = gemm::kernel::Rank2KUniversal<
    DummyMma, DummyMma, DummyEpilogue, DummySwizzle,
    FillMode::kLower, BlasMode::kSymmetric>;

  typename Kernel::Arguments args(
    gemm::GemmUniversalMode::kBatched,
    {64, 64, 32},
    3,
    7,  // epilogue params
    nullptr, nullptr, nullptr, nullptr,
    kStrideA, kStrideB, 256, 512,
    64, 64, 64, 64);

  ASSERT_EQ(args.batch_stride_A, kStrideA);
  ASSERT_EQ(args.batch_stride_B, kStrideB);

  // The transposed form swaps A and B; both strides must stay meaningful.
  auto transposed = args.transposed_problem();
  ASSERT_EQ(transposed.batch_stride_A, kStrideB);
  ASSERT_EQ(transposed.batch_stride_B, kStrideA);
}

TEST(SymmArguments, stores_batch_stride_B)
{
  using Kernel = gemm::kernel::SymmUniversal<
    DummyMma, DummyMma, DummyEpilogue, DummySwizzle,
    SideMode::kLeft, FillMode::kLower>;

  typename Kernel::Arguments args(
    gemm::GemmUniversalMode::kBatched,
    {64, 64, 32},
    3,
    7,  // epilogue params
    nullptr, nullptr, nullptr, nullptr,
    kStrideA, kStrideB, 256, 512,
    64, 64, 64, 64);

  ASSERT_EQ(args.batch_stride_A, kStrideA);
  ASSERT_EQ(args.batch_stride_B, kStrideB);

  auto swapped = args.swapped_matrices();
  ASSERT_EQ(swapped.batch_stride_A, kStrideB);
  ASSERT_EQ(swapped.batch_stride_B, kStrideA);
}
