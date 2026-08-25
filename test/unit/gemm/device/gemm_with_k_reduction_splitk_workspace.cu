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
    \brief Tests for GemmUniversalBase workspace initialization across split-K modes
*/

#include "../../common/cutlass_unit_test.h"

#include "cutlass/cutlass.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/gemm/device/gemm_with_k_reduction.h"
#include "cutlass/gemm/kernel/default_gemm_with_k_reduction.h"

#if defined(CUTLASS_ARCH_MMA_SM80_SUPPORTED)

/////////////////////////////////////////////////////////////////////////////////////////////////

// Configuration mirrors example 23 (Ampere operand-K reduction fusion).

using ElementInputA = cutlass::bfloat16_t;
using ElementInputB = cutlass::bfloat16_t;
using ElementOutput = cutlass::bfloat16_t;
using ElementAccumulator = float;
using ElementComputeEpilogue = float;

using LayoutInputA = cutlass::layout::ColumnMajor;
using LayoutInputB = cutlass::layout::RowMajor;
using LayoutOutput = cutlass::layout::RowMajor;

using MMAOp = cutlass::arch::OpClassTensorOp;
using SmArch = cutlass::arch::Sm80;
using ThreadblockShape = cutlass::gemm::GemmShape<128, 128, 32>;
using WarpShape = cutlass::gemm::GemmShape<64, 64, 32>;
using InstructionShape = cutlass::gemm::GemmShape<16, 8, 16>;
using SwizzleThreadBlock = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>;
constexpr int NumStages = 4;
constexpr bool ReduceKForA = true;
constexpr int AlignmentA = 8;
constexpr int AlignmentB = 8;

using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
  ElementOutput,
  128 / cutlass::sizeof_bits<ElementOutput>::value,
  ElementAccumulator,
  ElementComputeEpilogue>;

using GemmKReduction = cutlass::gemm::device::GemmWithKReduction<
  ElementInputA, LayoutInputA,
  ElementInputB, LayoutInputB,
  ElementOutput, LayoutOutput,
  ElementAccumulator,
  MMAOp,
  ReduceKForA,
  SmArch,
  ThreadblockShape,
  WarpShape,
  InstructionShape,
  EpilogueOp,
  SwizzleThreadBlock,
  NumStages,
  AlignmentA,
  AlignmentB,
  cutlass::arch::OpMultiplyAdd,
  cutlass::ComplexTransform::kNone,
  cutlass::ComplexTransform::kNone
>;

// Exposes protected Params members so the test can observe where initialize()
// pointed the kernel outputs.
struct ProbeGemm : GemmKReduction {
  void const * output_ptr() const { return params_.ptr_D; }
  void const * reduction_ptr() const { return params_.ptr_gemm_k_reduction; }
  int grid_k() const { return params_.grid_tiled_shape.k(); }
};

/////////////////////////////////////////////////////////////////////////////////////////////////

TEST(SM80_Device_GemmWithKReduction_SplitK_Workspace, splitk_parallel_outputs_point_into_workspace) {

  cutlass::gemm::GemmCoord problem{256, 192, 256};
  int const kSlices = 4;

  int64_t const batch_stride_D = int64_t(problem.m()) * problem.n();

  cutlass::device_memory::allocation<uint8_t> dummy_a(4096);
  cutlass::device_memory::allocation<uint8_t> dummy_b(4096);
  cutlass::device_memory::allocation<uint8_t> dummy_c(4096);
  cutlass::device_memory::allocation<uint8_t> user_d(4096);
  cutlass::device_memory::allocation<uint8_t> user_vec(4096);

  GemmKReduction::Arguments args(
    cutlass::gemm::GemmUniversalMode::kGemmSplitKParallel,
    problem,
    kSlices,
    typename EpilogueOp::Params(ElementAccumulator(1), ElementAccumulator(0)),
    dummy_a.get(),
    dummy_b.get(),
    dummy_c.get(),
    user_d.get(),
    user_vec.get(),
    0, 0, 0, batch_stride_D, 0,
    problem.k(), problem.k(), problem.n(), problem.n(), 1);

  size_t workspace_bytes = GemmKReduction::get_workspace_size(args);
  EXPECT_GT(workspace_bytes, size_t(0));

  cutlass::device_memory::allocation<uint8_t> workspace(workspace_bytes);

  ProbeGemm op;
  EXPECT_EQ(op.initialize(args, workspace.get()), cutlass::Status::kSuccess);

  // The GEMM partials and the reduced K vector must land inside the
  // workspace, never in the caller's buffers.
  EXPECT_EQ(op.output_ptr(), static_cast<void const *>(workspace.get()));
  uint8_t const * reduction_base = workspace.get()
      + sizeof(ElementOutput) * size_t(batch_stride_D) * size_t(op.grid_k());
  EXPECT_EQ(static_cast<uint8_t const *>(op.reduction_ptr()), reduction_base);
  EXPECT_EQ(op.grid_k(), kSlices);
}

TEST(SM80_Device_GemmWithKReduction_SplitK_Workspace, serial_splitk_keeps_caller_output) {

  cutlass::gemm::GemmCoord problem{256, 192, 256};
  int const kSlices = 4;

  int64_t const batch_stride_D = int64_t(problem.m()) * problem.n();

  cutlass::device_memory::allocation<uint8_t> dummy_a(4096);
  cutlass::device_memory::allocation<uint8_t> dummy_b(4096);
  cutlass::device_memory::allocation<uint8_t> dummy_c(4096);
  cutlass::device_memory::allocation<uint8_t> user_d(4096);
  cutlass::device_memory::allocation<uint8_t> user_vec(4096);

  GemmKReduction::Arguments args(
    cutlass::gemm::GemmUniversalMode::kGemm,
    problem,
    kSlices,
    typename EpilogueOp::Params(ElementAccumulator(1), ElementAccumulator(0)),
    dummy_a.get(),
    dummy_b.get(),
    dummy_c.get(),
    user_d.get(),
    user_vec.get(),
    0, 0, 0, batch_stride_D, 0,
    problem.k(), problem.k(), problem.n(), problem.n(), 1);

  size_t workspace_bytes = GemmKReduction::get_workspace_size(args);
  EXPECT_GT(workspace_bytes, size_t(0));

  cutlass::device_memory::allocation<uint8_t> workspace(workspace_bytes);

  ProbeGemm op;
  EXPECT_EQ(op.initialize(args, workspace.get()), cutlass::Status::kSuccess);

  // Serial split-K accumulates through the epilogue directly into D; only
  // the semaphore may live in the workspace.
  EXPECT_EQ(op.output_ptr(), static_cast<void const *>(user_d.get()));
}

/////////////////////////////////////////////////////////////////////////////////////////////////

#endif  // #if defined(CUTLASS_ARCH_MMA_SM80_SUPPORTED)

/////////////////////////////////////////////////////////////////////////////////////////////////
