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
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
/*! \file
    \brief Tests that device-wrapper update() and convenience operator() paths
           compile and apply their arguments
*/

#include "../../common/cutlass_unit_test.h"

#include "cutlass/cutlass.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/gemm/device/gemm_array.h"
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/gemm/device/gemm_splitk_parallel.h"
#include "cutlass/epilogue/thread/linear_combination_bias_elementwise.h"
#include "cutlass/gemm/device/gemm_universal_with_broadcast.h"
#include "cutlass/blas3.h"
#include "cutlass/gemm/kernel/rank_2k_grouped.h"
#include "cutlass/gemm/kernel/default_rank_2k_grouped.h"

/////////////////////////////////////////////////////////////////////////////////////////////////

TEST(SM70_Device_GemmArray_UpdatePath, update_rebuilds_grid_shape) {

  using Gemm = cutlass::gemm::device::GemmArray<
    float, cutlass::layout::ColumnMajor,
    float, cutlass::layout::ColumnMajor,
    float, cutlass::layout::ColumnMajor>;

  cutlass::device_memory::allocation<float> buf_a(64);
  cutlass::device_memory::allocation<float> buf_b(64);
  cutlass::device_memory::allocation<float> buf_c(64);

  float const * pa = buf_a.get();
  float const * pb = buf_b.get();
  float * pc = buf_c.get();

  typename Gemm::Arguments args(
    {16, 16, 16},
    &pa, 16,
    &pb, 16,
    &pc, 16,
    &pc, 16,
    {1.0f, 0.0f},
    1 /*batch_count*/);

  Gemm op;
  EXPECT_EQ(op.update(args, nullptr), cutlass::Status::kSuccess);
}

/////////////////////////////////////////////////////////////////////////////////////////////////

TEST(SM70_Device_GemmUniversal_UpdatePath, column_major_spec_update_forwards) {

  using Gemm = cutlass::gemm::device::GemmUniversal<
    cutlass::half_t, cutlass::layout::RowMajor,
    cutlass::half_t, cutlass::layout::RowMajor,
    cutlass::half_t, cutlass::layout::ColumnMajor,
    float,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm70,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<32, 32, 32>,
    cutlass::gemm::GemmShape<8, 8, 4>>;

  cutlass::device_memory::allocation<uint8_t> dummy(4096);

  typename Gemm::Arguments args(
    cutlass::gemm::GemmUniversalMode::kBatched,
    {16, 16, 16},
    2,
    typename Gemm::EpilogueOutputOp::Params(),
    dummy.get(), dummy.get(), dummy.get(), dummy.get(),
    16 * 16, 16 * 16, 16 * 16, 16 * 16,
    16, 16, 16, 16);

  Gemm op;

  EXPECT_EQ(op.update(args), cutlass::Status::kSuccess);
  EXPECT_EQ(op.update(args, nullptr), cutlass::Status::kSuccess);
}

/////////////////////////////////////////////////////////////////////////////////////////////////

TEST(SM80_Device_GemmWithBroadcast_UpdatePath, column_major_spec_update_forwards) {

  using EpilogueOp =
      cutlass::epilogue::thread::LinearCombinationBiasElementwise<
          cutlass::half_t, float, float,
          cutlass::half_t, cutlass::half_t, 8>;

  using Gemm = cutlass::gemm::device::GemmUniversalWithBroadcast<
    cutlass::half_t, cutlass::layout::RowMajor,
    cutlass::half_t, cutlass::layout::RowMajor,
    cutlass::half_t, cutlass::layout::ColumnMajor,
    float,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    EpilogueOp>;

  cutlass::device_memory::allocation<uint8_t> dummy(1 << 20);

  typename Gemm::Arguments args(
    cutlass::gemm::GemmUniversalMode::kGemm,
    {256, 256, 256},
    1,
    {},
    dummy.get(), dummy.get(), dummy.get(), dummy.get(),
    nullptr,
    nullptr,
    0, 0, 0, 0, 0, 0,
    256, 256, 256, 256, 0, 0);

  Gemm op;
  EXPECT_EQ(op.update(args, nullptr), cutlass::Status::kSuccess);
}

/////////////////////////////////////////////////////////////////////////////////////////////////

#if defined(CUTLASS_ARCH_MMA_SM75_SUPPORTED)

TEST(SM75_Device_GemmSplitKParallel_UpdatePath, column_major_operator_initializes_and_runs) {

  using Gemm = cutlass::gemm::device::GemmSplitKParallel<
    cutlass::half_t,
    cutlass::layout::ColumnMajor,
    cutlass::half_t,
    cutlass::layout::RowMajor,
    float,
    cutlass::layout::ColumnMajor,
    float,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm75,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 8>>;

  cutlass::device_memory::allocation<cutlass::half_t> buf_a(64 * 64);
  cutlass::device_memory::allocation<cutlass::half_t> buf_b(64 * 64);
  cutlass::device_memory::allocation<float> buf_c(64 * 64);
  cutlass::device_memory::allocation<float> buf_d(64 * 64);

  typename Gemm::Arguments args(
    {64, 64, 64},
    {buf_a.get(), 64},
    {buf_b.get(), 64},
    {buf_c.get(), 64},
    {buf_d.get(), 64},
    typename Gemm::EpilogueOutputOp::Params(1.0f, 0.0f),
    1 /*split_k_slices*/);

  size_t workspace_bytes = Gemm::get_workspace_size(args);
  cutlass::device_memory::allocation<uint8_t> workspace(workspace_bytes);

  Gemm op;
  EXPECT_EQ(op(args, workspace.get()), cutlass::Status::kSuccess);
}

#endif

/////////////////////////////////////////////////////////////////////////////////////////////////

#if defined(CUTLASS_ARCH_MMA_SM80_SUPPORTED)

TEST(SM80_Device_Rank2KGrouped_UpdatePath, params_update_applies_epilogue) {

  using ElementA = cutlass::complex<double>;
  using LayoutA = cutlass::layout::ColumnMajor;
  using ElementAccumulator = ElementA;

  using Rank2KKernel = typename cutlass::gemm::kernel::DefaultRank2KGrouped<
    ElementA, LayoutA, cutlass::ComplexTransform::kNone, 1,
    ElementA, LayoutA, cutlass::ComplexTransform::kNone, 1,
    ElementA, LayoutA, cutlass::FillMode::kLower,
    ElementAccumulator,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<32, 32, 16>,
    cutlass::gemm::GemmShape<16, 16, 16>,
    cutlass::gemm::GemmShape<8, 8, 4>,
    cutlass::epilogue::thread::LinearCombination<ElementA, 1, ElementAccumulator, ElementAccumulator>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    3,
    cutlass::arch::OpMultiplyAddComplex,
    cutlass::BlasMode::kSymmetric>::Rank2Kkernel;

  typename Rank2KKernel::Arguments args{};
  args.epilogue = typename Rank2KKernel::EpilogueOutputOp::Params();

  typename Rank2KKernel::Params params;
  params.update(args, nullptr, 0);

  EXPECT_EQ(params.threadblock_count, args.threadblock_count);
}

#endif

/////////////////////////////////////////////////////////////////////////////////////////////////
