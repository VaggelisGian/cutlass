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
    \brief Tests that the rank-2K grouped GEMM rejects null host problem sizes,
           and that GEMV batch grids clamp instead of wrapping
*/

#include "../../common/cutlass_unit_test.h"

#include "cutlass/cutlass.h"
#include "cutlass/blas3.h"
#include "cutlass/gemm/device/gemv.h"
#include "cutlass/gemm/kernel/gemv.h"
#include "cutlass/gemm/kernel/rank_2k_grouped.h"
#include "cutlass/gemm/kernel/default_rank_2k_grouped.h"
#include "cutlass/gemm/device/rank_2k_grouped.h"

#if defined(CUTLASS_ARCH_MMA_SM80_SUPPORTED)

/////////////////////////////////////////////////////////////////////////////////////////////////

// Configuration mirrors the syr2k grouped unit tests.

TEST(SM80_Device_Rank2KGrouped_GroupScheduleModeGate, host_precompute_requires_host_problem_sizes) {

  using ElementA = cutlass::complex<double>;
  using LayoutA = cutlass::layout::ColumnMajor;
  using ElementC = cutlass::complex<double>;
  using LayoutC = cutlass::layout::ColumnMajor;
  using ElementAccumulator = cutlass::complex<double>;

  using Rank2KKernel = typename cutlass::gemm::kernel::DefaultRank2KGrouped<
    ElementA, LayoutA, cutlass::ComplexTransform::kNone, 1,
    ElementA, LayoutA, cutlass::ComplexTransform::kNone, 1,
    ElementC, LayoutC, cutlass::FillMode::kLower,
    ElementAccumulator,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<32, 32, 16>,
    cutlass::gemm::GemmShape<16, 16, 16>,
    cutlass::gemm::GemmShape<8, 8, 4>,
    cutlass::epilogue::thread::LinearCombination<ElementC, 1, ElementAccumulator, ElementAccumulator>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    3,  // kStages
    cutlass::arch::OpMultiplyAddComplex,
    cutlass::BlasMode::kSymmetric,
    cutlass::gemm::kernel::GroupScheduleMode::kHostPrecompute>::Rank2Kkernel;

  using Rank2K = cutlass::gemm::device::Rank2KGrouped<Rank2KKernel>;

  typename Rank2K::Arguments args_null;
  EXPECT_EQ(Rank2K::can_implement(args_null),
            cutlass::Status::kErrorInvalidProblem);

  typename Rank2K::Arguments args_present;
  static cutlass::gemm::GemmCoord dummy_sizes[1] = {};
  args_present.host_problem_sizes = dummy_sizes;
  EXPECT_EQ(Rank2K::can_implement(args_present),
            cutlass::Status::kSuccess);
}

/////////////////////////////////////////////////////////////////////////////////////////////////

namespace {

template <typename LayoutA>
struct GemvRowMajorConfig {
  using ElementInput = cutlass::half_t;
  using ElementOutput = cutlass::half_t;
  using ElementAccumulator = float;
  static int const kElementsPerAccess = 8;

  using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
      ElementOutput, 1, ElementAccumulator, ElementAccumulator>;

  using Gemv = cutlass::gemm::device::Gemv<
      cutlass::gemm::kernel::Gemv<
          ElementInput,
          LayoutA,
          ElementInput,
          ElementOutput,
          ElementAccumulator,
          EpilogueOp,
          kElementsPerAccess>>;
};

}  // namespace

TEST(SM50_Device_Gemv_BatchGridClamp, batch_grid_z_clamps_instead_of_wrapping) {

  {
    using Gemv = GemvRowMajorConfig<cutlass::layout::RowMajor>::Gemv;
    typename Gemv::Arguments args;
    args.problem_size = {4096, 8};
    args.batch_count = 131072;

    dim3 block = Gemv::get_block_shape();
    dim3 grid = Gemv::get_grid_shape(args, block);
    EXPECT_EQ(grid.z, 65535u);

    args.batch_count = 4;
    grid = Gemv::get_grid_shape(args, block);
    EXPECT_EQ(grid.z, 4u);
  }

  {
    using Gemv = GemvRowMajorConfig<cutlass::layout::ColumnMajor>::Gemv;
    typename Gemv::Arguments args;
    args.problem_size = {4096, 8};
    args.batch_count = 65536;

    dim3 block = Gemv::get_block_shape();
    dim3 grid = Gemv::get_grid_shape(args, block);
    EXPECT_EQ(grid.z, 65535u);
  }
}

/////////////////////////////////////////////////////////////////////////////////////////////////

#endif  // #if defined(CUTLASS_ARCH_MMA_SM80_SUPPORTED)

/////////////////////////////////////////////////////////////////////////////////////////////////
