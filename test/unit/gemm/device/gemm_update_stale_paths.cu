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
    \brief Tests that update() applies the same argument transforms as
           initialize() for right-side SYMM and split-K parallel scaling
*/

#include "../../common/cutlass_unit_test.h"

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/symm.h"
#include "cutlass/gemm/device/trmm.h"
#include "cutlass/gemm/device/gemm_splitk_parallel.h"
#include "cutlass/util/host_tensor.h"
#include "cutlass/util/reference/host/tensor_fill.h"
#include "cutlass/util/reference/host/tensor_compare.h"

/////////////////////////////////////////////////////////////////////////////////////////////////

namespace {

template <typename ElementC>
::testing::AssertionResult outputs_equal(
    char const *what,
    cutlass::HostTensor<ElementC, cutlass::layout::ColumnMajor> const &x,
    cutlass::HostTensor<ElementC, cutlass::layout::ColumnMajor> const &y) {

  int const rows = int(x.extent().row());
  for (int i = 0; i < int(x.size()); ++i) {
    float xv = float(x.host_view().at({i % rows, i / rows}));
    float yv = float(y.host_view().at({i % rows, i / rows}));
    if (xv != yv) {
      return ::testing::AssertionFailure()
             << what << " diverge at flat index " << i << ": " << xv << " vs " << yv;
    }
  }
  return ::testing::AssertionSuccess();
}

}  // namespace

/////////////////////////////////////////////////////////////////////////////////////////////////

#if defined(CUTLASS_ARCH_MMA_SM80_SUPPORTED)

TEST(SM80_Device_Symm_UpdatePath, right_side_update_matches_initialize) {

  int const kN = 64;

  // RowMajor output selects the primary template, whose update() is the
  // fix target; ColumnMajor outputs delegate through a spec that already
  // swaps before forwarding.
  using Symm = cutlass::gemm::device::Symm<
    float, cutlass::layout::ColumnMajor,
    cutlass::SideMode::kRight,
    cutlass::FillMode::kUpper,
    float, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor,
    float,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<64, 128, 32>,
    cutlass::gemm::GemmShape<32, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 8>,
    cutlass::epilogue::thread::LinearCombination<float, 1, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    3,
    1,
    1,
    false,
    cutlass::arch::OpMultiplyAddFastF32>;

  using ET = typename Symm::ElementC;
  cutlass::HostTensor<ET, cutlass::layout::ColumnMajor> a1({kN, kN});
  cutlass::HostTensor<ET, cutlass::layout::ColumnMajor> b1({kN, kN});
  cutlass::HostTensor<ET, cutlass::layout::ColumnMajor> c0({kN, kN});
  cutlass::HostTensor<ET, cutlass::layout::ColumnMajor> a2({kN, kN});
  cutlass::HostTensor<ET, cutlass::layout::ColumnMajor> b2({kN, kN});
  cutlass::HostTensor<ET, cutlass::layout::ColumnMajor> d_a1({kN, kN});
  cutlass::HostTensor<ET, cutlass::layout::ColumnMajor> d_a2({kN, kN});
  cutlass::HostTensor<ET, cutlass::layout::ColumnMajor> d_b2({kN, kN});

  // Distinct small integer contents so a crossed A/B operand is visible.
  for (int i = 0; i < kN * kN; ++i) {
    a1.host_view().at({i % kN, i / kN}) = ET(1.0f + float(i % 5));
    b1.host_view().at({i % kN, i / kN}) = ET(6.0f + float(i % 5));
    c0.host_view().at({i % kN, i / kN}) = ET(0);
    a2.host_view().at({i % kN, i / kN}) = ET(11.0f + float(i % 5));
    b2.host_view().at({i % kN, i / kN}) = ET(16.0f + float(i % 5));
    d_a1.host_view().at({i % kN, i / kN}) = ET(0);
    d_a2.host_view().at({i % kN, i / kN}) = ET(0);
    d_b2.host_view().at({i % kN, i / kN}) = ET(0);
  }

  a1.sync_device();
  b1.sync_device();
  c0.sync_device();
  a2.sync_device();
  b2.sync_device();
  d_a1.sync_device();
  d_a2.sync_device();
  d_b2.sync_device();

  typename Symm::Arguments args1(
    cutlass::gemm::GemmUniversalMode::kGemm,
    {kN, kN, kN},
    1,
    {2.0f, 0.0f},
    a1.device_data(),
    b1.device_data(),
    c0.device_data(),
    d_a1.device_data(),
    0, 0, 0, 0,
    kN, kN, kN, kN);

  typename Symm::Arguments args2(
    cutlass::gemm::GemmUniversalMode::kGemm,
    {kN, kN, kN},
    1,
    {3.0f, 0.0f},
    a2.device_data(),
    b2.device_data(),
    c0.device_data(),
    d_a2.device_data(),
    0, 0, 0, 0,
    kN, kN, kN, kN);

  typename Symm::Arguments args2_fresh(
    cutlass::gemm::GemmUniversalMode::kGemm,
    {kN, kN, kN},
    1,
    {3.0f, 0.0f},
    a2.device_data(),
    b2.device_data(),
    c0.device_data(),
    d_b2.device_data(),
    0, 0, 0, 0,
    kN, kN, kN, kN);

  Symm op_a;
  ASSERT_EQ(op_a.initialize(args1), cutlass::Status::kSuccess);
  ASSERT_EQ(op_a.run(), cutlass::Status::kSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  d_a1.sync_host();

  ASSERT_EQ(op_a.update(args2), cutlass::Status::kSuccess);
  ASSERT_EQ(op_a.run(), cutlass::Status::kSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  d_a2.sync_host();

  Symm op_b;
  ASSERT_EQ(op_b.initialize(args2_fresh), cutlass::Status::kSuccess);
  ASSERT_EQ(op_b.run(), cutlass::Status::kSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  d_b2.sync_host();

  EXPECT_TRUE(outputs_equal<ET>("updated vs fresh", d_a2, d_b2));

  bool changed = false;
  for (int i = 0; i < kN * kN && !changed; ++i) {
    changed = float(d_a1.host_view().at({i % kN, i / kN})) !=
              float(d_a2.host_view().at({i % kN, i / kN}));
  }
  EXPECT_TRUE(changed);
}

#endif

/////////////////////////////////////////////////////////////////////////////////////////////////

#if defined(CUTLASS_ARCH_MMA_SM80_SUPPORTED)

// Compile-touch the TRMM wrapper's update path (its guard uses a different
// side-mode member name than SYMM's, which regressed once already).
TEST(SM80_Device_Trmm_UpdatePath, right_side_update_matches_initialize) {

  int const kN = 32;

  using Trmm = cutlass::gemm::device::Trmm<
    float, cutlass::layout::ColumnMajor,
    cutlass::SideMode::kRight,
    cutlass::FillMode::kUpper,
    cutlass::DiagType::kNonUnit,
    float, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor,
    float,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<32, 32, 32>,
    cutlass::gemm::GemmShape<16, 8, 8>,
    cutlass::epilogue::thread::LinearCombination<float, 1, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    3,
    1,
    1,
    false,
    cutlass::arch::OpMultiplyAddFastF32>;

  typename Trmm::Arguments args{};
  args.mode = cutlass::gemm::GemmUniversalMode::kGemm;
  args.batch_count = 1;

  Trmm op;
  EXPECT_EQ(op.update(args), cutlass::Status::kSuccess);
}

#endif

/////////////////////////////////////////////////////////////////////////////////////////////////

TEST(SM50_Device_GemmSplitKParallel_UpdatePath, update_applies_new_epilogue_scaling) {

  int const kM = 64;
  int const kK = 64;

  using Gemm = cutlass::gemm::device::GemmSplitKParallel<
    float, cutlass::layout::ColumnMajor,
    float, cutlass::layout::ColumnMajor,
    float, cutlass::layout::ColumnMajor>;

  using ET = typename Gemm::ElementC;
  cutlass::HostTensor<ET, cutlass::layout::ColumnMajor> a({kM, kK});
  cutlass::HostTensor<ET, cutlass::layout::ColumnMajor> b({kK, kM});
  cutlass::HostTensor<ET, cutlass::layout::ColumnMajor> c0({kM, kM});
  cutlass::HostTensor<ET, cutlass::layout::ColumnMajor> d_a1({kM, kM});
  cutlass::HostTensor<ET, cutlass::layout::ColumnMajor> d_a2({kM, kM});
  cutlass::HostTensor<ET, cutlass::layout::ColumnMajor> d_b2({kM, kM});

  for (int i = 0; i < kM * kK; ++i) {
    a.host_view().at({i % kM, i / kM}) = ET(1.0f + float(i % 4));
    b.host_view().at({i % kK, i / kM}) = ET(5.0f + float((i / kM) % 4));
  }
  for (int i = 0; i < kM * kM; ++i) {
    c0.host_view().at({i % kM, i / kM}) = ET(0);
    d_a1.host_view().at({i % kM, i / kM}) = ET(0);
    d_a2.host_view().at({i % kM, i / kM}) = ET(0);
    d_b2.host_view().at({i % kM, i / kM}) = ET(0);
  }

  a.sync_device();
  b.sync_device();
  c0.sync_device();
  d_a1.sync_device();
  d_a2.sync_device();
  d_b2.sync_device();

  typename Gemm::Arguments args1(
    {kM, kM, kK},
    {a.device_data(), kK},
    {b.device_data(), kK},
    {c0.device_data(), kM},
    {d_a1.device_data(), kM},
    {1.0f, 0.0f},
    2 /*split_k_slices*/);

  typename Gemm::Arguments args2(
    {kM, kM, kK},
    {a.device_data(), kK},
    {b.device_data(), kK},
    {c0.device_data(), kM},
    {d_a2.device_data(), kM},
    {4.0f, 0.0f},
    2 /*split_k_slices*/);

  typename Gemm::Arguments args2_fresh(
    {kM, kM, kK},
    {a.device_data(), kK},
    {b.device_data(), kK},
    {c0.device_data(), kM},
    {d_b2.device_data(), kM},
    {4.0f, 0.0f},
    2 /*split_k_slices*/);

  size_t ws_bytes = Gemm::get_workspace_size(args1);

  cutlass::device_memory::allocation<uint8_t> ws_a(ws_bytes ? ws_bytes : 1);
  cutlass::device_memory::allocation<uint8_t> ws_b(ws_bytes ? ws_bytes : 1);

  Gemm op_a;
  ASSERT_EQ(op_a.initialize(args1, ws_a.get()), cutlass::Status::kSuccess);
  ASSERT_EQ(op_a.run(), cutlass::Status::kSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  d_a1.sync_host();

  ASSERT_EQ(op_a.update(args2, ws_a.get()), cutlass::Status::kSuccess);
  ASSERT_EQ(op_a.run(), cutlass::Status::kSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  d_a2.sync_host();

  Gemm op_b;
  ASSERT_EQ(op_b.initialize(args2_fresh, ws_b.get()), cutlass::Status::kSuccess);
  ASSERT_EQ(op_b.run(), cutlass::Status::kSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  d_b2.sync_host();

  EXPECT_TRUE(outputs_equal<ET>("updated vs fresh", d_a2, d_b2));

  bool changed = false;
  for (int i = 0; i < kM * kM && !changed; ++i) {
    changed = float(d_a1.host_view().at({i % kM, i / kM})) !=
              float(d_a2.host_view().at({i % kM, i / kM}));
  }
  EXPECT_TRUE(changed);
}

/////////////////////////////////////////////////////////////////////////////////////////////////
