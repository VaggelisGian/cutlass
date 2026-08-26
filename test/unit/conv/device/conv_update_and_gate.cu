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
    \brief Tests that conv wrappers reject oversized tensors in can_implement,
           and that update() tracks a new problem's geometry
*/

#include "../../common/cutlass_unit_test.h"

#include "cutlass/cutlass.h"
#include "cutlass/conv/conv2d_problem_size.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/conv/device/direct_convolution.h"
#include "cutlass/conv/kernel/default_conv2d_fprop.h"
#include "cutlass/util/host_tensor.h"

/////////////////////////////////////////////////////////////////////////////////////////////////

#if defined(CUTLASS_ARCH_MMA_SM80_SUPPORTED)

TEST(SM80_Device_Conv2d_Fprop_UpdatePath, update_tracks_new_problem_geometry) {

  using ElementA = cutlass::half_t;
  using ElementB = cutlass::half_t;
  using ElementC = cutlass::half_t;
  using ElementAccumulator = float;
  using ElementCompute = float;

  using Conv2dFpropKernel = typename cutlass::conv::kernel::DefaultConv2dFprop<
    ElementA, cutlass::layout::TensorNHWC,
    ElementB, cutlass::layout::TensorNHWC,
    ElementC, cutlass::layout::TensorNHWC,
    ElementAccumulator,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 64>,
    cutlass::gemm::GemmShape<64, 64, 64>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<
      ElementC,
      128 / cutlass::sizeof_bits<ElementC>::value,
      ElementAccumulator,
      ElementCompute
    >,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    3,
    cutlass::arch::OpMultiplyAdd,
    cutlass::conv::IteratorAlgorithm::kAnalytic
  >::Kernel;

  using Conv = cutlass::conv::device::ImplicitGemmConvolution<Conv2dFpropKernel>;

  cutlass::conv::Conv2dProblemSize p1(
    {2, 9, 10, 16},
    {32, 3, 3, 16},
    {1, 1, 1, 1},
    {1, 1},
    {1, 1});

  cutlass::conv::Conv2dProblemSize p2(
    {1, 15, 8, 16},
    {24, 5, 5, 16},
    {2, 2, 2, 2},
    {2, 1},
    {1, 1});

  cutlass::HostTensor<ElementA, cutlass::layout::TensorNHWC> a1({2, 9, 10, 16});
  cutlass::HostTensor<ElementB, cutlass::layout::TensorNHWC> b1({32, 3, 3, 16});
  cutlass::HostTensor<ElementC, cutlass::layout::TensorNHWC> c0({2, p1.P, p1.Q, 32});
  cutlass::HostTensor<ElementC, cutlass::layout::TensorNHWC> d_a1({p1.N, p1.P, p1.Q, 32});

  cutlass::HostTensor<ElementA, cutlass::layout::TensorNHWC> a2({1, 15, 8, 16});
  cutlass::HostTensor<ElementB, cutlass::layout::TensorNHWC> b2({24, 5, 5, 16});
  cutlass::HostTensor<ElementC, cutlass::layout::TensorNHWC> d_a2({p2.N, p2.P, p2.Q, 24});
  cutlass::HostTensor<ElementC, cutlass::layout::TensorNHWC> d_b2({p2.N, p2.P, p2.Q, 24});

  for (size_t i = 0; i < a1.size(); ++i) {
    a1.host_view().data()[i] = ElementA(1.0f + float(i % 7));
  }
  for (size_t i = 0; i < b1.size(); ++i) {
    b1.host_view().data()[i] = ElementB(2.0f + float(i % 5));
  }
  for (size_t i = 0; i < c0.size(); ++i) {
    c0.host_view().data()[i] = ElementC(0);
  }
  for (size_t i = 0; i < a2.size(); ++i) {
    a2.host_view().data()[i] = ElementA(3.0f + float(i % 6));
  }
  for (size_t i = 0; i < b2.size(); ++i) {
    b2.host_view().data()[i] = ElementB(4.0f + float(i % 5));
  }
  for (size_t i = 0; i < d_a1.size(); ++i) {
    d_a1.host_view().data()[i] = ElementC(0);
  }
  for (size_t i = 0; i < d_a2.size(); ++i) {
    d_a2.host_view().data()[i] = ElementC(0);
  }
  for (size_t i = 0; i < d_b2.size(); ++i) {
    d_b2.host_view().data()[i] = ElementC(0);
  }

  a1.sync_device();
  b1.sync_device();
  c0.sync_device();
  a2.sync_device();
  b2.sync_device();
  d_a1.sync_device();
  d_a2.sync_device();
  d_b2.sync_device();

  typename Conv::Arguments args1(
    p1,
    a1.device_ref(),
    b1.device_ref(),
    c0.device_ref(),
    d_a1.device_ref(),
    {ElementCompute(1), ElementCompute(0)},
    cutlass::conv::SplitKMode::kSerial);

  typename Conv::Arguments args2(
    p2,
    a2.device_ref(),
    b2.device_ref(),
    c0.device_ref(),
    d_a2.device_ref(),
    {ElementCompute(1), ElementCompute(0)},
    cutlass::conv::SplitKMode::kSerial);

  typename Conv::Arguments args2_fresh(
    p2,
    a2.device_ref(),
    b2.device_ref(),
    c0.device_ref(),
    d_b2.device_ref(),
    {ElementCompute(1), ElementCompute(0)},
    cutlass::conv::SplitKMode::kSerial);

  size_t ws_bytes = Conv::get_workspace_size(args2);
  cutlass::device_memory::allocation<uint8_t> ws(ws_bytes ? ws_bytes : 1);

  Conv op_a;
  ASSERT_EQ(op_a.initialize(args1, ws.get()), cutlass::Status::kSuccess);
  ASSERT_EQ(op_a.run(), cutlass::Status::kSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  d_a1.sync_host();

  ASSERT_EQ(op_a.update(args2, ws.get()), cutlass::Status::kSuccess);
  ASSERT_EQ(op_a.run(), cutlass::Status::kSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  d_a2.sync_host();

  Conv op_b;
  ASSERT_EQ(op_b.initialize(args2_fresh, ws.get()), cutlass::Status::kSuccess);
  ASSERT_EQ(op_b.run(), cutlass::Status::kSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  d_b2.sync_host();

  bool equal = true;
  for (size_t i = 0; i < d_a2.size(); ++i) {
    if (float(d_a2.host_view().data()[i]) != float(d_b2.host_view().data()[i])) {
      equal = false;
      break;
    }
  }
  EXPECT_TRUE(equal);
}

#endif

/////////////////////////////////////////////////////////////////////////////////////////////////

#if defined(CUTLASS_ARCH_MMA_SM80_SUPPORTED)

#include "cutlass/conv/kernel/default_conv2d_fprop_fusion.h"
#include "cutlass/conv/device/implicit_gemm_convolution_fusion.h"

TEST(SM80_Device_Conv2d_Fprop_FusionSizeGate, oversized_tensors_rejected) {

  using ElementInputA = cutlass::half_t;
  using ElementInputB = cutlass::half_t;
  using ElementInputScaleBias = cutlass::half_t;
  using ElementOutput = float;
  using ElementAccumulator = float;
  using ElementComputeEpilogue = float;

  using Conv2dFpropFusionKernel = typename cutlass::conv::kernel::DefaultConv2dFpropFusion<
    ElementInputA, cutlass::layout::TensorNHWC,
    ElementInputB, cutlass::layout::TensorNHWC,
    ElementInputScaleBias, cutlass::layout::RowMajor,
    ElementOutput, cutlass::layout::TensorNHWC,
    ElementAccumulator,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<
      ElementOutput,
      128 / cutlass::sizeof_bits<ElementOutput>::value,
      ElementAccumulator,
      ElementComputeEpilogue
    >,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    4,
    cutlass::arch::OpMultiplyAdd,
    cutlass::conv::IteratorAlgorithm::kOptimized
  >::Kernel;

  using Fusion = cutlass::conv::device::ImplicitGemmConvolutionFusion<Conv2dFpropFusionKernel>;

  // Activation of 16384 x 16 x 16 x 256 half elements is exactly 2 GiB.
  cutlass::conv::Conv2dProblemSize huge(
    {16384, 16, 16, 256},
    {256, 1, 1, 256},
    {0, 0, 0, 0},
    {1, 1},
    {1, 1});

  cutlass::conv::Conv2dProblemSize tiny(
    {1, 8, 24, 64},
    {64, 3, 3, 64},
    {1, 1, 1, 1},
    {1, 1},
    {1, 1});

  typename Fusion::Arguments args_huge(huge);
  EXPECT_EQ(Fusion::can_implement(args_huge),
            cutlass::Status::kErrorInvalidProblem);

  typename Fusion::Arguments args_tiny(tiny);
  EXPECT_EQ(Fusion::can_implement(args_tiny),
            cutlass::Status::kSuccess);
}

/////////////////////////////////////////////////////////////////////////////////////////////////

/////////////////////////////////////////////////////////////////////////////////////////////////

#endif

/////////////////////////////////////////////////////////////////////////////////////////////////
