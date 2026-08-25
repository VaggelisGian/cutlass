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

#include "../common/cutlass_unit_test.h"

#include <vector>

#include "cutlass/cutlass.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/tensor_view.h"
#include "cutlass/util/reference/host/tensor_fill.h"
#include "cutlass/util/reference/host/tensor_compare.h"

using namespace cutlass;
using namespace cutlass::reference::host;

////////////////////////////////////////////////////////////////////////////////////////////////////

TEST(TensorCompare, MRE_identical_and_offset)
{
  static int const kM = 17;
  static int const kN = 23;

  std::vector<float> a(size_t(kM) * kN, 8.0f);
  std::vector<float> b(size_t(kM) * kN, 4.0f);

  TensorView<float, layout::ColumnMajor> va(
    a.data(), layout::ColumnMajor(kM), {kM, kN});
  TensorView<float, layout::ColumnMajor> vb(
    b.data(), layout::ColumnMajor(kM), {kM, kN});

  // lhs = 8, rhs = 4 everywhere: every element has relative error 1.0 up
  //   to the epsilon in the denominator
  double mre = TensorMRE(va, vb);
  EXPECT_NEAR(mre, 1.0, 1e-6);

  // Identical tensors have zero mean relative error
  double identical = TensorMRE(vb, vb);
  EXPECT_DOUBLE_EQ(identical, 0.0);
}

////////////////////////////////////////////////////////////////////////////////////////////////////

TEST(TensorFill, PadDiagonal_lower_leaves_band_and_upper_triangle_zero)
{
  static int const kN = 32;
  static int const kAlign = 4;

  std::vector<float> buf(size_t(kN) * kN, 0.0f);
  TensorView<float, layout::ColumnMajor> view(
    buf.data(), layout::ColumnMajor(kN), {kN, kN});

  TensorFillPadDiagonalRandomUniform(
    view,
    20260825,
    FillMode::kLower,
    /*max=*/8.0, /*min=*/4.0,   // strictly positive values, never zero by chance
    /*bits=*/-1,
    /*alignment=*/kAlign);

  int filled = 0;
  for (int row = 0; row < kN; ++row) {
    for (int col = 0; col < kN; ++col) {
      if (row >= col + kAlign) {
        // strictly below the pad band: filled with values in [4, 8]
        float v = view.at({row, col});
        EXPECT_GE(v, 4.0f);
        EXPECT_LE(v, 8.0f);
        ++filled;
      } else {
        // diagonal band and upper triangle must stay zero
        EXPECT_EQ(view.at({row, col}), 0.0f);
      }
    }
  }
  EXPECT_GT(filled, 0);
}

TEST(TensorFill, PadDiagonal_upper_leaves_band_and_lower_triangle_zero)
{
  static int const kN = 24;
  static int const kAlign = 3;

  std::vector<float> buf(size_t(kN) * kN, 0.0f);
  TensorView<float, layout::RowMajor> view(
    buf.data(), layout::RowMajor(kN), {kN, kN});

  TensorFillPadDiagonalRandomUniform(
    view,
    42,
    FillMode::kUpper,
    /*max=*/2.0, /*min=*/1.0,
    /*bits=*/-1,
    /*alignment=*/kAlign);

  for (int row = 0; row < kN; ++row) {
    for (int col = 0; col < kN; ++col) {
      if (col >= row + kAlign) {
        EXPECT_GE(view.at({row, col}), 1.0f);
      } else {
        EXPECT_EQ(view.at({row, col}), 0.0f);
      }
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

TEST(TensorFill, Gaussian_fill_is_reproducible_for_same_seed)
{
  static int const kN = 512;

  std::vector<float> a(size_t(kN) * kN, 0.0f);
  std::vector<float> b(size_t(kN) * kN, 0.0f);

  uint64_t seed = 2026;

  TensorView<float, layout::ColumnMajor> va(
    a.data(), layout::ColumnMajor(kN), {kN, kN});
  TensorView<float, layout::ColumnMajor> vb(
    b.data(), layout::ColumnMajor(kN), {kN, kN});

  TensorFillRandomGaussian(va, seed, 0.0, 1.0, /*bits=*/-1, /*pnz=*/0.5);
  TensorFillRandomGaussian(vb, seed, 0.0, 1.0, /*bits=*/-1, /*pnz=*/0.5);

  for (int i = 0; i < kN * kN; ++i) {
    ASSERT_EQ(a[size_t(i)], b[size_t(i)]);
  }
}

TEST(TensorFill, Gaussian_pnz_produces_some_zeros_and_nonzeros)
{
  static int const kN = 256;

  std::vector<float> buf(size_t(kN) * kN, 0.0f);
  TensorView<float, layout::ColumnMajor> view(
    buf.data(), layout::ColumnMajor(kN), {kN, kN});

  TensorFillRandomGaussian(view, 7, 0.0, 1.0, /*bits=*/-1, /*pnz=*/0.5);

  int zeros = 0;
  for (int i = 0; i < kN * kN; ++i) {
    if (buf[size_t(i)] == 0.0f) {
      ++zeros;
    }
  }
  EXPECT_GT(zeros, 0);
  EXPECT_LT(zeros, kN * kN);
}
