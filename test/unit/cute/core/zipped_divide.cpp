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
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#include "cutlass_unit_test.h"

#include <cute/tensor.hpp>

using namespace cute;

TEST(CuTe_core, Zipped_divide_scalar_tiler)
{
  {
    auto layout   = Layout<Shape<_4,_8>, Stride<_1,_4>>{};
    auto expected = Layout<Shape<_2,_16>, Stride<_1,_2>>{};

    auto result = zipped_divide(layout, _2{});

    ASSERT_TRUE(result == expected);
  }
}

TEST(CuTe_core, Zipped_divide_underscore_trailing)
{
  {
    auto layout   = Layout<Shape<_4,_8>, Stride<_1,_4>>{};
    auto expected = Layout<Shape<Shape<_2,_1>, Shape<_2,_8>>,
                           Stride<Shape<_1,_1>, Shape<_2,_4>>>{};

    auto result = zipped_divide(layout, make_tile(_2{}, _));

    ASSERT_TRUE(result == expected);
  }

  // Element mapping is preserved: g((a,b),(c,d)) == layout(a + 2*c, d)
  auto layout = make_layout(make_shape(_4{}, _8{}), make_stride(_1{}, _4{}));
  auto result = zipped_divide(layout, make_tile(_2{}, _));
  for (int a = 0; a < 2; ++a) {
    for (int c = 0; c < 2; ++c) {
      for (int d = 0; d < 8; ++d) {
        ASSERT_EQ(result(make_coord(a, 0), make_coord(c, d)),
                  layout(make_coord(a + 2 * c, d)));
      }
    }
  }
}

TEST(CuTe_core, Zipped_divide_underscore_leading)
{
  auto layout   = Layout<Shape<_4,_8>, Stride<_1,_4>>{};
  auto expected = Layout<Shape<Shape<_1,_2>, Shape<_4,_4>>,
                         Stride<Shape<_1,_4>, Shape<_1,_8>>>{};

  auto result = zipped_divide(layout, make_tile(_, _2{}));

  ASSERT_TRUE(result == expected);

  // g((b0,b1),(r0,r1)) == layout(r0, b1 + 2*r1)
  for (int b1 = 0; b1 < 2; ++b1) {
    for (int r0 = 0; r0 < 4; ++r0) {
      for (int r1 = 0; r1 < 4; ++r1) {
        ASSERT_EQ(result(make_coord(0, b1), make_coord(r0, r1)),
                  layout(make_coord(r0, b1 + 2 * r1)));
      }
    }
  }
}

TEST(CuTe_core, Zipped_divide_underscore_all)
{
  auto layout   = Layout<Shape<_4,_8>, Stride<_1,_4>>{};
  auto expected = Layout<Shape<Shape<_1,_1>, Shape<_4,_8>>,
                         Stride<Shape<_1,_1>, Shape<_1,_4>>>{};

  auto result = zipped_divide(layout, make_tile(_, _));

  ASSERT_TRUE(result == expected);
  ASSERT_TRUE(size(result) == size(layout));
}

TEST(CuTe_core, Zipped_divide_underscore_rank2_kept_mode)
{
  // The kept mode itself is a tuple; it must land whole in the rest.
  auto layout   = Layout<Shape<Shape<_4,_8>,_6>, Stride<Stride<_1,_4>,_32>>{};
  auto expected = Layout<Shape<Shape<_2,_1>, Shape<_16,_6>>,
                         Stride<Shape<_1,_1>, Shape<_2,_32>>>{};

  auto result = zipped_divide(layout, make_tile(_2{}, _));

  ASSERT_TRUE(result == expected);
  ASSERT_TRUE(size(result) == size(layout));

  // g((a,b),(c,d)) == layout(colmajor_flat_kept(a + 2*c), d)
  for (int a = 0; a < 2; ++a) {
    for (int c = 0; c < 8; ++c) {
      for (int d = 0; d < 6; ++d) {
        int flat = a + 2 * c;
        ASSERT_EQ(result(make_coord(a, 0), make_coord(c, d)),
                  layout(make_coord(make_coord(flat % 4, flat / 4), d)));
      }
    }
  }
}

TEST(CuTe_core, Zipped_divide_underscore_dynamic_layout)
{
  auto layout = make_layout(make_shape(4, 8), make_stride(1, 4));

  auto result = zipped_divide(layout, make_tile(_2{}, _));

  ASSERT_TRUE(rank(result) == 2);
  ASSERT_TRUE(size(result) == size(layout));

  for (int a = 0; a < 2; ++a) {
    for (int c = 0; c < 2; ++c) {
      for (int d = 0; d < 8; ++d) {
        ASSERT_EQ(result(make_coord(a, 0), make_coord(c, d)),
                  layout(make_coord(a + 2 * c, d)));
      }
    }
  }
}

TEST(CuTe_core, Zipped_divide_underscore_nested_guide)
{
  auto layout   = Layout<Shape<Shape<_2,_2>,_6>, Stride<Stride<_1,_2>,_4>>{};
  auto expected = Layout<Shape<Shape<Shape<_2,_2>,_1>, Shape<Shape<_1,_1>,_6>>,
                         Stride<Stride<Shape<_1,_2>,_1>, Stride<Shape<_0,_0>,_4>>>{};

  auto result = zipped_divide(layout, make_tile(make_tile(_2{}, _2{}), _));

  ASSERT_TRUE(result == expected);
  ASSERT_TRUE(size(result) == size(layout));

  for (int a = 0; a < 2; ++a) {
    for (int b = 0; b < 2; ++b) {
      for (int d = 0; d < 6; ++d) {
        ASSERT_EQ(result(make_coord(make_coord(a, b), 0), make_coord(make_coord(0, 0), d)),
                  layout(make_coord(make_coord(a, b), d)));
      }
    }
  }
}

TEST(CuTe_core, Tiled_flat_divide_underscore)
{
  auto layout    = Layout<Shape<_4,_8>, Stride<_1,_4>>{};
  auto exp_tiled = Layout<Shape<Shape<_2,_1>,_2,_8>, Stride<Shape<_1,_1>,_2,_4>>{};
  auto exp_flat  = Layout<Shape<_2,_1,_2,_8>, Stride<_1,_1,_2,_4>>{};

  ASSERT_TRUE(tiled_divide(layout, make_tile(_2{}, _)) == exp_tiled);
  ASSERT_TRUE(flat_divide(layout, make_tile(_2{}, _)) == exp_flat);
}
