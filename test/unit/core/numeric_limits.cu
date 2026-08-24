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
    \brief Checks numeric_limits members whose constants had drifted from the
    types' encodings.
*/

#include "../common/cutlass_unit_test.h"

#include "cutlass/float8.h"
#include "cutlass/tfloat32.h"
#include "cutlass/half.h"
#include "cutlass/bfloat16.h"

TEST(NumericLimits, float_ue8m0_lowest_is_smallest_finite) {
  // Unsigned E8M0: smallest finite is exponent bits 0x00 (2^-127), not |max|
  auto lowest = std::numeric_limits<cutlass::float_ue8m0_t>::lowest();
  auto min = std::numeric_limits<cutlass::float_ue8m0_t>::min();
  auto max = std::numeric_limits<cutlass::float_ue8m0_t>::max();

  EXPECT_LE(float(lowest), float(min));
  EXPECT_NE(float(lowest), float(max));
  EXPECT_EQ(cutlass::float_ue8m0_t(lowest).raw(), uint8_t(0x00));
  EXPECT_EQ(cutlass::float_ue8m0_t(max).raw(), uint8_t(0xfe));
}

TEST(NumericLimits, float_ue8m0_platform_lowest_is_smallest_finite) {
  auto lowest = cutlass::platform::numeric_limits<cutlass::float_ue8m0_t>::lowest();
  EXPECT_EQ(cutlass::float_ue8m0_t(lowest).raw(), uint8_t(0x00));
}

TEST(NumericLimits, tfloat32_epsilon_matches_mantissa_width) {
  // TF32 has 10 mantissa bits: machine epsilon is 2^-10
  auto eps = std::numeric_limits<cutlass::tfloat32_t>::epsilon();
  EXPECT_EQ(float(eps), 0x1p-10f);
}

TEST(NumericLimits, half_t_epsilon_matches_mantissa_width) {
  // fp16 declares digits == 10: machine epsilon is 2^-10 (was wrongly 2^-9)
  auto eps = std::numeric_limits<cutlass::half_t>::epsilon();
  auto platform_eps = cutlass::platform::numeric_limits<cutlass::half_t>::epsilon();
  EXPECT_EQ(float(eps), 0x1p-10f);
  EXPECT_EQ(float(platform_eps), 0x1p-10f);

  // bfloat16 control: digits == 7 -> 2^-7
  auto bf16_eps = std::numeric_limits<cutlass::bfloat16_t>::epsilon();
  EXPECT_EQ(float(bf16_eps), 0x1p-7f);
}
