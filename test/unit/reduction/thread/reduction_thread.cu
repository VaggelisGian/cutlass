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
    \brief Unit tests for thread-level Reduction
*/

#include "../../common/cutlass_unit_test.h"

#include "testbed.h"

#include "cutlass/array.h"
#include "cutlass/functional.h"
#include "cutlass/reduction/thread/reduction_operators.h"

/////////////////////////////////////////////////////////////////////////////////////////////////
//

TEST(Reduce_thread_device, Reduce_half_t_1) {

  test::reduction::thread::Testbed_reduce_device<
    cutlass::half_t,
    1
  >().run();
}

TEST(Reduce_thread_device, Reduce_half_t_16) {

  test::reduction::thread::Testbed_reduce_device<
    cutlass::half_t,
    16
  >().run();
}

TEST(Reduce_thread_device, Reduce_half_t_31) {

  test::reduction::thread::Testbed_reduce_device<
    cutlass::half_t,
    31
  >().run();
}


TEST(Reduce_thread_host, Reduce_float_1) {

  test::reduction::thread::Testbed_reduce_host<
    float,
    1
  >().run();
}

TEST(Reduce_thread_host, Reduce_float_16) {

  test::reduction::thread::Testbed_reduce_host<
    float,
    16
  >().run();

}

TEST(Reduce_thread_host, Reduce_half_t_1) {

  test::reduction::thread::Testbed_reduce_host<
    cutlass::half_t,
    1
  >().run();
}

TEST(Reduce_thread_host, Reduce_half_t_16) {

  test::reduction::thread::Testbed_reduce_host<
    cutlass::half_t,
    16
  >().run();
}

namespace crt = cutlass::reduction::thread;

namespace {

using BoolArray8 = cutlass::Array<cutlass::uint1b_t, 8>;

BoolArray8 make_bits(int pattern) {
  BoolArray8 a;
  for (int i = 0; i < 8; ++i) {
    a[i] = cutlass::uint1b_t((pattern >> i) & 1);
  }
  return a;
}

} // namespace

TEST(Reduce_thread_host, logical_and_uint1b_array) {
  namespace crt = cutlass::reduction::thread;
  cutlass::logical_and<cutlass::uint1b_t> op;

  EXPECT_EQ(bool(crt::detail::ReduceArray(op, make_bits(0xff))), true);
  EXPECT_EQ(bool(crt::detail::ReduceArray(op, make_bits(0x7f))), false);   // bit7 cleared
  EXPECT_EQ(bool(crt::detail::ReduceArray(op, make_bits(0xfe))), false);   // bit0 cleared
  EXPECT_EQ(bool(crt::detail::ReduceArray(op, make_bits(0x00))), false);
}

TEST(Reduce_thread_host, logical_or_uint1b_array) {
  namespace crt = cutlass::reduction::thread;
  cutlass::logical_or<cutlass::uint1b_t> op;

  EXPECT_EQ(bool(crt::detail::ReduceArray(op, make_bits(0xff))), true);
  EXPECT_EQ(bool(crt::detail::ReduceArray(op, make_bits(0x01))), true);    // single set bit
  EXPECT_EQ(bool(crt::detail::ReduceArray(op, make_bits(0x80))), true);
  EXPECT_EQ(bool(crt::detail::ReduceArray(op, make_bits(0x00))), false);
}

/////////////////////////////////////////////////////////////////////////////////////////////////
