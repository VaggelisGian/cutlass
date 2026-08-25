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

//
// Unit tests for Sm1xxBlockwiseScaleConfig SFB layout construction.
//

#include "cutlass_unit_test.h"

#include <cute/tensor.hpp>

#include "cutlass/detail/blockwise_scale_layout.hpp"

using namespace cute;
using cutlass::detail::Sm1xxBlockwiseScaleConfig;

namespace {

// CTA shape (_128,_256,_512); all configs below use granularity 128
template <class Config>
struct ExpectedSFBPatterns {
  using CtaShape = Shape<_128,_256,_512>;

  // MN-major SFB smem atom strides: ((0,1),(0,N/SFVecSizeN))
  using SFBMNStrides = Stride<Stride<_0,_1>,Stride<_0,Int<cute::ceil_div(256, 128)>>>;
  // K-major SFB smem atom strides: ((0,K/SFVecSizeK),(0,1))
  using SFBKStrides  = Stride<Stride<_0,Int<cute::ceil_div(512, 128)>>,Stride<_0,_1>>;

  using SFBAtomStrides = decltype(Config::smem_atom_layoutSFB(CtaShape{}).stride());
};

} // namespace

// majorSFB == MN must select the MN-stride pattern for the SFB smem atom,
// regardless of majorSFA.
TEST(Sm1xxBlockwiseScaleConfig, sfb_smem_atom_follows_majorSFB_mn)
{
  {
    using Config = Sm1xxBlockwiseScaleConfig<128,128,128, UMMA::Major::MN, UMMA::Major::MN>;
    using P = ExpectedSFBPatterns<Config>;
    static_assert(cute::is_same_v<typename P::SFBAtomStrides, typename P::SFBMNStrides>);
  }

  {
    // The mixed-major case: SFB is MN-major while SFA is K-major.
    using Config = Sm1xxBlockwiseScaleConfig<128,128,128, UMMA::Major::K, UMMA::Major::MN>;
    using P = ExpectedSFBPatterns<Config>;
    static_assert(cute::is_same_v<typename P::SFBAtomStrides, typename P::SFBMNStrides>);
  }
}

// majorSFB == K must select the K-stride pattern for the SFB smem atom.
TEST(Sm1xxBlockwiseScaleConfig, sfb_smem_atom_follows_majorSFB_k)
{
  {
    using Config = Sm1xxBlockwiseScaleConfig<128,128,128, UMMA::Major::K, UMMA::Major::K>;
    using P = ExpectedSFBPatterns<Config>;
    static_assert(cute::is_same_v<typename P::SFBAtomStrides, typename P::SFBKStrides>);
  }

  {
    // The other mixed-major case: SFB is K-major while SFA is MN-major.
    using Config = Sm1xxBlockwiseScaleConfig<128,128,128, UMMA::Major::MN, UMMA::Major::K>;
    using P = ExpectedSFBPatterns<Config>;
    static_assert(cute::is_same_v<typename P::SFBAtomStrides, typename P::SFBKStrides>);
  }
}

// The SFB global layout branches on majorSFB; pin that the smem atom agrees
// with it for a dynamic problem shape.
TEST(Sm1xxBlockwiseScaleConfig, sfb_gmem_and_smem_agree_on_major)
{
  {
    using Config = Sm1xxBlockwiseScaleConfig<128,128,128, UMMA::Major::K, UMMA::Major::MN>;

    auto problem = make_shape(1024, 768, 4096, 2);
    auto gmem = Config::tile_atom_to_shape_SFB(problem);
    auto atom = Config::smem_atom_layoutSFB(Shape<_128,_256,_512>{});

    // Both describe an N-major SFB: one SF vector along N is one packed
    // scale element apart.
    ASSERT_EQ(atom(make_coord(make_coord(0,1), make_coord(0,0))),
              atom(make_coord(make_coord(0,0), make_coord(0,0))) + 1);
    ASSERT_EQ(gmem(make_coord(make_coord(0,1), make_coord(0,0), 0)),
              gmem(make_coord(make_coord(0,0), make_coord(0,0), 0)) + 1);
  }

  {
    using Config = Sm1xxBlockwiseScaleConfig<128,128,128, UMMA::Major::MN, UMMA::Major::K>;

    auto problem = make_shape(1024, 768, 4096, 2);
    auto gmem = Config::tile_atom_to_shape_SFB(problem);
    auto atom = Config::smem_atom_layoutSFB(Shape<_128,_256,_512>{});

    // Both describe a K-major SFB: consecutive K vectors are adjacent and
    // one SF vector along N spans a whole K extent of scales.
    ASSERT_EQ(atom(make_coord(make_coord(0,0), make_coord(0,1))),
              atom(make_coord(make_coord(0,0), make_coord(0,0))) + 1);

    int atom_gap = atom(make_coord(make_coord(0,1), make_coord(0,0)))
                 - atom(make_coord(make_coord(0,0), make_coord(0,0)));
    int gmem_gap = gmem(make_coord(make_coord(0,1), make_coord(0,0), 0))
                 - gmem(make_coord(make_coord(0,0), make_coord(0,0), 0));

    ASSERT_EQ(atom_gap, ceil_div(512, 128));
    ASSERT_EQ(gmem_gap, ceil_div(4096, 128));
  }
}
