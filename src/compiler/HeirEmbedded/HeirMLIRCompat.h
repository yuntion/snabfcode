#pragma once
// This product SDK targets compilers with a native 128-bit integer. NTT's
// multiply-before-reduce needs the full unsigned 64 x 64 product.
namespace heir_compat {
using uint128 = unsigned __int128;
static_assert(sizeof(uint128) == 16);
}
