#include "limiters/slope_limiter.hpp"

namespace athelas {

/*
 * No op
 */
void Unlimited::apply_slope_limiter(AthelasArray3D<double> /*U*/,
                                    const Mesh & /*mesh*/,
                                    const basis::NodalBasis & /*basis*/,
                                    const eos::EOS & /*eos*/,
                                    AthelasArray2D<double> /*lambda_cell*/,
                                    AthelasArray1D<double>
                                    /*troubled_cells*/) {}

auto Unlimited::limited() const -> AthelasArray1D<int> { return limited_cell_; }
} // namespace athelas
