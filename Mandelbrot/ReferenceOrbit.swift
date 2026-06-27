//
//  ReferenceOrbit.swift
//  Mandelbrot
//
//  CPU, high-precision stage of the perturbation pipeline. This is the Swift
//  translation of FrameCalculator::ReferenceZoomPoint (the reference orbit) and
//  FrameCalculator::calculateSeries (the Series-Approximation coefficients) from
//  the reference C++ project.
//
//  It runs ONCE per image. Everything expensive and precision-sensitive happens
//  here; the GPU then only does cheap, relative float math per pixel.
//
//  Conventions (normalised across the two source papers so the GPU rebasing
//  rule is valid):
//    * The reference orbit "starts with zero":  X_0 = 0,  X_{k+1} = X_k² + c.
//    * Series Approximation:  Δ_n = A_n·δ + B_n·δ² + C_n·δ³ + …  with the
//      recurrences  A_{n+1}=2X_nA_n+1,  B_{n+1}=2X_nB_n+A_n²,
//      C_{n+1}=2X_nC_n+2A_nB_n,  D_{n+1}=2X_nD_n+2A_nC_n+B_n²,
//      E_{n+1}=2X_nE_n+2A_nD_n+2B_nC_n   (A_0=…=0).
//

import Foundation
import ComplexModule

struct ReferenceOrbit {
    var xn: [SIMD2<Float>]            // X_k = z_k of the reference orbit (X_0 = 0)
    var maxRefIter: Int               // last valid index in `xn`

    var saCoeffsFloat: [SIMD2<Float>] // A_m … E_m at the skip iteration (float kernel)
    var saCoeffsExtended: [MEGpu]     // A_m … E_m at the skip iteration (FloatExp kernel)
    var numCoefficients: Int          // SA terms supplied (0 if SA disabled / unused)
    var skippedIterations: Int        // iterations every pixel may skip

    // pixelSpacing delivered as mantissa + base-2 exponent (+ its log), so the
    // value survives even when it underflows 32-bit float at extreme zoom.
    var pixelSpacingMant: Float
    var pixelSpacingExp:  Int32
    var logPixelSpacing:  Float
}

enum ReferenceOrbitBuilder {

    /// Builds the reference orbit and (optionally) the SA coefficients.
    /// - Parameters:
    ///   - centerRealString/centerImagString: the zoom centre, parsed at full
    ///     precision (pass the raw text so deep coordinates are not truncated to
    ///     Double the way `Double(textField)` would).
    static func build(centerRealString: String,
                      centerImagString: String,
                      zoom: Double,
                      size: Int,
                      maxIter: Int,
                      numCoefficients: Int = 5,
                      useSeriesApproximation: Bool = true) -> ReferenceOrbit {

        // ---- pixelSpacing split (works for any zoom, never forms a tiny Double) ----
        let ln2  = log(2.0)
        let l2   = (log(3.5) - log(zoom)) / ln2 - log(Double(size)) / ln2  // log2(pixelSpacing)
        let psExp  = Int(l2.rounded(.down))
        let psMant = Float(exp((l2 - Double(psExp)) * ln2))                 // ∈ [1,2)
        let logPS  = Float(l2 * ln2)

        // ---- reference orbit in 38-significant-digit fixed precision --------------
        //  ComplexBigFloat (Foundation.Decimal) auto-rounds, so the orbit cannot
        //  "explode" in digit count, and it carries enough precision for zoom up to
        //  ~1e37. For deeper than that, see the BigDecimal note at the bottom.
        let c = ComplexBigFloat(BigFloat(centerRealString), BigFloat(centerImagString))
        var z = ComplexBigFloat(BigFloat(0), BigFloat(0))

        var xn       = [SIMD2<Float>]();   xn.reserveCapacity(maxIter + 1)
        var xnDouble = [Complex<Double>](); xnDouble.reserveCapacity(maxIter + 1)
        let refBailSq = 1e8
        var maxRefIter = maxIter

        for k in 0...maxIter {
            let zr = z.real.doubleValue
            let zi = z.imaginary.doubleValue
            xn.append(SIMD2<Float>(Float(zr), Float(zi)))   // reduced to float for the GPU
            xnDouble.append(Complex(zr, zi))                // double copy for SA
            if zr * zr + zi * zi > refBailSq { maxRefIter = k; break }
            z = z * z + c                                   // high-precision step
        }

        // ---- Series Approximation -------------------------------------------------
        var skipped = 0
        var ncOut   = 0
        var coeffsFloat: [SIMD2<Float>] = []
        var coeffsExt:   [MEGpu]        = []

        if useSeriesApproximation {
            let (coeffs, skip) = computeSeries(xnDouble: xnDouble,
                                               halfPixels: Double(size) / 2.0,
                                               psMant: Double(psMant),
                                               psExp: psExp,
                                               numCoefficients: numCoefficients)
            if !coeffs.isEmpty {
                // skip must stay strictly inside the stored orbit so refIter+1 is valid.
                skipped = min(max(0, skip), max(0, maxRefIter - 1))
                ncOut   = coeffs.count
                coeffsFloat = coeffs.map {
                    let c = $0.toComplex
                    return SIMD2<Float>(Float(c.real), Float(c.imaginary))
                }
                coeffsExt = coeffs.map { MEGpu($0) }
            }
        }

        // Metal still needs a valid (>=1 element) binding even when SA is unused.
        if coeffsFloat.isEmpty { coeffsFloat = [SIMD2<Float>(0, 0)] }
        if coeffsExt.isEmpty   { coeffsExt   = [MEGpu(MEComplex(0, 0))] }

        return ReferenceOrbit(xn: xn, maxRefIter: maxRefIter,
                              saCoeffsFloat: coeffsFloat, saCoeffsExtended: coeffsExt,
                              numCoefficients: ncOut, skippedIterations: skipped,
                              pixelSpacingMant: psMant, pixelSpacingExp: Int32(psExp),
                              logPixelSpacing: logPS)
    }

    /// Translation of FrameCalculator::calculateSeries. Steps the coefficients
    /// down the reference orbit and stops (Botond Kosa's criterion) once the last
    /// SA term is no longer ~2^64× smaller than the previous one at the image
    /// corner; then backs off 3 iterations for safety, exactly as the C++ does.
    static func computeSeries(xnDouble: [Complex<Double>],
                              halfPixels: Double,
                              psMant: Double,
                              psExp: Int,
                              numCoefficients ncIn: Int) -> ([MEComplex], Int) {
        var nc = ncIn
        if nc < 2 { return ([], 0) }
        if nc > 5 { nc = 5 }
        let refLen = xnDouble.count
        if refLen < 5 { return ([], 0) }

        // Largest δ in the image (a corner), carried in extended range.
        let delta0 = MEComplex(mantissaReal: halfPixels * psMant,
                               mantissaImag: halfPixels * psMant,
                               exp: psExp)
        var dpow = [MEComplex](repeating: MEComplex(), count: nc + 1)   // δ¹ … δ^nc
        dpow[1] = delta0
        if nc >= 2 { for i in 2...nc { dpow[i] = dpow[i - 1] * delta0 } }

        // coeff[k][i]:  k = term (A,B,C,D,E),  i = iteration. A_0 = … = 0.
        var coeff = Array(repeating: Array(repeating: MEComplex(), count: refLen), count: nc)
        let tol = pow(2.0, -64.0)
        var skip = refLen - 1

        for i in 1..<refLen {
            let X = xnDouble[i - 1]
            coeff[0][i] = (coeff[0][i - 1] * X * 2.0) + 1.0
            if nc >= 2 { coeff[1][i] = (coeff[1][i - 1] * X * 2.0) + coeff[0][i - 1].square() }
            if nc >= 3 { coeff[2][i] = (coeff[2][i - 1] * X * 2.0) + (coeff[1][i - 1] * coeff[0][i - 1] * 2.0) }
            if nc >= 4 { coeff[3][i] = (coeff[3][i - 1] * X * 2.0) + (coeff[0][i - 1] * coeff[2][i - 1] * 2.0) + coeff[1][i - 1].square() }
            if nc >= 5 { coeff[4][i] = (coeff[4][i - 1] * X * 2.0) + (coeff[0][i - 1] * coeff[3][i - 1] * 2.0) + (coeff[1][i - 1] * coeff[2][i - 1] * 2.0) }

            // Stop when |A_{n-1}·δ^{n-1}|·tol < |A_n·δ^n|  (last two terms).
            let lhs = (coeff[nc - 2][i] * dpow[nc - 1]).normMant() * tol
            let rhs = (coeff[nc - 1][i] * dpow[nc]).normMant()
            if lhs < rhs {
                if i <= 3 { return ([], 0) }   // SA not worthwhile here
                skip = i - 3
                break
            }
        }

        let idx = min(skip, refLen - 1)
        var out = [MEComplex]()
        for k in 0..<nc { out.append(coeff[k][idx]) }
        return (out, skip)
    }
}

//  EXTREME ZOOM (> ~1e37) NOTE
//  ---------------------------
//  Foundation.Decimal carries ~38 significant digits, which is enough for the
//  reference orbit up to roughly 1e37 magnification. To go deeper, compute the
//  orbit with the project's arbitrary-precision ComplexBigDecimalFloat instead,
//  rounding back to a fixed working precision each step so the digit count does
//  not double on every squaring, e.g.:
//
//      let digits = Int(log10(zoom)) + 20            // guard digits
//      var z = ComplexBigDecimalFloat(0, 0)
//      let c = ComplexBigDecimalFloat(BigDecimalFloat(centerRealString),
//                                     BigDecimalFloat(centerImagString))
//      for k in 0...maxIter {
//          ... store Float(z.real.doubleValue), etc. ...
//          z = z * z + c
//          z = ComplexBigDecimalFloat(z.real.rounded(digits), z.imaginary.rounded(digits))
//      }
//
//  where `rounded(_:)` calls your BigDecimal rounding API. Everything downstream
//  (SA in MEComplex, the FloatExp Metal kernel) is already extreme-zoom ready.
