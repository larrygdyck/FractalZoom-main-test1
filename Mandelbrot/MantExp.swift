//
//  MantExp.swift
//  Mandelbrot
//
//  Swift port of mantexp.cpp / MantexpComplex.cpp from the reference C++
//  project (MandelbrotPerturbation). This is the "FloatExp" extended-range
//  number: a Double mantissa plus an Int base-2 exponent.
//
//  Why it exists: the Series-Approximation coefficients A_n … E_n and the
//  powers δ², δ³, … overflow / underflow ordinary Double during the
//  stopping-criterion test at deep zoom. FloatExp keeps the mantissa ~O(1)
//  and tracks the exponent separately, so magnitudes from 2^-2,000,000,000
//  to 2^+2,000,000,000 are representable.
//
//  These types run on the CPU only (to build the reference data). A parallel,
//  GPU-side `ME` struct lives in Mandelbrot.metal for the extreme kernel.
//

import Foundation
import ComplexModule

// MARK: - low-level base-2 helpers (frexp / ldexp equivalents)

@inline(__always)
func feFrexp(_ x: Double) -> (mantissa: Double, exp: Int) {
    // Returns (m, e) with x = m · 2^e and m ∈ [0.5, 1), matching C's frexp.
    if x == 0 || !x.isFinite { return (x, 0) }
    return (x.significand * 0.5, x.exponent + 1)   // significand ∈ [1,2) → halve
}

@inline(__always)
func feLdexp(_ m: Double, _ n: Int) -> Double {
    // m · 2^n, robust to very large |n| (gracefully saturates to 0 / ±inf).
    if m == 0 || !m.isFinite { return m }
    return m * Double(sign: .plus, exponent: n, significand: 1.0)
}

// MARK: - MantExp  (real extended-range value, == mantexp.cpp)

struct MantExp: CustomStringConvertible {
    var mantissa: Double = 0
    var exp: Int = 0

    init() {}
    init(mantissa: Double, exp: Int) { self.mantissa = mantissa; self.exp = exp }
    init(_ number: Double) { let f = feFrexp(number); mantissa = f.mantissa; exp = f.exp }

    // Normalise mantissa back into [0.5, 1).
    mutating func reduce() {
        let f = feFrexp(mantissa)
        if mantissa != f.mantissa { exp += f.exp; mantissa = f.mantissa }
    }

    var toDouble: Double { feLdexp(mantissa, exp) }
    var description: String {
        (exp < 1000 && exp > -1000) ? "\(toDouble)" : "\(mantissa) * 2^\(exp)"
    }

    static func * (lhs: MantExp, rhs: Double) -> MantExp {
        var r = MantExp(mantissa: lhs.mantissa * rhs, exp: lhs.exp)
        r.reduce(); return r
    }

    static func < (lhs: MantExp, rhs: MantExp) -> Bool {
        var a = lhs, b = rhs
        a.reduce(); b.reduce()
        if a.exp != b.exp { return a.exp < b.exp }
        return a.mantissa < b.mantissa
    }
}

// MARK: - MEComplex  (complex extended-range value, == mantexpComplex.cpp)

struct MEComplex {
    var mantissaReal: Double = 0
    var mantissaImag: Double = 0
    var exp: Int = 0

    init() {}
    init(mantissaReal: Double, mantissaImag: Double, exp: Int) {
        self.mantissaReal = mantissaReal; self.mantissaImag = mantissaImag; self.exp = exp
        reduce()
    }
    init(_ real: Double, _ imag: Double) {
        mantissaReal = real; mantissaImag = imag; exp = 0
        reduce()
    }
    init(_ c: Complex<Double>) { self.init(c.real, c.imaginary) }

    // Bring both components onto a common exponent (the smaller one), matching
    // the reference mantexpComplex::Reduce().
    mutating func reduce() {
        let (mr, er) = feFrexp(mantissaReal)
        let (mi, ei) = feFrexp(mantissaImag)
        if mantissaReal == 0 && mantissaImag == 0 { exp = 0; return }
        if mantissaImag == 0 { mantissaReal = mr; exp = er + exp; mantissaImag = 0; return }
        if mantissaReal == 0 { mantissaImag = mi; exp = ei + exp; mantissaReal = 0; return }
        let realExp = er + exp
        let imagExp = ei + exp
        if realExp == imagExp {
            mantissaReal = mr; mantissaImag = mi; exp = realExp
        } else if realExp > imagExp {
            mantissaReal = feLdexp(mr, realExp - imagExp)   // scale larger up
            mantissaImag = mi
            exp = imagExp
        } else {
            mantissaImag = feLdexp(mi, imagExp - realExp)
            mantissaReal = mr
            exp = realExp
        }
    }

    var toComplex: Complex<Double> {
        Complex(feLdexp(mantissaReal, exp), feLdexp(mantissaImag, exp))
    }

    // |z|² as a (still extended-range) MantExp:  (mr² + mi²) · 2^(2e)
    func normMant() -> MantExp {
        MantExp(mantissa: mantissaReal * mantissaReal + mantissaImag * mantissaImag,
                exp: exp * 2)
    }

    func square() -> MEComplex {
        var r = MEComplex()
        r.mantissaReal = mantissaReal * mantissaReal - mantissaImag * mantissaImag
        r.mantissaImag = 2 * mantissaReal * mantissaImag
        r.exp = exp * 2
        r.reduce()
        return r
    }

    static func + (a: MEComplex, b: MEComplex) -> MEComplex {
        if a.mantissaReal == 0 && a.mantissaImag == 0 { return b }
        if b.mantissaReal == 0 && b.mantissaImag == 0 { return a }
        var r = MEComplex()
        if a.exp >= b.exp {
            let d = a.exp - b.exp
            r.mantissaReal = a.mantissaReal + feLdexp(b.mantissaReal, -d)
            r.mantissaImag = a.mantissaImag + feLdexp(b.mantissaImag, -d)
            r.exp = a.exp
        } else {
            let d = b.exp - a.exp
            r.mantissaReal = b.mantissaReal + feLdexp(a.mantissaReal, -d)
            r.mantissaImag = b.mantissaImag + feLdexp(a.mantissaImag, -d)
            r.exp = b.exp
        }
        r.reduce()
        return r
    }

    static func + (a: MEComplex, realAddend: Double) -> MEComplex {
        a + MEComplex(realAddend, 0)
    }

    static func * (a: MEComplex, b: MEComplex) -> MEComplex {
        var r = MEComplex()
        r.mantissaReal = a.mantissaReal * b.mantissaReal - a.mantissaImag * b.mantissaImag
        r.mantissaImag = a.mantissaReal * b.mantissaImag + a.mantissaImag * b.mantissaReal
        r.exp = a.exp + b.exp
        r.reduce()
        return r
    }

    static func * (a: MEComplex, s: Double) -> MEComplex {
        var r = MEComplex()
        r.mantissaReal = a.mantissaReal * s
        r.mantissaImag = a.mantissaImag * s
        r.exp = a.exp
        r.reduce()
        return r
    }

    // Multiply by an O(1) complex value (e.g. a reference-orbit point X_n).
    static func * (a: MEComplex, c: Complex<Double>) -> MEComplex {
        a * MEComplex(c)
    }
}

// Compact struct uploaded to the FloatExp Metal kernel (mirrors `ME` in the
// .metal file). 32-bit mantissa is plenty: the SA seed only needs ~7 figures
// of *relative* accuracy per term.
struct MEGpu {
    var mr: Float
    var mi: Float
    var e:  Int32
    init(_ m: MEComplex) { mr = Float(m.mantissaReal); mi = Float(m.mantissaImag); e = Int32(m.exp) }
}
