//
//  Mandelbrot.metal
//  Mandelbrot
//
//  Created by Larry on 2026-05-06.
//
//  Perturbation Theory + Series Approximation kernels added 2026.
//  The original `mandelbrotDEM` (absolute-coordinate, float, distance-estimate)
//  kernel is UNCHANGED. Two new kernels are appended:
//
//    * mandelbrotPerturbation         -- float2 delta path (zoom up to ~1e33)
//    * mandelbrotPerturbationExtreme  -- FloatExp delta path (effectively unlimited)
//
//  Both consume a reference orbit + Series-Approximation coefficients that are
//  pre-computed ONCE on the CPU at high precision (see ReferenceOrbit.swift).
//  This is the key reason perturbation maps so well onto Metal: Metal Shading
//  Language has no `double`, so the expensive high-precision work is done once
//  on the host, and every pixel only does cheap, relative (delta) float math.
//

#include <metal_stdlib>
using namespace metal;

// =====================================================================
//  ORIGINAL coloring helpers (unchanged) -- LCH -> Lab -> XYZ -> sRGB
// =====================================================================

static float3 labToRGB(float L, float a, float b) {
    float fy = (L + 16.0f) / 116.0f;
    float fx = a / 500.0f + fy;
    float fz = fy - b / 200.0f;

    const float delta  = 6.0f / 29.0f;
    const float delta3 = 3.0f * delta * delta;
    const float shift  = 4.0f / 29.0f;

    float X = fx > delta ? fx*fx*fx : delta3 * (fx - shift);
    float Y = fy > delta ? fy*fy*fy : delta3 * (fy - shift);
    float Z = fz > delta ? fz*fz*fz : delta3 * (fz - shift);
    X *= 0.95047f; Y *= 1.0f; Z *= 1.08883f;

    float3 lin;
    lin.x = X *  3.2404542f + Y * -1.5371385f + Z * -0.4985314f;
    lin.y = X * -0.9692660f + Y *  1.8760108f + Z *  0.0415560f;
    lin.z = X *  0.0556434f + Y * -0.2040259f + Z *  1.0572252f;
    lin = clamp(lin, 0.0f, 1.0f);

    float3 g;
    g.x = lin.x <= 0.0031308f ? 12.92f*lin.x : 1.055f*pow(lin.x, 1.0f/2.4f) - 0.055f;
    g.y = lin.y <= 0.0031308f ? 12.92f*lin.y : 1.055f*pow(lin.y, 1.0f/2.4f) - 0.055f;
    g.z = lin.z <= 0.0031308f ? 12.92f*lin.z : 1.055f*pow(lin.z, 1.0f/2.4f) - 0.055f;
    return g;
}

static float3 lchToRGB(float L, float C, float H) {
    float hRad = H * (M_PI_F / 180.0f);
    return labToRGB(L, cos(hRad) * C, sin(hRad) * C);
}

// =====================================================================
//  ORIGINAL kernel (unchanged): standard escape-time + distance estimate.
//  Works only at shallow zoom because it builds ABSOLUTE coordinates in
//  float, which lose the small per-pixel offset beyond ~1e5 magnification.
// =====================================================================

struct Params {
    float2 center;
    float  span;
    uint   width;
    uint   height;
    uint   maxIter;
    uint   rowOffset;
    uint   rowCount;
};

kernel void mandelbrotDEM(
    device   uchar4* output  [[buffer(0)]],
    constant Params& params  [[buffer(1)]],
    uint2            gid     [[thread_position_in_grid]])
{
    if (gid.x >= params.width || gid.y >= params.rowCount) return;

    uint  absY         = gid.y + params.rowOffset;
    float pixelSpacing = params.span / float(params.width);
    float cr = params.center.x + (float(gid.x) - float(params.width)  * 0.5f) * pixelSpacing;
    float ci = params.center.y - (float(absY)  - float(params.height) * 0.5f) * pixelSpacing;

    float2 z  = float2(0.0f);
    float2 dz = float2(0.0f);
    const float bailoutSq  = 1e8f;
    const float dzSwitchSq = 1e30f;

    uint  iter      = 0;
    bool  escaped   = false;
    bool  dzInLog   = false;
    float logDzMag  = 0.0f;

    for (uint i = 0; i < params.maxIter; ++i) {
        if (!dzInLog) {
            float2 ndz;
            ndz.x = 2.0f * (z.x * dz.x - z.y * dz.y) + 1.0f;
            ndz.y = 2.0f * (z.x * dz.y + z.y * dz.x);
            dz = ndz;
            if (dot(dz, dz) > dzSwitchSq) {
                logDzMag = 0.5f * log(dot(dz, dz));
                dzInLog  = true;
            }
        } else {
            logDzMag += 0.69314718f + 0.5f * log(dot(z, z) + 1e-30f);
        }

        float nzx = z.x * z.x - z.y * z.y + cr;
        float nzy = 2.0f * z.x * z.y + ci;
        z = float2(nzx, nzy);
        iter = i + 1;
        if (dot(z, z) > bailoutSq) { escaped = true; break; }
    }

    uchar4 color;
    if (!escaped) {
        color = uchar4(0, 0, 0, 255);
    } else {
        float zMag    = length(z);
        float logZmag = log(zMag);
        float logDz   = dzInLog ? logDzMag : log(length(dz) + 1e-30f);

        float logDist = 0.69314718f + logZmag + log(logZmag) - logDz;
        float d       = exp(logDist) / pixelSpacing;
        float shade   = 1.0f - exp(-2.0f * d);

        float smooth  = float(iter) + 1.0f - log2(logZmag);
        float t       = 1.0f - exp(-smooth * 0.045f);
        float hue     = fmod(t * 3.0f * 360.0f, 360.0f);
        if (hue < 0.0f) hue += 360.0f;

        float L = 12.0f + 72.0f * shade;
        float C = 28.0f + 55.0f * shade;
        float3 rgb = lchToRGB(L, C, hue);

        color = uchar4(
            (uchar)clamp(rgb.x * 255.0f, 0.0f, 255.0f),
            (uchar)clamp(rgb.y * 255.0f, 0.0f, 255.0f),
            (uchar)clamp(rgb.z * 255.0f, 0.0f, 255.0f),
            255);
    }

    output[gid.y * params.width + gid.x] = color;
}

// =====================================================================
//  SHARED helpers for the perturbation kernels
// =====================================================================

// Complex (float2) multiply: (a.x + a.y i)(b.x + b.y i)
static inline float2 cmul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y,
                  a.x * b.y + a.y * b.x);
}

// Shared coloring. `logPixelSpacing = log(span / width)` is passed in (a log,
// so it stays finite even at extreme zoom where pixelSpacing itself underflows).
// `z` is the combined orbit point Y = X + delta at bail-out; `der` is the orbit
// derivative dY/dc used for the distance-estimate shade (matches mandelbrotDEM).
static uchar4 shadePerturb(float2 z, float2 der, bool derInLog, float logDerMag,
                           uint iter, bool escaped, float logPixelSpacing) {
    if (!escaped) return uchar4(0, 0, 0, 255);

    float zMag    = length(z);
    float logZmag = log(zMag);
    float logDz   = derInLog ? logDerMag : log(length(der) + 1e-30f);

    float logDist = 0.69314718f + logZmag + log(logZmag) - logDz;
    float d       = exp(logDist - logPixelSpacing);   // == exp(logDist)/pixelSpacing
    float shade   = 1.0f - exp(-2.0f * d);

    float smooth  = float(iter) + 1.0f - log2(logZmag);
    float t       = 1.0f - exp(-smooth * 0.045f);
    float hue     = fmod(t * 3.0f * 360.0f, 360.0f);
    if (hue < 0.0f) hue += 360.0f;

    float L = 12.0f + 72.0f * shade;
    float C = 28.0f + 55.0f * shade;
    float3 rgb = lchToRGB(L, C, hue);

    return uchar4(
        (uchar)clamp(rgb.x * 255.0f, 0.0f, 255.0f),
        (uchar)clamp(rgb.y * 255.0f, 0.0f, 255.0f),
        (uchar)clamp(rgb.z * 255.0f, 0.0f, 255.0f),
        255);
}

// Parameters shared by both perturbation kernels.
// pixelSpacing is delivered as a (mantissa, base-2 exponent) pair so that the
// FloatExp kernel can use it even when the true value underflows 32-bit float.
struct PerturbParams {
    float pixelSpacingMant;   // mantissa of pixelSpacing  (= span / width)
    int   pixelSpacingExp;    // base-2 exponent of pixelSpacing
    float logPixelSpacing;    // log(span / width), used by the shader for DEM
    uint  width;
    uint  height;
    uint  maxIter;
    uint  rowOffset;
    uint  rowCount;
    uint  maxRefIter;         // last valid index of refOrbit (orbit "starts with zero")
    uint  skippedIterations;  // iterations the Series Approximation lets us skip
    uint  numCoefficients;    // number of SA terms supplied (0..5)
};

// =====================================================================
//  KERNEL 1: float2 perturbation + Series Approximation (zoom up to ~1e33)
//
//  Δ_{n+1} = 2·X_n·Δ_n + Δ_n² + δ      (perturbation recurrence)
//  with the Zhuoran rebasing rule for glitch-free single-reference rendering.
//  refOrbit[k] = X_k = z_k of the reference (X_0 = 0).
//  saCoeff[k]  = A_m, B_m, ... evaluated at the skip iteration m.
// =====================================================================

kernel void mandelbrotPerturbation(
    device   uchar4*       output    [[buffer(0)]],
    constant PerturbParams& p        [[buffer(1)]],
    device   const float2* refOrbit  [[buffer(2)]],
    constant float2* saCoeff   [[buffer(3)]],
    uint2                  gid       [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.rowCount) return;
    uint absY = gid.y + p.rowOffset;

    // pixelSpacing reconstructed from (mantissa, exponent). For zoom > ~1e33 this
    // underflows to 0 in float -- that is exactly when the host switches to the
    // FloatExp kernel below.
    float pixelSpacing = ldexp(p.pixelSpacingMant, p.pixelSpacingExp);

    // δ = this pixel's offset from the reference (image-relative, so it keeps full
    // float precision -- it is never added to a large absolute coordinate).
    float dcx =  (float(gid.x) - float(p.width)  * 0.5f) * pixelSpacing;
    float dcy = -(float(absY)  - float(p.height) * 0.5f) * pixelSpacing;
    float2 dc = float2(dcx, dcy);

    // ---- Series Approximation seeding -------------------------------------
    // Δ_m   = A_m δ + B_m δ² + ...          (jump straight to iteration m)
    // dY/dc = A_m + 2 B_m δ + 3 C_m δ² ...  (seed the DEM derivative too)
    float2 delta = float2(0.0f);
    float2 der   = float2(0.0f);
    uint   iter, refIter;
    if (p.skippedIterations > 0u) {
        float2 dpow = dc;                 // δ¹
        float2 dpowDer = float2(1.0f, 0.0f); // δ⁰
        for (uint k = 0; k < p.numCoefficients; ++k) {
            delta += cmul(saCoeff[k], dpow);
            der   += float(k + 1) * cmul(saCoeff[k], dpowDer);
            dpow    = cmul(dpow,    dc);
            dpowDer = cmul(dpowDer, dc);
        }
        iter    = p.skippedIterations;
        refIter = p.skippedIterations;
    } else {
        iter = 0u; refIter = 0u;          // Δ_0 = 0
    }

    const float bailoutSq  = 1e8f;
    const float derSwitchSq = 1e30f;
    bool  escaped  = false;
    bool  derInLog = false;
    float logDerMag = 0.0f;
    float2 y = refOrbit[refIter] + delta;

    while (iter < p.maxIter) {
        float2 X = refOrbit[refIter];
        y = X + delta;                    // Y_iter (combined orbit point)

        // DEM derivative: D_{n+1} = 2·Y_n·D_n + 1, switching to log-magnitude
        // once it would overflow float (identical scheme to mandelbrotDEM).
        if (!derInLog) {
            float2 nder;
            nder.x = 2.0f * (y.x * der.x - y.y * der.y) + 1.0f;
            nder.y = 2.0f * (y.x * der.y + y.y * der.x);
            der = nder;
            if (dot(der, der) > derSwitchSq) {
                logDerMag = 0.5f * log(dot(der, der));
                derInLog  = true;
            }
        } else {
            logDerMag += 0.69314718f + 0.5f * log(dot(y, y) + 1e-30f);
        }

        // Perturbation step: Δ_{n+1} = 2·X·Δ + Δ² + δ
        float2 twoXdelta;
        twoXdelta.x = 2.0f * (X.x * delta.x - X.y * delta.y);
        twoXdelta.y = 2.0f * (X.x * delta.y + X.y * delta.x);
        delta = twoXdelta + cmul(delta, delta) + dc;
        refIter += 1u;
        iter    += 1u;

        y = refOrbit[refIter] + delta;    // Y_iter (advanced)
        float ySq = dot(y, y);
        if (ySq > bailoutSq) { escaped = true; break; }

        // Zhuoran rebasing: if the delta orbit has caught up to / passed the
        // reference, or the reference orbit is exhausted, rebase to iteration 0
        // of the SAME reference orbit (which starts at zero).
        if (ySq < dot(delta, delta) || refIter >= p.maxRefIter) {
            delta   = y;
            refIter = 0u;
        }
    }

    output[gid.y * p.width + gid.x] =
        shadePerturb(y, der, derInLog, logDerMag, iter, escaped, p.logPixelSpacing);
}

// =====================================================================
//  FloatExp ("mantexp") complex type for the GPU.
//  Direct analogue of mantexpComplex.cpp from the reference C++ project.
//  value = (mr + mi·i) · 2^e   with the mantissa kept ~O(1) by meReduce.
//  This lifts the 32-bit float exponent limit (~1e±38) so the delta math
//  works at effectively unlimited magnification.
// =====================================================================

struct ME { float mr; float mi; int e; };

static inline ME meReduce(ME a) {
    float am = max(fabs(a.mr), fabs(a.mi));
    if (am == 0.0f) { a.e = 0; return a; }
    int ex;
    (void)frexp(am, ex);                 // am = m · 2^ex,  m ∈ [0.5,1)
    a.mr = ldexp(a.mr, -ex);
    a.mi = ldexp(a.mi, -ex);
    a.e += ex;
    return a;
}
static inline ME meFromF2(float2 v) { ME r; r.mr = v.x; r.mi = v.y; r.e = 0; return meReduce(r); }
static inline float2 meToF2(ME a)    { return float2(ldexp(a.mr, a.e), ldexp(a.mi, a.e)); }

static inline ME meAdd(ME a, ME b) {
    if (a.mr == 0.0f && a.mi == 0.0f) return b;
    if (b.mr == 0.0f && b.mi == 0.0f) return a;
    ME r;
    if (a.e >= b.e) {
        int d = a.e - b.e;
        r.mr = a.mr + ldexp(b.mr, -d);
        r.mi = a.mi + ldexp(b.mi, -d);
        r.e  = a.e;
    } else {
        int d = b.e - a.e;
        r.mr = b.mr + ldexp(a.mr, -d);
        r.mi = b.mi + ldexp(a.mi, -d);
        r.e  = b.e;
    }
    return meReduce(r);
}
static inline ME meMul(ME a, ME b) {
    ME r;
    r.mr = a.mr * b.mr - a.mi * b.mi;
    r.mi = a.mr * b.mi + a.mi * b.mr;
    r.e  = a.e + b.e;
    return meReduce(r);
}
static inline ME meScale(ME a, float s) { a.mr *= s; a.mi *= s; return meReduce(a); }
static inline ME meSquare(ME a) {
    ME r;
    r.mr = a.mr * a.mr - a.mi * a.mi;
    r.mi = 2.0f * a.mr * a.mi;
    r.e  = 2 * a.e;
    return meReduce(r);
}
// |a|² < |b|² without leaving the extended range
static inline bool meNormLess(ME a, ME b) {
    float na = a.mr * a.mr + a.mi * a.mi;
    float nb = b.mr * b.mr + b.mi * b.mi;
    if (na == 0.0f) return nb != 0.0f;
    if (nb == 0.0f) return false;
    return ldexp(na, 2 * a.e - 2 * b.e) < nb;   // compare na·2^(2eA) vs nb·2^(2eB)
}

// =====================================================================
//  KERNEL 2: FloatExp perturbation + Series Approximation (extreme zoom)
//  Same algorithm as kernel 1, but δ and Δ are carried in FloatExp so the
//  exponent range is essentially unlimited. The reference orbit X_n stays
//  in float2 (it is always O(1)). The DEM derivative also stays in float2
//  because the combined point Y = X + Δ is O(1) until escape.
// =====================================================================

kernel void mandelbrotPerturbationExtreme(
    device   uchar4*       output    [[buffer(0)]],
    constant PerturbParams& p        [[buffer(1)]],
    device   const float2* refOrbit  [[buffer(2)]],
    constant ME*           saCoeff   [[buffer(3)]],
    uint2                  gid       [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.rowCount) return;
    uint absY = gid.y + p.rowOffset;

    // δ in FloatExp: mantissa from the pixel offset, exponent from pixelSpacing.
    float ox =  (float(gid.x) - float(p.width)  * 0.5f);
    float oy = -(float(absY)  - float(p.height) * 0.5f);
    ME dc;
    dc.mr = ox * p.pixelSpacingMant;
    dc.mi = oy * p.pixelSpacingMant;
    dc.e  = p.pixelSpacingExp;
    dc = meReduce(dc);

    // Series Approximation seeding (FloatExp), exactly mirroring kernel 1.
    ME delta = ME{0.0f, 0.0f, 0};
    float2 der = float2(0.0f);
    uint iter, refIter;
    if (p.skippedIterations > 0u) {
        ME dpow = dc;                       // δ¹
        ME dacc = ME{0.0f, 0.0f, 0};      // derivative accumulator
        ME dpowDer = ME{1.0f, 0.0f, 0};   // δ⁰
        for (uint k = 0; k < p.numCoefficients; ++k) {
            delta = meAdd(delta, meMul(saCoeff[k], dpow));
            dacc  = meAdd(dacc,  meScale(meMul(saCoeff[k], dpowDer), float(k + 1)));
            dpow    = meMul(dpow,    dc);
            dpowDer = meMul(dpowDer, dc);
        }
        der = meToF2(dacc);
        iter    = p.skippedIterations;
        refIter = p.skippedIterations;
    } else {
        iter = 0u; refIter = 0u;
    }

    const float bailoutSq   = 1e8f;
    const float derSwitchSq = 1e30f;
    bool  escaped  = false;
    bool  derInLog = false;
    float logDerMag = 0.0f;
    float2 yF = refOrbit[refIter] + meToF2(delta);

    while (iter < p.maxIter) {
        float2 X = refOrbit[refIter];
        ME meY = meAdd(meFromF2(X), delta);
        yF = meToF2(meY);                  // O(1): safe to view in plain float

        // DEM derivative (float), as in kernel 1.
        if (!derInLog) {
            float2 nder;
            nder.x = 2.0f * (yF.x * der.x - yF.y * der.y) + 1.0f;
            nder.y = 2.0f * (yF.x * der.y + yF.y * der.x);
            der = nder;
            if (dot(der, der) > derSwitchSq) {
                logDerMag = 0.5f * log(dot(der, der));
                derInLog  = true;
            }
        } else {
            logDerMag += 0.69314718f + 0.5f * log(dot(yF, yF) + 1e-30f);
        }

        // Δ_{n+1} = 2·X·Δ + Δ² + δ  (all in FloatExp)
        ME twoX = meFromF2(2.0f * X);
        delta = meAdd(meAdd(meMul(twoX, delta), meSquare(delta)), dc);
        refIter += 1u;
        iter    += 1u;

        ME meY2 = meAdd(meFromF2(refOrbit[refIter]), delta);
        yF = meToF2(meY2);
        if (dot(yF, yF) > bailoutSq) { escaped = true; break; }

        // Zhuoran rebasing (FloatExp comparison so tiny deltas are handled).
        if (meNormLess(meY2, delta) || refIter >= p.maxRefIter) {
            delta   = meY2;
            refIter = 0u;
        }
    }

    output[gid.y * p.width + gid.x] =
        shadePerturb(yF, der, derInLog, logDerMag, iter, escaped, p.logPixelSpacing);
}
