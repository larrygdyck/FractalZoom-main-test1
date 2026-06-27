//
//  PerturbationRenderModel.swift
//  Mandelbrot
//
//  Multi-GPU perturbation-theory renderer. Mirrors the layout of
//  GPURenderModel.swift (MandelbrotMetalRenderer): it filters to the discrete
//  GPUs, splits the image into horizontal row-strips (one command buffer per
//  device), and assembles the strips into one NSImage.
//
//  The difference from MandelbrotMetalRenderer is the work each pixel does:
//  instead of iterating absolute coordinates in float (which dies past ~1e5
//  zoom), every pixel follows a high-precision reference orbit using cheap
//  RELATIVE float (or FloatExp) deltas — the heart of perturbation theory.
//

import Foundation
import Metal
import SwiftUI

final class MandelbrotPerturbationRenderer {

    // Must match `PerturbParams` in Mandelbrot.metal field-for-field.
    struct PerturbParams {
        var pixelSpacingMant: Float
        var pixelSpacingExp:  Int32
        var logPixelSpacing:  Float
        var width:            UInt32
        var height:           UInt32
        var maxIter:          UInt32
        var rowOffset:        UInt32
        var rowCount:         UInt32
        var maxRefIter:       UInt32
        var skippedIterations:UInt32
        var numCoefficients:  UInt32
    }

    struct DeviceContext {
        let device:          MTLDevice
        let queue:           MTLCommandQueue
        let pipelineFloat:   MTLComputePipelineState   // mandelbrotPerturbation
        let pipelineExtreme: MTLComputePipelineState   // mandelbrotPerturbationExtreme
    }

    let contexts: [DeviceContext]
    var deviceNames: [String] { contexts.map { $0.device.name } }

    /// Above this magnification the per-pixel delta underflows 32-bit float, so
    /// we switch to the FloatExp kernel. (Kept well under float's ~1e33 ceiling.)
    static let extremeZoomThreshold: Double = 1e30

    init() {
        let all      = MTLCopyAllDevices()
        let discrete = all.filter { !$0.isLowPower }     // prefer discrete GPUs (Intel Mac safe)
        let chosen   = discrete.isEmpty ? all : discrete

        var built: [DeviceContext] = []
        for device in chosen {
            guard let queue   = device.makeCommandQueue(),
                  let library = device.makeDefaultLibrary(),
                  let fnFloat = library.makeFunction(name: "mandelbrotPerturbation"),
                  let fnExt   = library.makeFunction(name: "mandelbrotPerturbationExtreme"),
                  let pipeF   = try? device.makeComputePipelineState(function: fnFloat),
                  let pipeE   = try? device.makeComputePipelineState(function: fnExt)
            else { continue }
            built.append(DeviceContext(device: device, queue: queue,
                                       pipelineFloat: pipeF, pipelineExtreme: pipeE))
        }
        self.contexts = built
    }

    /// Renders one perturbation frame.
    /// - Parameters:
    ///   - centerRealString/centerImagString: zoom centre as text (full precision).
    func renderImage(centerRealString: String, centerImagString: String,
                     zoom: Double, maxIter: Int, size: Int,
                     useSeriesApproximation: Bool = true,
                     progress: ProgressReporter?) -> NSImage? {
        guard !contexts.isEmpty, size > 0 else { return nil }
        let width = size, height = size

        // ---- 1. One-time high-precision work on the CPU -------------------------
        let ref = ReferenceOrbitBuilder.build(centerRealString: centerRealString,
                                              centerImagString: centerImagString,
                                              zoom: zoom, size: size, maxIter: maxIter,
                                              numCoefficients: 5,
                                              useSeriesApproximation: useSeriesApproximation)
        let useExtreme = zoom > Self.extremeZoomThreshold

        // ---- 2. Split the image into one row-strip per GPU ----------------------
        let n         = contexts.count
        let baseRows  = height / n
        let extraRows = height % n

        struct Strip {
            let ctx: DeviceContext
            let buffer: MTLBuffer
            let cmd: MTLCommandBuffer
            let rowOffset: Int
            let rowCount: Int
        }
        var strips: [Strip] = []
        var cursor = 0

        let completed = AtomicCounter()
        let total = contexts.count

        for (i, ctx) in contexts.enumerated() {
            // Same row distribution as MandelbrotMetalRenderer: spread the
            // remainder rows across the first `extraRows` devices.
            let rows = baseRows + (i < extraRows ? 1 : 0)
            if rows == 0 { continue }

            let outStorage: MTLResourceOptions = ctx.device.hasUnifiedMemory
                ? [.storageModeShared] : [.storageModeManaged]
            let inStorage: MTLResourceOptions = ctx.device.hasUnifiedMemory
                ? [.storageModeShared] : [.storageModeManaged]

            let outBytes = width * rows * 4
            guard let out = ctx.device.makeBuffer(length: outBytes, options: outStorage)
            else { continue }

            // Reference orbit (X_0 … X_maxRefIter) — uploaded once per device.
            let orbitCount = ref.xn.count   // == maxRefIter + 1
            guard let orbitBuf = ref.xn.withUnsafeBytes({ raw in
                ctx.device.makeBuffer(bytes: raw.baseAddress!,
                                      length: orbitCount * MemoryLayout<SIMD2<Float>>.stride,
                                      options: inStorage)
            }) else { continue }

            // SA coefficients (A_m … E_m) in the form the chosen kernel expects.
            let saBuf: MTLBuffer?
            if useExtreme {
                saBuf = ref.saCoeffsExtended.withUnsafeBytes { raw in
                    ctx.device.makeBuffer(bytes: raw.baseAddress!,
                                          length: ref.saCoeffsExtended.count * MemoryLayout<MEGpu>.stride,
                                          options: inStorage)
                }
            } else {
                saBuf = ref.saCoeffsFloat.withUnsafeBytes { raw in
                    ctx.device.makeBuffer(bytes: raw.baseAddress!,
                                          length: ref.saCoeffsFloat.count * MemoryLayout<SIMD2<Float>>.stride,
                                          options: inStorage)
                }
            }
            guard let saCoeffBuf = saBuf else { continue }

            var params = PerturbParams(
                pixelSpacingMant: ref.pixelSpacingMant,
                pixelSpacingExp:  ref.pixelSpacingExp,
                logPixelSpacing:  ref.logPixelSpacing,
                width:  UInt32(width), height: UInt32(height),
                maxIter: UInt32(maxIter),
                rowOffset: UInt32(cursor), rowCount: UInt32(rows),
                maxRefIter: UInt32(ref.maxRefIter),
                skippedIterations: UInt32(ref.skippedIterations),
                numCoefficients: UInt32(ref.numCoefficients))

            guard let paramsBuf = ctx.device.makeBuffer(
                    bytes: &params,
                    length: MemoryLayout<PerturbParams>.stride,
                    options: [.storageModeShared]),
                  let cmd = ctx.queue.makeCommandBuffer(),
                  let enc = cmd.makeComputeCommandEncoder()
            else { continue }

            enc.setComputePipelineState(useExtreme ? ctx.pipelineExtreme : ctx.pipelineFloat)
            enc.setBuffer(out,         offset: 0, index: 0)
            enc.setBuffer(paramsBuf,   offset: 0, index: 1)
            enc.setBuffer(orbitBuf,    offset: 0, index: 2)
            enc.setBuffer(saCoeffBuf,  offset: 0, index: 3)

            // Uniform threadgroups + an in-kernel bounds check. This avoids relying
            // on non-uniform `dispatchThreads`, which is not guaranteed on every
            // Intel/AMD Mac GPU — the portable choice the brief calls for.
            let tg     = MTLSize(width: 16, height: 16, depth: 1)
            let groups = MTLSize(width:  (width + 15) / 16,
                                 height: (rows  + 15) / 16, depth: 1)
            enc.dispatchThreadgroups(groups, threadsPerThreadgroup: tg)
            enc.endEncoding()

            if !ctx.device.hasUnifiedMemory, let blit = cmd.makeBlitCommandEncoder() {
                blit.synchronize(resource: out)
                blit.endEncoding()
            }

            cmd.addCompletedHandler { _ in
                let done = completed.increment()
                progress?.set(Double(done) / Double(total))
            }
            cmd.commit()

            strips.append(Strip(ctx: ctx, buffer: out, cmd: cmd,
                                rowOffset: cursor, rowCount: rows))
            cursor += rows
        }

        // ---- 3. Gather the strips into the final image --------------------------
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        pixels.withUnsafeMutableBufferPointer { dst in
            for s in strips {
                s.cmd.waitUntilCompleted()
                let src = s.buffer.contents().assumingMemoryBound(to: UInt8.self)
                memcpy(dst.baseAddress!.advanced(by: s.rowOffset * width * 4),
                       src, s.rowCount * width * 4)
            }
        }
        return Self.makeImage(pixels: pixels, width: width, height: height)
    }

    private static func makeImage(pixels: [UInt8], width: Int, height: Int) -> NSImage? {
        guard let provider = CGDataProvider(data: Data(pixels) as CFData) else { return nil }
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
        guard let cg = CGImage(
            width: width, height: height,
            bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: info,
            provider: provider, decode: nil,
            shouldInterpolate: false, intent: .defaultIntent)
        else { return nil }
        return NSImage(cgImage: cg, size: NSSize(width: width, height: height))
    }
}
