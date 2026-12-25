import CoreML
import Foundation

/// Runs `VoiceLockSeparator.mlpackage` on the Apple Neural Engine (ANE) / GPU.
/// Input:  `mix_spec`   [1, 2, 257, 201] (Float32 Complex STFT of 1.60 s @ 16 kHz)
/// Output: `stem0_spec`, `stem1_spec` [1, 2, 257, 201]
public final class CoreMLSeparator {
    public static let bins = 257
    public static let frames = 201
    public static let tensorCount = 2 * bins * frames

    private let model: MLModel

    public init(packageURL: URL) throws {
        let config = MLModelConfiguration()
        config.computeUnits = .all // Prefer Apple Neural Engine + GPU
        let compiledURL = try MLModel.compileModel(at: packageURL)
        self.model = try MLModel(contentsOf: compiledURL, configuration: config)
    }

    public func separate(mixSpec: [Float]) throws -> (stem0: [Float], stem1: [Float], latencyMs: Double) {
        precondition(mixSpec.count == Self.tensorCount, "Expected \(Self.tensorCount) floats")
        let t0 = CFAbsoluteTimeGetCurrent()

        let shape: [NSNumber] = [1, 2, NSNumber(value: Self.bins), NSNumber(value: Self.frames)]
        let array = try MLMultiArray(shape: shape, dataType: .float32)
        let dst = array.dataPointer.bindMemory(to: Float.self, capacity: Self.tensorCount)
        mixSpec.withUnsafeBufferPointer { src in
            if let base = src.baseAddress {
                dst.update(from: base, count: Self.tensorCount)
            }
        }

        let input = try MLDictionaryFeatureProvider(dictionary: ["mix_spec": array])
        let out = try model.prediction(from: input)

        guard
            let s0 = out.featureValue(for: "stem0_spec")?.multiArrayValue,
            let s1 = out.featureValue(for: "stem1_spec")?.multiArrayValue
        else {
            throw NSError(domain: "VoiceLockCoreML", code: -1, userInfo: [
                NSLocalizedDescriptionKey: "Missing stem0_spec / stem1_spec outputs",
            ])
        }

        let latencyMs = (CFAbsoluteTimeGetCurrent() - t0) * 1_000.0
        return (Self.extractFloats(s0), Self.extractFloats(s1), latencyMs)
    }

    private static func extractFloats(_ array: MLMultiArray) -> [Float] {
        let count = array.count
        var result = [Float](repeating: 0, count: count)
        if array.dataType == .float32 {
            let ptr = array.dataPointer.bindMemory(to: Float.self, capacity: count)
            result.withUnsafeMutableBufferPointer { dst in
                dst.baseAddress?.update(from: ptr, count: count)
            }
        } else {
            for i in 0..<count {
                result[i] = array[i].floatValue
            }
        }
        return result
    }
}
