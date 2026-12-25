import Foundation

/// Metadata delivered alongside each isolated 16 kHz PCM chunk for v2 live EN+BG captions
/// (e.g., whisper.cpp or BuzzASR) with zero pipeline refactoring.
public struct IsolatedChunkMeta: Sendable {
    public let selectedSpeakerIds: [String]
    public let activeSpeakerLabels: [String]
    public let timestampMs: UInt64
    public let sampleRate: Int

    public init(
        selectedSpeakerIds: [String],
        activeSpeakerLabels: [String],
        timestampMs: UInt64,
        sampleRate: Int = 16_000
    ) {
        self.selectedSpeakerIds = selectedSpeakerIds
        self.activeSpeakerLabels = activeSpeakerLabels
        self.timestampMs = timestampMs
        self.sampleRate = sampleRate
    }
}

/// Non-blocking extension seam matching Rust `IsolatedAudioSink` trait.
public protocol IsolatedAudioSink: Sendable {
    func onIsolatedChunk(_ pcm16k: [Float], meta: IsolatedChunkMeta)
}

/// Default v1 zero-overhead no-op sink.
public struct NoopAudioSink: IsolatedAudioSink {
    public init() {}
    public func onIsolatedChunk(_ pcm16k: [Float], meta: IsolatedChunkMeta) {}
}
