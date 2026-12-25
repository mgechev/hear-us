package app.voicelock.audio

/**
 * Metadata delivered alongside each isolated 16 kHz PCM chunk for v2 live EN+BG captions
 * (e.g., whisper.cpp or BuzzASR) with zero pipeline rewrite.
 */
data class IsolatedChunkMeta(
    val selectedSpeakerIds: List<String>,
    val activeSpeakerLabels: List<String>,
    val timestampMs: Long,
    val sampleRate: Int = 16_000,
)

/** Non-blocking extension seam matching Rust and Swift `IsolatedAudioSink`. */
interface IsolatedAudioSink {
    fun onIsolatedChunk(pcm16k: FloatArray, meta: IsolatedChunkMeta)
}

/** Default v1 zero-overhead no-op sink. */
object NoopAudioSink : IsolatedAudioSink {
    override fun onIsolatedChunk(pcm16k: FloatArray, meta: IsolatedChunkMeta) = Unit
}
