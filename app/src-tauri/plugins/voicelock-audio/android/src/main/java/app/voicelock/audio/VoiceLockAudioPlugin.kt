package app.voicelock.audio

import android.annotation.SuppressLint
import android.content.Context
import android.content.Intent
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.os.Build
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.concurrent.thread

data class AndroidAudioRoute(
    val inputName: String,
    val outputName: String,
    val headphonesConnected: Boolean,
    val bluetoothA2dp: Boolean,
)

/**
 * Android low-latency audio engine capturing clean 16 kHz PCM from device microphone
 * (`VOICE_RECOGNITION` / `UNPROCESSED`) and routing isolated speech to A2DP / wired headphones.
 */
class VoiceLockAndroidAudioEngine(
    private val context: Context,
    var sink: IsolatedAudioSink = NoopAudioSink,
) {
    private val running = AtomicBoolean(false)
    private var workerThread: Thread? = null

    var onProcessHop: ((FloatArray) -> FloatArray)? = null

    fun currentRoute(): AndroidAudioRoute {
        val am = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        val outputs = am.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
        val a2dp = outputs.firstOrNull { it.type == AudioDeviceInfo.TYPE_BLUETOOTH_A2DP }
        val wired = outputs.firstOrNull {
            it.type == AudioDeviceInfo.TYPE_WIRED_HEADPHONES ||
                it.type == AudioDeviceInfo.TYPE_WIRED_HEADSET ||
                it.type == AudioDeviceInfo.TYPE_USB_HEADSET
        }
        val activeOut = a2dp ?: wired
        return AndroidAudioRoute(
            inputName = "Phone Mic",
            outputName = activeOut?.productName?.toString() ?: "Phone Speaker",
            headphonesConnected = activeOut != null,
            bluetoothA2dp = a2dp != null,
        )
    }

    @SuppressLint("MissingPermission")
    fun start() {
        if (!running.compareAndSet(false, true)) return
        val svcIntent = Intent(context, VoiceLockForegroundService::class.java)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            context.startForegroundService(svcIntent)
        } else {
            context.startService(svcIntent)
        }

        workerThread = thread(name = "voicelock-android-audio") {
            val source = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
                MediaRecorder.AudioSource.UNPROCESSED
            } else {
                MediaRecorder.AudioSource.VOICE_RECOGNITION
            }
            val minIn = AudioRecord.getMinBufferSize(
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_FLOAT,
            ).coerceAtLeast(HOP_SAMPLES * 4)

            val recorder = AudioRecord(
                source,
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_FLOAT,
                minIn * 2,
            )

            val track = AudioTrack.Builder()
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA) // Routes over wideband A2DP!
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build(),
                )
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setSampleRate(SAMPLE_RATE)
                        .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                        .build(),
                )
                .setBufferSizeInBytes(HOP_SAMPLES * 8)
                .setTransferMode(AudioTrack.MODE_STREAM)
                .build()

            val hopBuf = FloatArray(HOP_SAMPLES)
            recorder.startRecording()
            track.play()

            try {
                while (running.get()) {
                    val read = recorder.read(hopBuf, 0, HOP_SAMPLES, AudioRecord.READ_BLOCKING)
                    if (read <= 0) continue
                    val chunk = if (read == HOP_SAMPLES) hopBuf.copyOf() else hopBuf.copyOf(read)
                    val isolated = onProcessHop?.invoke(chunk) ?: chunk
                    sink.onIsolatedChunk(
                        isolated,
                        IsolatedChunkMeta(emptyList(), emptyList(), System.currentTimeMillis()),
                    )
                    track.write(isolated, 0, isolated.size, AudioTrack.WRITE_BLOCKING)
                }
            } finally {
                recorder.stop()
                recorder.release()
                track.stop()
                track.release()
            }
        }
    }

    fun stop() {
        if (!running.compareAndSet(true, false)) return
        workerThread?.join(500)
        workerThread = null
        context.stopService(Intent(context, VoiceLockForegroundService::class.java))
    }

    companion object {
        private const val SAMPLE_RATE = 16_000
        private const val HOP_SAMPLES = 5_120 // 320 ms @ 16 kHz
    }
}
