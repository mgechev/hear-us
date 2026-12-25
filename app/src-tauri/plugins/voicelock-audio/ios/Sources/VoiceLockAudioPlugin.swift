import AVFoundation
import Foundation

/// Route snapshot mirrored to the Tauri/Solid 2.0 UI Audio Route Pill.
public struct IOSAudioRouteSnapshot: Sendable {
    public let inputName: String
    public let outputName: String
    public let headphonesConnected: Bool
    public let bluetoothA2DP: Bool
    public let sampleRateHz: Int
}

/// Manages low-overhead iOS audio capture and playback using `AVAudioEngine` + `AVAudioSession`.
///
/// CRITICAL AirPods / Bluetooth A2DP Rule:
/// - Default options are `[.allowBluetoothA2DP, .defaultToSpeaker]` (intentionally omitting `.allowBluetooth` HFP!).
/// - This captures crisp 48 kHz audio from the iPhone built-in mic while playing wideband A2DP audio
///   out to AirPods or wired headphones, avoiding 8–16 kHz SCO HFP degradation.
/// - Setting `preferBluetoothMic = true` explicitly enables `.allowBluetooth` only if the user opts in.
public final class VoiceLockIOSAudioManager {
    private let engine = AVAudioEngine()
    private let playerNode = AVAudioPlayerNode()
    private var preferBluetoothMic = false
    private var isRunning = false

    public var sink: IsolatedAudioSink = NoopAudioSink()
    public var onRouteChange: ((IOSAudioRouteSnapshot) -> Void)?
    public var onAudioChunk16k: (([Float]) -> [Float])?

    public init() {
        registerNotifications()
    }

    deinit {
        NotificationCenter.default.removeObserver(self)
        stop()
    }

    /// Configure `AVAudioSession` in `.measurement` mode (disables iOS AGC/voice-processing that fights neural SE).
    public func configureSession(preferBluetoothMic: Bool = false) throws {
        self.preferBluetoothMic = preferBluetoothMic
        let session = AVAudioSession.sharedInstance()
        var options: AVAudioSession.CategoryOptions = [.allowBluetoothA2DP, .defaultToSpeaker]
        if preferBluetoothMic {
            options.insert(.allowBluetoothHFP)
        }
        try session.setCategory(.playAndRecord, mode: .measurement, options: options)
        try session.setPreferredSampleRate(48_000)
        try session.setPreferredIOBufferDuration(0.010)
        try session.setActive(true)
        emitCurrentRoute()
    }

    public func start() throws {
        guard !isRunning else { return }
        try configureSession(preferBluetoothMic: preferBluetoothMic)

        let inputNode = engine.inputNode
        let hwFormat = inputNode.outputFormat(forBus: 0)
        guard let format16k = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16_000, channels: 1, interleaved: false) else {
            throw NSError(domain: "VoiceLockAudio", code: -2, userInfo: [NSLocalizedDescriptionKey: "Failed to build 16 kHz format"])
        }
        guard let converter = AVAudioConverter(from: hwFormat, to: format16k) else {
            throw NSError(domain: "VoiceLockAudio", code: -3, userInfo: [NSLocalizedDescriptionKey: "Failed to build sample-rate converter"])
        }

        engine.attach(playerNode)
        engine.connect(playerNode, to: engine.mainMixerNode, format: format16k)

        let bufferFrames: AVAudioFrameCount = 1_024
        inputNode.installTap(onBus: 0, bufferSize: bufferFrames, format: hwFormat) { [weak self] buffer, _ in
            self?.handleCapturedBuffer(buffer, converter: converter, format16k: format16k)
        }

        engine.prepare()
        try engine.start()
        playerNode.play()
        isRunning = true
    }

    public func stop() {
        guard isRunning else { return }
        engine.inputNode.removeTap(onBus: 0)
        playerNode.stop()
        engine.stop()
        isRunning = false
    }

    public func currentRoute() -> IOSAudioRouteSnapshot {
        let route = AVAudioSession.sharedInstance().currentRoute
        let inputPort = route.inputs.first
        let outputPort = route.outputs.first

        let outType = outputPort?.portType
        let isA2DP = outType == .bluetoothA2DP
        let isHeadphones = isA2DP || outType == .headphones || outType == .bluetoothLE || outType == .bluetoothHFP || outType == .usbAudio
        return IOSAudioRouteSnapshot(
            inputName: inputPort?.portName ?? "iPhone Mic",
            outputName: outputPort?.portName ?? "iPhone Speaker",
            headphonesConnected: isHeadphones,
            bluetoothA2DP: isA2DP,
            sampleRateHz: Int(AVAudioSession.sharedInstance().sampleRate)
        )
    }

    private func handleCapturedBuffer(
        _ buffer: AVAudioPCMBuffer,
        converter: AVAudioConverter,
        format16k: AVAudioFormat
    ) {
        let ratio = 16_000.0 / max(buffer.format.sampleRate, 1.0)
        let outCap = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 32
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: format16k, frameCapacity: outCap) else { return }

        var error: NSError?
        var consumed = false
        converter.convert(to: outBuf, error: &error) { _, outStatus in
            if consumed {
                outStatus.pointee = .noDataNow
                return nil
            }
            consumed = true
            outStatus.pointee = .haveData
            return buffer
        }
        guard error == nil, let ch = outBuf.floatChannelData?[0] else { return }
        let samples = Array(UnsafeBufferPointer(start: ch, count: Int(outBuf.frameLength)))
        let isolated = onAudioChunk16k?(samples) ?? samples

        let meta = IsolatedChunkMeta(
            selectedSpeakerIds: [],
            activeSpeakerLabels: [],
            timestampMs: UInt64(Date().timeIntervalSince1970 * 1_000)
        )
        sink.onIsolatedChunk(isolated, meta: meta)

        guard let playBuf = AVAudioPCMBuffer(pcmFormat: format16k, frameCapacity: AVAudioFrameCount(isolated.count)),
              let dst = playBuf.floatChannelData?[0]
        else { return }
        playBuf.frameLength = AVAudioFrameCount(isolated.count)
        isolated.withUnsafeBufferPointer { src in
            if let base = src.baseAddress {
                dst.update(from: base, count: isolated.count)
            }
        }
        playerNode.scheduleBuffer(playBuf, completionHandler: nil)
    }

    private func registerNotifications() {
        let nc = NotificationCenter.default
        nc.addObserver(self, selector: #selector(handleRouteChange), name: AVAudioSession.routeChangeNotification, object: nil)
        nc.addObserver(self, selector: #selector(handleInterruption), name: AVAudioSession.interruptionNotification, object: nil)
    }

    @objc private func handleRouteChange(_ note: Notification) {
        emitCurrentRoute()
    }

    @objc private func handleInterruption(_ note: Notification) {
        guard let info = note.userInfo,
              let rawType = info[AVAudioSessionInterruptionTypeKey] as? UInt,
              let type = AVAudioSession.InterruptionType(rawValue: rawType)
        else { return }

        if type == .began {
            playerNode.pause()
        } else if type == .ended, isRunning {
            try? AVAudioSession.sharedInstance().setActive(true)
            try? engine.start()
            playerNode.play()
        }
    }

    private func emitCurrentRoute() {
        onRouteChange?(currentRoute())
    }
}
