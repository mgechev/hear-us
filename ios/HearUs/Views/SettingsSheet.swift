import SwiftUI

struct SettingsSheet: View {
    @Environment(HearUsStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    private var status: EngineStatus { store.status }

    var body: some View {
        let strengthBinding = Binding<Float>(
            get: { status.settings.isolationStrength },
            set: { store.updateIsolationStrength($0) }
        )
        let trebleBinding = Binding<TrebleBoost>(
            get: { status.settings.trebleBoost },
            set: { store.updateTrebleBoost($0) }
        )
        let muteSelfBinding = Binding<Bool>(
            get: { status.settings.muteSelf },
            set: { store.updateMuteSelf($0) }
        )
        let btMicBinding = Binding<Bool>(
            get: { status.settings.preferBluetoothMic },
            set: { store.updatePreferBluetoothMic($0) }
        )

        NavigationStack {
            Form {
                Section {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text("Voice Isolation")
                            Spacer()
                            Text("\(Int((status.settings.isolationStrength * 100).rounded()))%")
                                .monospacedDigit()
                                .foregroundStyle(StudioTheme.accent)
                        }
                        Slider(value: strengthBinding, in: 0.5...1.0, step: 0.05)
                            .tint(StudioTheme.accent)
                        HStack {
                            Text("Natural Room")
                            Spacer()
                            Text("Max Focus")
                        }
                        .font(.caption2)
                        .foregroundStyle(StudioTheme.textMuted)
                    }
                    .padding(.vertical, 4)

                    VStack(alignment: .leading, spacing: 8) {
                        Text("Speech Clarity")
                        Picker("Speech Clarity", selection: trebleBinding) {
                            ForEach(TrebleBoost.allCases) { mode in
                                Text(mode.label).tag(mode)
                            }
                        }
                        .pickerStyle(.segmented)
                    }
                    .padding(.vertical, 4)

                    Toggle(isOn: muteSelfBinding) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Mute My Own Voice")
                            Text("Reduces echo when you speak")
                                .font(.caption)
                                .foregroundStyle(StudioTheme.textSecondary)
                        }
                    }
                    .tint(StudioTheme.accent)
                } header: {
                    Text("Hearing Profile")
                } footer: {
                    Text("Voice Isolation leaves a subtle natural room floor at 90%. Speech Clarity boosts 2–6 kHz consonants for high-frequency hearing loss.")
                }

                Section {
                    LabeledContent("Microphone", value: status.route.inputName)
                    LabeledContent("Output", value: status.route.outputName)

                    HStack {
                        Text("Switch Audio Output")
                        Spacer()
                        AudioRoutePicker()
                            .frame(width: 32, height: 32)
                    }

                    Toggle("Prefer Bluetooth Mic", isOn: btMicBinding)
                        .tint(StudioTheme.accent)
                } header: {
                    Text("Audio Route")
                } footer: {
                    Text("Keep Bluetooth Mic off to preserve full stereo A2DP clarity in your AirPods while capturing from your iPhone mic.")
                }

                Section("On-Device Engine") {
                    LabeledContent("Model") {
                        Text(status.modelName)
                            .foregroundStyle(StudioTheme.textSecondary)
                            .multilineTextAlignment(.trailing)
                    }
                    LabeledContent("Inference Latency") {
                        Text(status.latencyMs > 0 ? String(format: "%.1f ms", status.latencyMs) : "Warming up…")
                            .monospacedDigit()
                            .foregroundStyle(StudioTheme.accent)
                    }
                    LabeledContent("Real-Time Factor") {
                        Text(status.rtf > 0 ? String(format: "%.2fx", status.rtf) : "—")
                            .monospacedDigit()
                            .foregroundStyle(StudioTheme.textSecondary)
                    }
                    LabeledContent("Privacy") {
                        Label("100% On-Device", systemImage: "lock.shield.fill")
                            .font(.subheadline)
                            .foregroundStyle(StudioTheme.speaking)
                    }
                }
            }
            .scrollContentBackground(.hidden)
            .background(StudioTheme.canvas.ignoresSafeArea())
            .navigationTitle("Audio Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                        .fontWeight(.semibold)
                }
            }
        }
        .presentationDetents([.large])
        .presentationDragIndicator(.visible)
    }
}
