import SwiftUI

struct SettingsSheet: View {
    @Environment(HearUsStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    private var status: EngineStatus { store.status }

    var body: some View {
        let btMicBinding = Binding<Bool>(
            get: { status.settings.preferBluetoothMic },
            set: { store.updatePreferBluetoothMic($0) }
        )

        NavigationStack {
            Form {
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
        .presentationDetents([.medium, .large])
        .presentationDragIndicator(.visible)
    }
}
