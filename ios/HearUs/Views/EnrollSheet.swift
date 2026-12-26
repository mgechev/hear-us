import SwiftUI

struct EnrollSheet: View {
    @Environment(HearUsStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    let renewTarget: VoiceProfile?
    var defaultIsSelf: Bool = false
    var isOnboarding: Bool = false

    @State private var name: String = ""
    @State private var isSelf: Bool = false
    @State private var appendMode: Bool = true
    @State private var saving: Bool = false

    private var enrollment: EnrollmentStatus { store.status.enrollment }
    private let targetSec: Float = 12.0
    private let minSec: Float = 4.0

    private var progress: Double {
        min(1.0, Double(enrollment.speechSec / targetSec))
    }

    private var canSave: Bool {
        !saving
            && (renewTarget != nil || !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            && enrollment.speechSec >= 0.5
    }

    private var helperHeadline: String {
        if enrollment.noisyRoom {
            return "Noisy room — hold iPhone closer"
        }
        if enrollment.speechSec >= minSec {
            return defaultIsSelf
                ? "Voice captured — tap Save to cancel your voice"
                : "Great sample — keep speaking or save"
        }
        return defaultIsSelf
            ? "Say a few words so HearUs mutes you"
            : "Listening… speak naturally"
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 20) {
                    meterCard

                    if renewTarget == nil {
                        newVoiceFields
                    } else {
                        renewModePicker
                    }
                }
                .padding(16)
            }
            .background(StudioTheme.canvas.ignoresSafeArea())
            .navigationTitle(
                renewTarget.map { "Renew \($0.name)" }
                    ?? (defaultIsSelf ? "Your Voice" : "New Voice")
            )
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(isOnboarding ? "Skip" : "Cancel") {
                        store.cancelEnrollment()
                        dismiss()
                    }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button(saving ? "Saving…" : "Save") {
                        Task { await saveProfile() }
                    }
                    .fontWeight(.semibold)
                    .disabled(!canSave)
                }
            }
            .onAppear {
                name = renewTarget?.name ?? (defaultIsSelf ? "Me" : "")
                isSelf = renewTarget?.isSelf ?? defaultIsSelf
                appendMode = true
                store.beginEnrollment(targetProfileId: renewTarget?.id)
            }
            .onDisappear {
                if store.status.enrollment.active {
                    store.cancelEnrollment()
                }
            }
        }
        .presentationDetents([.medium, .large])
        .presentationDragIndicator(.visible)
        .interactiveDismissDisabled(saving)
    }

    private var meterCard: some View {
        VStack(spacing: 20) {
            HStack(spacing: 18) {
                ZStack {
                    Circle()
                        .stroke(Color.white.opacity(0.10), lineWidth: 6.5)
                        .frame(width: 78, height: 78)

                    Circle()
                        .trim(from: 0, to: progress)
                        .stroke(
                            enrollment.speechSec >= minSec ? StudioTheme.speaking : StudioTheme.accent,
                            style: StrokeStyle(lineWidth: 6.5, lineCap: .round)
                        )
                        .rotationEffect(.degrees(-90))
                        .frame(width: 78, height: 78)
                        .animation(.easeOut(duration: 0.12), value: progress)

                    Text(String(format: "%.1fs", enrollment.speechSec))
                        .font(.system(.callout, design: .monospaced, weight: .semibold))
                        .foregroundStyle(StudioTheme.textPrimary)
                }

                VStack(alignment: .leading, spacing: 5) {
                    Text(helperHeadline)
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(StudioTheme.textPrimary)

                    Text("Min 4s · Target 10–15s · SNR \(Int(enrollment.snrDb.rounded())) dB")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(StudioTheme.textSecondary)
                }
                Spacer(minLength: 0)
            }

            HStack(alignment: .center, spacing: 4) {
                let bars = enrollment.waveform.isEmpty ? Array(repeating: Float(0.08), count: 24) : enrollment.waveform
                ForEach(Array(bars.enumerated()), id: \.offset) { _, bar in
                    Capsule(style: .continuous)
                        .fill(
                            enrollment.speechSec >= minSec
                                ? StudioTheme.speaking
                                : StudioTheme.accent
                        )
                        .frame(maxWidth: .infinity)
                        .frame(height: max(6, CGFloat(bar) * 44))
                        .animation(.easeOut(duration: 0.08), value: bar)
                }
            }
            .frame(height: 48)
            .padding(.horizontal, 4)
        }
        .padding(18)
        .background(
            RoundedRectangle(cornerRadius: 20, style: .continuous)
                .fill(StudioTheme.well)
                .overlay(
                    RoundedRectangle(cornerRadius: 20, style: .continuous)
                        .strokeBorder(StudioTheme.hairline, lineWidth: 0.75)
                )
        )
    }

    private var newVoiceFields: some View {
        VStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 6) {
                Text("PERSON'S NAME")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(StudioTheme.textMuted)
                    .padding(.horizontal, 4)

                TextField("e.g. Mom, Dad, Minko", text: $name)
                    .textContentType(.givenName)
                    .autocorrectionDisabled()
                    .padding(14)
                    .background(
                        RoundedRectangle(cornerRadius: 14, style: .continuous)
                            .fill(StudioTheme.card)
                            .overlay(
                                RoundedRectangle(cornerRadius: 14, style: .continuous)
                                    .strokeBorder(StudioTheme.hairline, lineWidth: 0.75)
                            )
                    )
            }

            Toggle("This is my own voice", isOn: $isSelf)
                .tint(StudioTheme.accent)
                .padding(14)
                .background(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .fill(StudioTheme.card)
                        .overlay(
                            RoundedRectangle(cornerRadius: 14, style: .continuous)
                                .strokeBorder(StudioTheme.hairline, lineWidth: 0.75)
                        )
                )
        }
    }

    private var renewModePicker: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("UPDATE MODE")
                .font(.caption.weight(.semibold))
                .foregroundStyle(StudioTheme.textMuted)
                .padding(.horizontal, 4)

            Picker("Update Mode", selection: $appendMode) {
                Text("Add Samples").tag(true)
                Text("Re-Record").tag(false)
            }
            .pickerStyle(.segmented)
        }
    }

    private func saveProfile() async {
        guard canSave else { return }
        saving = true
        let finalName = renewTarget?.name ?? name.trimmingCharacters(in: .whitespacesAndNewlines)
        let ok = await store.finishEnrollment(name: finalName, isSelf: isSelf, append: appendMode)
        saving = false
        if ok {
            dismiss()
        }
    }
}
