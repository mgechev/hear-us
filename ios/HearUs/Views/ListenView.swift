import SwiftUI

struct ListenView: View {
    @Environment(HearUsStore.self) private var store
    var onSwitchToVoices: () -> Void

    @State private var showSettings = false
    @State private var guestToSave: RoomVoice?
    @State private var hapticCount = 0

    private var status: EngineStatus { store.status }

    private var hasGuests: Bool {
        status.roomVoices.contains { $0.isGuest }
    }

    private var focusSummary: String {
        if !status.listening {
            return "Audio passthrough paused"
        }
        if status.allVoicesMode {
            return "Enhancing all nearby voices"
        }
        let names = status.roomVoices.filter(\.selected).map(\.name)
        if names.isEmpty {
            return "Focused voice mode"
        }
        return "Focused on \(names.joined(separator: ", "))"
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 20) {
                    heroCard

                    if status.route.feedbackDetected {
                        feedbackBanner
                    }

                    roomVoicesSection

                    tuningSection
                }
                .padding(.horizontal, 16)
                .padding(.top, 8)
                .padding(.bottom, 28)
            }
            .background(StudioTheme.canvas.ignoresSafeArea())
            .navigationTitle("HearUs")
            .navigationBarTitleDisplayMode(.large)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    HStack(spacing: 12) {
                        AudioRoutePicker()
                            .frame(width: 30, height: 30)
                            .accessibilityLabel("Choose audio output")

                        Button {
                            showSettings = true
                        } label: {
                            Image(systemName: "gearshape")
                                .font(.system(size: 17, weight: .medium))
                                .foregroundStyle(StudioTheme.textPrimary)
                        }
                        .accessibilityLabel("Audio settings")
                    }
                }
            }
            .sheet(isPresented: $showSettings) {
                SettingsSheet()
            }
            .sheet(item: $guestToSave) { guest in
                SaveGuestSheet(guest: guest)
            }
            .sensoryFeedback(.impact(weight: .light), trigger: hapticCount)
        }
    }

    // MARK: - Hero Listening Card

    private var heroCard: some View {
        VStack(spacing: 16) {
            HStack(spacing: 16) {
                Button {
                    hapticCount += 1
                    store.toggleListening()
                } label: {
                    ZStack {
                        if status.listening {
                            Circle()
                                .fill(StudioTheme.accent.opacity(0.14 + Double(status.inputLevel) * 0.16))
                                .frame(width: 66, height: 66)
                                .animation(.easeOut(duration: 0.12), value: status.inputLevel)
                        }
                        Circle()
                            .fill(
                                status.listening
                                    ? LinearGradient(
                                        colors: [StudioTheme.accent, StudioTheme.accentDeep],
                                        startPoint: .topLeading,
                                        endPoint: .bottomTrailing
                                    )
                                    : LinearGradient(
                                        colors: [Color.white.opacity(0.14), Color.white.opacity(0.08)],
                                        startPoint: .topLeading,
                                        endPoint: .bottomTrailing
                                    )
                            )
                            .frame(width: 54, height: 54)
                            .shadow(
                                color: status.listening ? StudioTheme.accent.opacity(0.32) : .clear,
                                radius: 12,
                                y: 4
                            )
                        Image(systemName: status.listening ? "pause.fill" : "play.fill")
                            .font(.system(size: 20, weight: .bold))
                            .foregroundStyle(status.listening ? StudioTheme.canvas : StudioTheme.textPrimary)
                            .offset(x: status.listening ? 0 : 1.5)
                    }
                }
                .buttonStyle(.plain)
                .accessibilityLabel(status.listening ? "Pause listening" : "Resume listening")

                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 8) {
                        Text(status.listening ? "Listening" : "Paused")
                            .font(.system(.title3, design: .rounded, weight: .semibold))
                            .foregroundStyle(StudioTheme.textPrimary)

                        if status.listening {
                            Circle()
                                .fill(StudioTheme.speaking)
                                .frame(width: 7, height: 7)
                        }
                    }

                    Text(focusSummary)
                        .font(.subheadline)
                        .foregroundStyle(StudioTheme.textSecondary)
                        .lineLimit(1)
                }

                Spacer(minLength: 8)

                LiveLevelBars(
                    level: status.inputLevel,
                    active: status.listening,
                    color: StudioTheme.accent,
                    barCount: 5,
                    maxHeight: 26
                )
            }

            Divider()
                .overlay(StudioTheme.hairline)

            HStack(spacing: 8) {
                Image(systemName: status.route.headphonesConnected ? "airpodspro" : "speaker.wave.2")
                    .font(.footnote.weight(.semibold))
                    .foregroundStyle(
                        status.route.headphonesConnected ? StudioTheme.accent : StudioTheme.warning
                    )

                Text("\(status.route.inputName)  →  \(status.route.outputName)")
                    .font(.footnote.weight(.medium))
                    .foregroundStyle(StudioTheme.textSecondary)
                    .lineLimit(1)

                Spacer()

                if status.modelLoaded && status.latencyMs > 0 {
                    Text("\(Int(status.latencyMs.rounded())) ms")
                        .font(.caption.monospacedDigit().weight(.medium))
                        .foregroundStyle(StudioTheme.textMuted)
                }
            }
        }
        .padding(18)
        .background(
            RoundedRectangle(cornerRadius: 22, style: .continuous)
                .fill(StudioTheme.card)
                .overlay(
                    RoundedRectangle(cornerRadius: 22, style: .continuous)
                        .strokeBorder(StudioTheme.hairline, lineWidth: 0.75)
                )
        )
    }

    private var feedbackBanner: some View {
        HStack(spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(StudioTheme.warning)
            Text("Audio feedback detected — connect headphones to resume output.")
                .font(.footnote.weight(.medium))
                .foregroundStyle(StudioTheme.textPrimary)
            Spacer()
        }
        .padding(14)
        .background(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .fill(StudioTheme.warning.opacity(0.14))
                .overlay(
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .strokeBorder(StudioTheme.warning.opacity(0.35), lineWidth: 0.75)
                )
        )
    }

    // MARK: - In the Room Voices

    private var roomVoicesSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("IN THE ROOM")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(StudioTheme.textMuted)
                    .tracking(0.6)

                Spacer()

                if hasGuests {
                    Button("Clear Guests") {
                        hapticCount += 1
                        store.clearGuests()
                    }
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(StudioTheme.textSecondary)
                }
            }
            .padding(.horizontal, 4)

            let columns = [
                GridItem(.flexible(), spacing: 12),
                GridItem(.flexible(), spacing: 12),
            ]

            LazyVGrid(columns: columns, spacing: 12) {
                allVoicesCard

                ForEach(status.roomVoices) { voice in
                    roomVoiceCard(voice)
                }
            }

            if status.roomVoices.isEmpty {
                Button {
                    onSwitchToVoices()
                } label: {
                    HStack(spacing: 10) {
                        Image(systemName: "person.badge.plus")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(StudioTheme.accent)
                        Text("Enroll a voice so HearUs locks onto them automatically")
                            .font(.footnote)
                            .foregroundStyle(StudioTheme.textSecondary)
                            .multilineTextAlignment(.leading)
                        Spacer()
                        Image(systemName: "chevron.right")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(StudioTheme.textMuted)
                    }
                    .padding(14)
                    .background(
                        RoundedRectangle(cornerRadius: 16, style: .continuous)
                            .fill(StudioTheme.card.opacity(0.7))
                            .overlay(
                                RoundedRectangle(cornerRadius: 16, style: .continuous)
                                    .strokeBorder(StudioTheme.hairline, lineWidth: 0.75)
                            )
                    )
                }
                .buttonStyle(.plain)
            }
        }
    }

    private var allVoicesCard: some View {
        let selected = status.allVoicesMode
        return Button {
            hapticCount += 1
            store.selectAllVoices()
        } label: {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    ZStack {
                        Circle()
                            .fill(selected ? StudioTheme.accent.opacity(0.22) : Color.white.opacity(0.08))
                            .frame(width: 40, height: 40)
                        Image(systemName: "waveform")
                            .font(.system(size: 17, weight: .semibold))
                            .foregroundStyle(selected ? StudioTheme.accent : StudioTheme.textSecondary)
                    }
                    Spacer()
                    Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                        .font(.system(size: 20))
                        .foregroundStyle(selected ? StudioTheme.accent : StudioTheme.textMuted.opacity(0.45))
                }

                VStack(alignment: .leading, spacing: 2) {
                    Text("All Voices")
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(StudioTheme.textPrimary)
                    Text("Clean room speech")
                        .font(.caption)
                        .foregroundStyle(StudioTheme.textSecondary)
                        .lineLimit(1)
                }
            }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .fill(selected ? StudioTheme.cardSelected : StudioTheme.card)
                    .overlay(
                        RoundedRectangle(cornerRadius: 18, style: .continuous)
                            .strokeBorder(
                                selected ? StudioTheme.accent.opacity(0.65) : StudioTheme.hairline,
                                lineWidth: selected ? 1.25 : 0.75
                            )
                    )
            )
        }
        .buttonStyle(.plain)
    }

    private func roomVoiceCard(_ voice: RoomVoice) -> some View {
        let isSpeaking = voice.state == .speaking
        return VStack(alignment: .leading, spacing: 12) {
            HStack {
                VoiceAvatar(
                    name: voice.name,
                    hexColor: voice.avatarColor,
                    size: 40,
                    isSpeaking: isSpeaking,
                    isSelected: voice.selected
                )
                Spacer()
                if voice.isGuest {
                    Button("Save") {
                        guestToSave = voice
                    }
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(StudioTheme.accent)
                    .padding(.horizontal, 9)
                    .padding(.vertical, 4)
                    .background(Capsule().fill(StudioTheme.accent.opacity(0.16)))
                    .buttonStyle(.plain)
                } else {
                    Image(systemName: voice.selected ? "checkmark.circle.fill" : "circle")
                        .font(.system(size: 20))
                        .foregroundStyle(voice.selected ? StudioTheme.accent : StudioTheme.textMuted.opacity(0.45))
                }
            }

            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 5) {
                    Text(voice.name)
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(StudioTheme.textPrimary)
                        .lineLimit(1)
                    if voice.isSelf {
                        Text("You")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(StudioTheme.accent)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Capsule().fill(StudioTheme.accent.opacity(0.15)))
                    }
                }

                HStack(spacing: 6) {
                    if isSpeaking {
                        LiveLevelBars(
                            level: max(0.35, min(1.0, voice.energy * 6.0)),
                            active: true,
                            color: StudioTheme.speaking,
                            barCount: 3,
                            maxHeight: 11
                        )
                    }
                    Text(voice.state.label)
                        .font(.caption)
                        .foregroundStyle(isSpeaking ? StudioTheme.speaking : StudioTheme.textSecondary)
                }
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .fill(voice.selected ? StudioTheme.cardSelected : StudioTheme.card)
                .overlay(
                    RoundedRectangle(cornerRadius: 18, style: .continuous)
                        .strokeBorder(
                            voice.selected ? StudioTheme.accent.opacity(0.65) : StudioTheme.hairline,
                            lineWidth: voice.selected ? 1.25 : 0.75
                        )
                )
        )
        .contentShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
        .onTapGesture {
            hapticCount += 1
            store.toggleVoice(id: voice.id)
        }
    }

    // MARK: - Studio Audio Tuning

    private var tuningSection: some View {
        let strengthBinding = Binding<Float>(
            get: { status.settings.isolationStrength },
            set: { store.updateIsolationStrength($0) }
        )
        let trebleBinding = Binding<TrebleBoost>(
            get: { status.settings.trebleBoost },
            set: {
                hapticCount += 1
                store.updateTrebleBoost($0)
            }
        )
        let muteSelfBinding = Binding<Bool>(
            get: { status.settings.muteSelf },
            set: {
                hapticCount += 1
                store.updateMuteSelf($0)
            }
        )

        return VStack(alignment: .leading, spacing: 12) {
            Text("AUDIO TUNING")
                .font(.caption.weight(.semibold))
                .foregroundStyle(StudioTheme.textMuted)
                .tracking(0.6)
                .padding(.horizontal, 4)

            VStack(spacing: 0) {
                // Voice Isolation Slider
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Text("Voice Isolation")
                            .font(.subheadline.weight(.medium))
                            .foregroundStyle(StudioTheme.textPrimary)
                        Spacer()
                        Text("\(Int((status.settings.isolationStrength * 100).rounded()))%")
                            .font(.subheadline.monospacedDigit().weight(.semibold))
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
                .padding(16)

                Divider()
                    .overlay(StudioTheme.hairline)
                    .padding(.leading, 16)

                // Speech Clarity (Treble Boost)
                VStack(alignment: .leading, spacing: 10) {
                    Text("Speech Clarity")
                        .font(.subheadline.weight(.medium))
                        .foregroundStyle(StudioTheme.textPrimary)

                    Picker("Speech Clarity", selection: trebleBinding) {
                        ForEach(TrebleBoost.allCases) { mode in
                            Text(mode.label).tag(mode)
                        }
                    }
                    .pickerStyle(.segmented)
                }
                .padding(16)

                Divider()
                    .overlay(StudioTheme.hairline)
                    .padding(.leading, 16)

                // Mute My Voice
                Toggle(isOn: muteSelfBinding) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Mute My Own Voice")
                            .font(.subheadline.weight(.medium))
                            .foregroundStyle(StudioTheme.textPrimary)
                        Text("Reduces echo when you speak")
                            .font(.caption)
                            .foregroundStyle(StudioTheme.textSecondary)
                    }
                }
                .tint(StudioTheme.accent)
                .padding(16)
            }
            .background(
                RoundedRectangle(cornerRadius: 20, style: .continuous)
                    .fill(StudioTheme.card)
                    .overlay(
                        RoundedRectangle(cornerRadius: 20, style: .continuous)
                            .strokeBorder(StudioTheme.hairline, lineWidth: 0.75)
                    )
            )
        }
    }
}
