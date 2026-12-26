import SwiftUI

struct VoicesView: View {
    @Environment(HearUsStore.self) private var store

    @State private var showEnrollSheet = false
    @State private var renewTarget: VoiceProfile?
    @State private var renameTarget: VoiceProfile?
    @State private var renameText = ""

    var body: some View {
        NavigationStack {
            Group {
                if store.voices.isEmpty {
                    emptyState
                } else {
                    voicesList
                }
            }
            .background(StudioTheme.canvas.ignoresSafeArea())
            .navigationTitle("Voices")
            .navigationBarTitleDisplayMode(.large)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        renewTarget = nil
                        showEnrollSheet = true
                    } label: {
                        Image(systemName: "plus")
                            .font(.system(size: 17, weight: .semibold))
                    }
                    .accessibilityLabel("Add new voice")
                }
            }
            .sheet(isPresented: $showEnrollSheet) {
                EnrollSheet(renewTarget: renewTarget)
            }
            .alert("Rename Voice", isPresented: Binding(
                get: { renameTarget != nil },
                set: { if !$0 { renameTarget = nil } }
            )) {
                TextField("Name", text: $renameText)
                Button("Cancel", role: .cancel) { renameTarget = nil }
                Button("Save") {
                    if let target = renameTarget {
                        let trimmed = renameText.trimmingCharacters(in: .whitespacesAndNewlines)
                        if !trimmed.isEmpty {
                            Task { await store.renameVoice(id: target.id, name: trimmed) }
                        }
                    }
                    renameTarget = nil
                }
            }
            .onAppear {
                store.refreshImmediate()
            }
        }
    }

    private var emptyState: some View {
        VStack(spacing: 20) {
            Spacer()
            ContentUnavailableView {
                Label("No Saved Voices", systemImage: "waveform.badge.mic")
                    .foregroundStyle(StudioTheme.textPrimary)
            } description: {
                Text("Enroll family or friends in 10 seconds so HearUs recognizes and locks onto them instantly.")
                    .foregroundStyle(StudioTheme.textSecondary)
            } actions: {
                Button {
                    renewTarget = nil
                    showEnrollSheet = true
                } label: {
                    Label("Add a Voice", systemImage: "plus")
                        .font(.headline)
                        .foregroundStyle(StudioTheme.canvas)
                        .padding(.horizontal, 22)
                        .padding(.vertical, 12)
                        .background(Capsule().fill(StudioTheme.accent))
                }
                .buttonStyle(.plain)
            }
            Spacer()
        }
    }

    private var voicesList: some View {
        List {
            Section {
                ForEach(store.voices) { voice in
                    voiceRow(voice)
                        .listRowBackground(StudioTheme.card)
                        .swipeActions(edge: .trailing, allowsFullSwipe: false) {
                            Button(role: .destructive) {
                                Task { await store.deleteVoice(id: voice.id) }
                            } label: {
                                Label("Delete", systemImage: "trash")
                            }

                            Button {
                                renewTarget = voice
                                showEnrollSheet = true
                            } label: {
                                Label("Renew", systemImage: "mic.badge.plus")
                            }
                            .tint(StudioTheme.accentDeep)
                        }
                }
            } header: {
                Text("Saved Voicebook")
                    .foregroundStyle(StudioTheme.textMuted)
            } footer: {
                Text("All voiceprints stay strictly on your iPhone. Swipe left to renew or delete.")
                    .foregroundStyle(StudioTheme.textMuted)
            }
        }
        .scrollContentBackground(.hidden)
        .listStyle(.insetGrouped)
    }

    private func voiceRow(_ voice: VoiceProfile) -> some View {
        HStack(spacing: 14) {
            VoiceAvatar(name: voice.name, hexColor: voice.avatarColor, size: 44)

            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(voice.name)
                        .font(.body.weight(.semibold))
                        .foregroundStyle(StudioTheme.textPrimary)
                    if voice.isSelf {
                        Text("My Voice")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(StudioTheme.accent)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2)
                            .background(Capsule().fill(StudioTheme.accent.opacity(0.16)))
                    }
                }

                Text("\(Int(voice.enrolledSpeechSec.rounded()))s speech · \(Int((voice.qualityScore * 100).rounded()))% clarity")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(StudioTheme.textSecondary)
            }

            Spacer()

            Button {
                store.playPreview(id: voice.id)
            } label: {
                Image(systemName: "play.circle.fill")
                    .font(.system(size: 28))
                    .foregroundStyle(StudioTheme.accent)
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Play preview of \(voice.name)")

            Menu {
                Button {
                    renewTarget = voice
                    showEnrollSheet = true
                } label: {
                    Label("Renew Voice Sample", systemImage: "mic.badge.plus")
                }

                Button {
                    renameText = voice.name
                    renameTarget = voice
                } label: {
                    Label("Rename", systemImage: "pencil")
                }

                Button {
                    Task { await store.setSelfVoice(id: voice.id, isSelf: !voice.isSelf) }
                } label: {
                    Label(
                        voice.isSelf ? "Unmark as My Voice" : "Mark as My Voice",
                        systemImage: voice.isSelf ? "person.slash" : "person.crop.circle.badge.checkmark"
                    )
                }

                Divider()

                Button(role: .destructive) {
                    Task { await store.deleteVoice(id: voice.id) }
                } label: {
                    Label("Delete Voice", systemImage: "trash")
                }
            } label: {
                Image(systemName: "ellipsis.circle")
                    .font(.system(size: 21))
                    .foregroundStyle(StudioTheme.textSecondary)
            }
        }
        .padding(.vertical, 4)
    }
}
