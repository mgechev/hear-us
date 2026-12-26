import SwiftUI

struct SaveGuestSheet: View {
    @Environment(HearUsStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    let guest: RoomVoice

    @State private var name: String = ""
    @State private var isSelf: Bool = false
    @State private var saving: Bool = false

    private var canSave: Bool {
        !saving && !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("Person's name", text: $name)
                        .textContentType(.givenName)
                    Toggle("This is my own voice", isOn: $isSelf)
                        .tint(StudioTheme.accent)
                } header: {
                    Text("Save \(guest.name)")
                } footer: {
                    Text("Uses \(Int(max(1, guest.speechSec).rounded()))s of captured speech to recognize this voice automatically.")
                }
            }
            .scrollContentBackground(.hidden)
            .background(StudioTheme.canvas.ignoresSafeArea())
            .navigationTitle("Save Voice")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button(saving ? "Saving…" : "Save") {
                        Task {
                            saving = true
                            let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
                            let ok = await store.saveGuest(guestId: guest.id, name: trimmed, isSelf: isSelf)
                            saving = false
                            if ok { dismiss() }
                        }
                    }
                    .fontWeight(.semibold)
                    .disabled(!canSave)
                }
            }
        }
        .presentationDetents([.medium])
        .presentationDragIndicator(.visible)
    }
}
