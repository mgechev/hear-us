import SwiftUI

@main
struct HearUsApp: App {
    @State private var store = HearUsStore()

    var body: some Scene {
        WindowGroup {
            RootTabView()
                .environment(store)
                .preferredColorScheme(.dark)
                .tint(StudioTheme.accent)
                .onAppear {
                    store.start()
                }
        }
    }
}

private struct RootTabView: View {
    @State private var selectedTab: Tab = .listen

    enum Tab: Hashable {
        case listen
        case voices
    }

    var body: some View {
        TabView(selection: $selectedTab) {
            ListenView(onSwitchToVoices: { selectedTab = .voices })
                .tabItem {
                    Label("Listen", systemImage: "headphones")
                }
                .tag(Tab.listen)

            VoicesView()
                .tabItem {
                    Label("Voices", systemImage: "person.2.wave.2")
                }
                .tag(Tab.voices)
        }
        .tint(StudioTheme.accent)
    }
}
