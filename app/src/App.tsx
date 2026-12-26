import { Show, createEffect, createSignal } from "solid-js";
import { SettingsDialog } from "./components/Dialogs";
import { HeadphonesIcon, SettingsIcon, UsersIcon } from "./components/Icons";
import { ListenScreen } from "./screens/ListenScreen";
import { VoicesScreen } from "./screens/VoicesScreen";
import {
  activeTab,
  announcement,
  cleanupStore,
  initStore,
  setActiveTab,
  setPreferBluetoothMic,
  status,
} from "./state/store";

export function App() {
  const [settingsOpen, setSettingsOpen] = createSignal(false);

  createEffect(
    () => true,
    () => {
      void initStore();
      return () => cleanupStore();
    },
  );

  return (
    <div class="app-shell">
      <a href="#main-content" class="visually-hidden">
        Skip to main content
      </a>

      <header class="ios-navbar">
        <h1 class="ios-large-title">{activeTab() === "listen" ? "HearUs" : "Voices"}</h1>
        <button
          type="button"
          class="ios-nav-btn"
          aria-label="Audio settings"
          onClick={() => setSettingsOpen(true)}
        >
          <SettingsIcon />
        </button>
      </header>

      <main id="main-content" tabindex="-1">
        <Show when={activeTab() === "listen"} fallback={<VoicesScreen />}>
          <ListenScreen />
        </Show>
      </main>

      <SettingsDialog
        open={settingsOpen()}
        status={status()}
        onToggleBluetoothMic={async (enabled) => setPreferBluetoothMic(enabled)}
        onClose={() => setSettingsOpen(false)}
      />

      <nav class="ios-tabbar" aria-label="Primary">
        <div class="ios-tabbar-inner">
          <button
            type="button"
            class="ios-tab-item"
            aria-current={activeTab() === "listen" ? "page" : undefined}
            onClick={() => setActiveTab("listen")}
          >
            <HeadphonesIcon />
            <span class="ios-tab-label">Listen</span>
          </button>
          <button
            type="button"
            class="ios-tab-item"
            aria-current={activeTab() === "voices" ? "page" : undefined}
            onClick={() => setActiveTab("voices")}
          >
            <UsersIcon />
            <span class="ios-tab-label">Voices</span>
          </button>
        </div>
      </nav>

      <div class="visually-hidden" aria-live="polite" aria-atomic="true">
        {announcement()}
      </div>
    </div>
  );
}
