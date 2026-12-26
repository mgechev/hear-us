import { Show, createEffect } from "solid-js";
import { HeadphonesIcon, UsersIcon } from "./components/Icons";
import { ListenScreen } from "./screens/ListenScreen";
import { VoicesScreen } from "./screens/VoicesScreen";
import { activeTab, announcement, cleanupStore, initStore, setActiveTab } from "./state/store";

export function App() {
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

      <header class="top-header">
        <div class="brand-group">
          <h1 class="brand-title">HearUs</h1>
          <span class="brand-sub">{activeTab() === "listen" ? "Live Focus" : "Voicebook"}</span>
        </div>
      </header>

      <main id="main-content" tabindex="-1">
        <Show when={activeTab() === "listen"} fallback={<VoicesScreen />}>
          <ListenScreen />
        </Show>
      </main>

      <nav class="bottom-nav" aria-label="Primary">
        <div class="bottom-nav-inner">
          <button
            type="button"
            class="nav-tab"
            aria-current={activeTab() === "listen" ? "page" : undefined}
            onClick={() => setActiveTab("listen")}
          >
            <HeadphonesIcon />
            <span>Listen</span>
          </button>
          <button
            type="button"
            class="nav-tab"
            aria-current={activeTab() === "voices" ? "page" : undefined}
            onClick={() => setActiveTab("voices")}
          >
            <UsersIcon />
            <span>Voices</span>
          </button>
        </div>
      </nav>

      <div class="visually-hidden" aria-live="polite" aria-atomic="true">
        {announcement()}
      </div>
    </div>
  );
}
