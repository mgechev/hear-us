import "./styles/theme.css";
import "./styles/app.css";
import { render } from "@solidjs/web";
import { App } from "./App";

const ua = navigator.userAgent || "";
const isIOS = /iPhone|iPad|iPod/i.test(ua) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
document.documentElement.dataset.platform = isIOS ? "ios" : "desktop";

const root = document.getElementById("app");
if (!root) {
  throw new Error("Missing #app mount node");
}

render(() => <App />, root);
