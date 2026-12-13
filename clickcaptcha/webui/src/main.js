import "./app.css";
import App from "./App.svelte";

try {
  const stored = localStorage.getItem("captcha.labeler.theme") || "dark";
  const light =
    stored === "light" ||
    (stored === "auto" &&
      window.matchMedia("(prefers-color-scheme: light)").matches);
  document.documentElement.dataset.theme = light ? "light" : "dark";
} catch (_) {
  document.documentElement.dataset.theme = "dark";
}

const app = new App({ target: document.getElementById("app") });
export default app;
