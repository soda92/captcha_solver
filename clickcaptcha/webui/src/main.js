import "./app.css";
import App from "./App.svelte";

try {
  const stored = localStorage.getItem("captcha.labeler.theme");
  document.documentElement.dataset.theme = stored === "light" ? "light" : "dark";
} catch (_) {
  document.documentElement.dataset.theme = "dark";
}

const app = new App({ target: document.getElementById("app") });
export default app;
