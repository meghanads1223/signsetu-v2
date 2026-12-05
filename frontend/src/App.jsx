import { useCallback, useEffect, useState } from "react";
import WebcamView from "./components/WebcamView";
import SentenceBuilder from "./components/SentenceBuilder";
import ReverseView from "./components/ReverseView";
import CollectView from "./components/CollectView";

function App() {
  const [status, setStatus] = useState("checking...");
  const [tab, setTab] = useState("recognize");
  const [signs, setSigns] = useState([]);   // signs recognized so far, used by the Translator

  const addSign = useCallback((label) => setSigns((prev) => [...prev.slice(-19), label]), []);
  const undoSign = useCallback(() => setSigns((prev) => prev.slice(0, -1)), []);
  const clearSigns = useCallback(() => setSigns([]), []);

  useEffect(() => {
    fetch("http://127.0.0.1:8000/health")
      .then((res) => res.json())
      .then((data) => setStatus(data.status))
      .catch(() => setStatus("not reachable"));
  }, []);

  return (
    <div className="app">
      <header className="app-header">
        <h1>SignSetu</h1>
        <span className={`status-pill ${status === "ok" ? "ok" : "bad"}`}>Backend: {status}</span>
      </header>

      <nav className="tabs">
        <button className={`tab ${tab === "recognize" ? "active" : ""}`} onClick={() => setTab("recognize")}>
          Recognize
        </button>
        <button className={`tab ${tab === "reverse" ? "active" : ""}`} onClick={() => setTab("reverse")}>
          Speech to sign
        </button>
        <button className={`tab ${tab === "collect" ? "active" : ""}`} onClick={() => setTab("collect")}>
          Collect data
        </button>
      </nav>

      <main>
        {tab === "recognize" && (
          <>
            <WebcamView onSign={addSign} />
            <SentenceBuilder signs={signs} onAdd={addSign} onUndo={undoSign} onClear={clearSigns} />
          </>
        )}
        {tab === "reverse" && <ReverseView />}
        {tab === "collect" && <CollectView />}
      </main>
    </div>
  );
}

export default App;
