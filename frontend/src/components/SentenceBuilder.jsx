import { useEffect, useRef, useState } from "react";
import { API_URL } from "../lib/hands";
import "../translator.css";

function speak(text) {
  if (!("speechSynthesis" in window) || !text) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = "en-IN";
  window.speechSynthesis.speak(utterance);
}

export default function SentenceBuilder({ signs, onAdd, onUndo, onClear }) {
  const [result, setResult] = useState(null);
  const [vocab, setVocab] = useState([]);
  const [showButtons, setShowButtons] = useState(false);
  const [autoSpeak, setAutoSpeak] = useState(false);
  const autoRef = useRef(false);
  autoRef.current = autoSpeak;

  useEffect(() => {
    fetch(`${API_URL}/vocab`)
      .then((r) => r.json())
      .then((d) => setVocab(d.signs))
      .catch(() => {});
  }, []);

  // Every time the signs change, ask the backend for the English sentence
  useEffect(() => {
    if (!signs.length) {
      setResult(null);
      return undefined;
    }
    let cancelled = false;
    fetch(`${API_URL}/translate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ signs }),
    })
      .then((r) => r.json())
      .then((data) => {
        if (cancelled) return;
        setResult(data);
        if (autoRef.current && data.sentence) speak(data.sentence);
      })
      .catch(() => {
        if (!cancelled) setResult({ sentence: "", notes: ["Could not reach the backend."] });
      });
    return () => {
      cancelled = true;
    };
  }, [signs]);

  const sentence = result?.sentence ?? "";

  return (
    <div className="webcam-card sentence-card">
      <p className="sentence-title">Signs to sentence (Translator mode)</p>

      <div className="chips">
        {signs.length === 0 && <span className="hint-text">Signs recognized by the camera appear here, in the order you signed them.</span>}
        {signs.map((s, i) => (
          <span key={`${s}-${i}`} className="chip">
            {s}
          </span>
        ))}
      </div>

      <div className={`sentence-text ${sentence ? "" : "empty"}`}>
        {sentence || "The English sentence will appear here"}
      </div>
      {result?.notes?.map((n) => (
        <p key={n} className="note-text">
          {n}
        </p>
      ))}

      <div className="webcam-actions">
        <button className="btn btn-primary" onClick={() => speak(sentence)} disabled={!sentence}>
          Speak
        </button>
        <button className="btn btn-secondary" onClick={onUndo} disabled={!signs.length}>
          Undo last sign
        </button>
        <button className="btn btn-secondary" onClick={onClear} disabled={!signs.length}>
          Clear
        </button>
        <label className="small-check">
          <input type="checkbox" checked={autoSpeak} onChange={(e) => setAutoSpeak(e.target.checked)} />
          Speak automatically
        </label>
      </div>

      <p className="hint-text">
        <button className="btn btn-secondary" onClick={() => setShowButtons(!showButtons)}>
          {showButtons ? "Hide" : "Add a sign by hand (for testing without the camera)"}
        </button>
      </p>
      {showButtons && (
        <div className="chips">
          {vocab.map((v) => (
            <button key={v.label} className="chip chip-add" onClick={() => onAdd(v.label)}>
              {v.label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
