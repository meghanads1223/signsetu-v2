import { useRef, useState } from "react";
import { API_URL } from "../lib/hands";
import "../translator.css";

const SpeechRecognition =
  typeof window !== "undefined" ? window.SpeechRecognition || window.webkitSpeechRecognition : null;

export default function ReverseView() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [playIndex, setPlayIndex] = useState(-1);
  const [playing, setPlaying] = useState(false);
  const [listening, setListening] = useState(false);
  const [error, setError] = useState("");
  const recRef = useRef(null);

  const playable = (s) => s.available && s.video;

  const convert = async (input) => {
    const value = (input ?? text).trim();
    if (!value) return;
    setError("");
    setPlaying(false);
    setPlayIndex(-1);
    try {
      const res = await fetch(`${API_URL}/reverse`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: value }),
      });
      if (!res.ok) throw new Error("request failed");
      const data = await res.json();
      setResult(data);
      const first = data.signs.findIndex(playable);
      if (first >= 0) {
        setPlayIndex(first);
        setPlaying(true);
      }
    } catch (err) {
      console.error(err);
      setError("Could not reach the backend. Is it running?");
    }
  };

  const nextSign = () => {
    if (!result) return;
    const next = result.signs.findIndex((s, i) => i > playIndex && playable(s));
    if (next >= 0) {
      setPlayIndex(next);
    } else {
      setPlaying(false);
    }
  };

  const replay = () => {
    if (!result) return;
    const first = result.signs.findIndex(playable);
    if (first >= 0) {
      setPlayIndex(first);
      setPlaying(true);
    }
  };

  const startListening = () => {
    if (!SpeechRecognition) return;
    const rec = new SpeechRecognition();
    rec.lang = "en-IN";
    rec.interimResults = false;
    rec.maxAlternatives = 1;
    rec.onresult = (e) => {
      const heard = e.results[0][0].transcript;
      setText(heard);
      convert(heard);
    };
    rec.onerror = () => setListening(false);
    rec.onend = () => setListening(false);
    recRef.current = rec;
    setListening(true);
    rec.start();
  };

  const current = result && playIndex >= 0 ? result.signs[playIndex] : null;

  return (
    <div className="webcam-card">
      <p className="sentence-title">Speech or text to sign videos (Reverse module)</p>

      <div className="text-row">
        <input
          className="text-input"
          value={text}
          placeholder="Type a sentence, for example: Good morning, how are you?"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && convert()}
        />
        <button className="btn btn-primary" onClick={() => convert()}>
          Show signs
        </button>
        {SpeechRecognition && (
          <button className={`btn ${listening ? "btn-recording" : "btn-record"}`} onClick={startListening} disabled={listening}>
            {listening ? "Listening..." : "Speak"}
          </button>
        )}
      </div>
      {!SpeechRecognition && (
        <p className="hint-text">Speaking works in Google Chrome. You can still type a sentence.</p>
      )}

      {result && (
        <>
          <p className="sentence-title" style={{ marginTop: 16 }}>Signs in ISL order</p>
          <div className="chips">
            {result.signs.map((s, i) => (
              <span
                key={`${s.word}-${i}`}
                className={`chip ${!s.available ? "missing" : ""} ${playing && i === playIndex ? "active" : ""}`}
              >
                {s.label ?? s.word}
              </span>
            ))}
          </div>
          {result.notes.map((n) => (
            <p key={n} className="note-text">
              {n}
            </p>
          ))}

          {playing && current && (
            <div className="sign-player">
              <video
                key={playIndex}
                src={current.video}
                autoPlay
                muted
                playsInline
                onEnded={nextSign}
                onError={nextSign}
              />
              <div className="sign-caption">{current.label}</div>
            </div>
          )}

          <div className="webcam-actions">
            <button className="btn btn-secondary" onClick={replay} disabled={!result.signs.some(playable)}>
              Play again
            </button>
          </div>
        </>
      )}
      {error && <p className="error-text">{error}</p>}
    </div>
  );
}
