import { useEffect, useRef, useState } from "react";
import { API_URL, drawSkeleton, hasHand, loadTrackers, poseToRef, resultToFrame } from "../lib/hands";

const MAX_SEGMENT_FRAMES = 90;  // about 3 seconds of one sign
const PREDICT_EVERY_MS = 400;   // live guess rate
const MIN_HAND_FRAMES = 12;     // hand frames needed before the first guess
const END_AFTER_MISSING = 12;   // frames without a hand that end a sign (about 0.4 s)
const MIN_CONFIDENCE = 0.4;     // below this the red label only says "Hand detected"
const HOLD_FINAL_MS = 3000;     // how long the final answer stays on screen
const SENTENCE_MIN_CONFIDENCE = 0.5;  // final signs above this are added to the sentence

async function requestPrediction(items) {
  const res = await fetch(`${API_URL}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      frames: items.map((i) => i.hand),
      pose: items.map((i) => i.pose),
    }),
  });
  if (!res.ok) throw new Error("Prediction request failed");
  return res.json();
}

export default function WebcamView({ onSign }) {
  const onSignRef = useRef(onSign);
  onSignRef.current = onSign;
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const trackersRef = useRef(null);
  const rafRef = useRef(null);
  const timerRef = useRef(null);
  const lastTimeRef = useRef(-1);
  const segRef = useRef({ active: false, items: [], missing: 0 });
  const predRef = useRef(null);
  const inFlightRef = useRef(false);
  const genRef = useRef(0);

  const [running, setRunning] = useState(false);
  const [trackerReady, setTrackerReady] = useState(false);
  const [handsCount, setHandsCount] = useState(0);
  const [live, setLive] = useState(null);
  const [lastSign, setLastSign] = useState(null);
  const [error, setError] = useState("");

  // Load the hand tracker and the body tracker once
  useEffect(() => {
    let cancelled = false;

    loadTrackers()
      .then((t) => {
        if (cancelled) {
          t.hands.close();
          t.pose.close();
          return;
        }
        trackersRef.current = t;
        setTrackerReady(true);
      })
      .catch((err) => {
        console.error(err);
        if (!cancelled) setError("Could not load the trackers. Please check the setup files.");
      });

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafRef.current);
      clearInterval(timerRef.current);
      if (trackersRef.current) {
        trackersRef.current.hands.close();
        trackersRef.current.pose.close();
        trackersRef.current = null;
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  // The hand left the frame: make one final guess for the whole sign
  const finalizeSegment = async () => {
    const seg = segRef.current;
    segRef.current = { active: false, items: [], missing: 0 };
    const items = seg.items.slice(0, Math.max(seg.items.length - seg.missing, 0));
    const gen = ++genRef.current;
    setLive(null);
    predRef.current = null;
    if (items.filter((i) => hasHand(i.hand)).length < MIN_HAND_FRAMES) return;
    try {
      const data = await requestPrediction(items);
      if (gen !== genRef.current || !data.label) return;
      setLastSign(data);
      if (data.confidence >= SENTENCE_MIN_CONFIDENCE && onSignRef.current) onSignRef.current(data.label);
      predRef.current =
        data.confidence >= MIN_CONFIDENCE
          ? { ...data, at: performance.now(), ttl: HOLD_FINAL_MS }
          : null;
    } catch (err) {
      console.error(err);
    }
  };

  // Every video frame: detect hands and body, draw, and collect the sign so far
  const detectLoop = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const trackers = trackersRef.current;

    if (video && canvas && trackers && video.readyState >= 2) {
      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
      }
      if (video.currentTime !== lastTimeRef.current) {
        lastTimeRef.current = video.currentTime;
        const now = performance.now();
        const handRes = trackers.hands.detectForVideo(video, now);
        const poseRes = trackers.pose.detectForVideo(video, now);
        const item = { hand: resultToFrame(handRes), pose: poseToRef(poseRes) };
        const seg = segRef.current;

        if (hasHand(item.hand)) {
          if (!seg.active) {
            seg.active = true;
            seg.items = [];
          }
          seg.missing = 0;
          seg.items.push(item);
        } else if (seg.active) {
          seg.missing += 1;
          seg.items.push(item);
          if (seg.missing >= END_AFTER_MISSING) finalizeSegment();
        }
        if (seg.items.length > MAX_SEGMENT_FRAMES) seg.items.shift();

        const pred = predRef.current;
        const showPred = pred && now - pred.at < pred.ttl;
        const lines = showPred
          ? [`Confidence: ${(pred.confidence * 100).toFixed(1)}%`, `Prediction: ${pred.label}`]
          : ["Hand detected"];
        drawSkeleton(canvas.getContext("2d"), handRes.landmarks, canvas.width, canvas.height, lines, item.pose);
        setHandsCount(handRes.landmarks.length);
      }
    }
    rafRef.current = requestAnimationFrame(detectLoop);
  };

  // Every 0.4 s while a sign is in progress: guess from everything collected so far
  const predictTick = async () => {
    const seg = segRef.current;
    if (!seg.active || inFlightRef.current) return;
    const items = seg.items.slice(0, Math.max(seg.items.length - seg.missing, 0));
    if (items.filter((i) => hasHand(i.hand)).length < MIN_HAND_FRAMES) return;

    inFlightRef.current = true;
    const gen = genRef.current;
    try {
      const data = await requestPrediction(items);
      if (gen !== genRef.current) return;
      if (data.label) {
        setLive(data);
        predRef.current =
          data.confidence >= MIN_CONFIDENCE
            ? { ...data, at: performance.now(), ttl: 1200 }
            : null;
      }
    } catch (err) {
      console.error(err);
    } finally {
      inFlightRef.current = false;
    }
  };

  const stopCamera = () => {
    cancelAnimationFrame(rafRef.current);
    clearInterval(timerRef.current);
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) videoRef.current.srcObject = null;
    const canvas = canvasRef.current;
    if (canvas) canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
    segRef.current = { active: false, items: [], missing: 0 };
    predRef.current = null;
    genRef.current += 1;
    setLive(null);
    setLastSign(null);
    setHandsCount(0);
    setRunning(false);
  };

  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 960, height: 540, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      videoRef.current.srcObject = stream;
      await videoRef.current.play();
      setRunning(true);
      setError("");
      lastTimeRef.current = -1;
      segRef.current = { active: false, items: [], missing: 0 };
      rafRef.current = requestAnimationFrame(detectLoop);
      timerRef.current = setInterval(predictTick, PREDICT_EVERY_MS);
    } catch (err) {
      setError("Could not access the camera. Please allow camera permission and try again.");
    }
  };

  return (
    <div className="webcam-card">
      <div className="video-frame">
        <video ref={videoRef} className="video" playsInline muted />
        <canvas ref={canvasRef} className="overlay" />
        {!running && <div className="video-placeholder">Camera is off</div>}
      </div>

      <div className="webcam-actions">
        {!running ? (
          <button className="btn btn-primary" onClick={startCamera} disabled={!trackerReady}>
            {trackerReady ? "Start camera" : "Loading trackers..."}
          </button>
        ) : (
          <button className="btn btn-danger" onClick={stopCamera}>
            Stop camera
          </button>
        )}
      </div>

      {running && (
        <p className="hand-status">
          Hands detected: {handsCount}
          {live &&
            `  |  Live guess: ${live.top3
              .map((t) => `${t.label} ${(t.confidence * 100).toFixed(0)}%`)
              .join(", ")}`}
        </p>
      )}

      {lastSign && (
        <div className="result-card">
          <div className="result-main">
            Last sign: {lastSign.label} <span>{(lastSign.confidence * 100).toFixed(0)}%</span>
          </div>
          <div className="result-top3">
            {lastSign.top3.map((t, i) => (
              <span key={t.label}>
                {i + 1}. {t.label} {(t.confidence * 100).toFixed(0)}%
              </span>
            ))}
          </div>
        </div>
      )}
      {error && <p className="error-text">{error}</p>}
    </div>
  );
}
