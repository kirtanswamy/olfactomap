import { useCallback, useEffect, useMemo, useState } from "react";
import { Activity, AlertCircle, ArrowUpRight, Beaker, CheckCircle2, CircleHelp, FlaskConical, LoaderCircle, Network, Search, ShieldCheck, Sparkles } from "lucide-react";
import { MapPanel } from "./components/MapPanel";
import { StructurePreview } from "./components/StructurePreview";
import type { HealthResponse, MapResponse, PredictionResponse } from "./types";
import "./styles.css";

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "http://127.0.0.1:8000";
const PRESETS = [
  { name: "Vanillin", smiles: "COc1cc(C=O)ccc1O", note: "Aromatic aldehyde" },
  { name: "D-Limonene", smiles: "CC1=CCC(CC1)C(=C)C", note: "Monoterpene" },
  { name: "Indole", smiles: "c1ccc2[nH]ccc2c1", note: "Fused heteroaromatic" },
  { name: "2-Phenylethanol", smiles: "OCCc1ccccc1", note: "Aromatic alcohol" },
  { name: "Geosmin", smiles: "CC1(C)C(C)CC2(C1CC(C2)O)C", note: "Terpenoid alcohol" },
];

export default function App() {
  const [smiles, setSmiles] = useState(PRESETS[0].smiles);
  const [topK, setTopK] = useState(10);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [map, setMap] = useState<MapResponse | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [apiReachable, setApiReachable] = useState(false);
  const labelCount = health?.model.label_count ?? 0;
  const topKOptions = [3, 5, 10, 20, 50].filter((value) => value <= Math.min(labelCount, 50));

  useEffect(() => {
    if (labelCount > 0) setTopK((current) => Math.min(current, labelCount, 50));
  }, [labelCount]);

  const refreshReadiness = useCallback(async () => {
    try {
      const response = await fetch(`${API_BASE}/health`);
      if (!response.ok) throw new Error(`Health check returned ${response.status}`);
      const data = (await response.json()) as HealthResponse;
      setHealth(data);
      setApiReachable(true);
      if (data.map_index.ready) {
        const mapResponse = await fetch(`${API_BASE}/map?limit=1500`);
        if (mapResponse.ok) setMap((await mapResponse.json()) as MapResponse);
        else setMap(null);
      } else {
        setMap(null);
      }
    } catch {
      setApiReachable(false);
      setHealth(null);
      setMap(null);
    }
  }, []);

  useEffect(() => { void refreshReadiness(); }, [refreshReadiness]);

  const runPrediction = useCallback(async () => {
    if (!smiles.trim()) {
      setError("Enter a SMILES string first.");
      return;
    }
    setBusy(true);
    setError(null);
    setPrediction(null);
    try {
      const response = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ smiles: smiles.trim(), top_k: topK }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail ?? `Prediction failed (${response.status})`);
      setPrediction(payload as PredictionResponse);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Prediction service is unavailable.");
    } finally {
      setBusy(false);
      void refreshReadiness();
    }
  }, [smiles, topK, refreshReadiness]);

  const selectedPreset = useMemo(() => PRESETS.find((item) => item.smiles === smiles), [smiles]);

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="#top" aria-label="OlfactoMap home">
          <span className="brand-icon"><Network size={20} /></span>
          <span><strong>OlfactoMap</strong><small>MOLECULAR ODOR EXPLORER</small></span>
        </a>
        <div className="topbar-right">
          <span className="version-pill">RESEARCH PREVIEW · v0.1</span>
          <span className={`connection-pill ${apiReachable ? "online" : "offline"}`}>
            <span className="status-dot" />{apiReachable ? "API connected" : "API unavailable"}
          </span>
        </div>
      </header>

      <section className="hero" id="top">
        <div className="eyebrow"><Sparkles size={14} /> STRUCTURE-TO-ODOR INTELLIGENCE</div>
        <h1>Explore the <em>molecular</em><br />language of smell.</h1>
        <p>Enter a molecule to inspect its structure, explore model-predicted odor descriptors, and locate it in the final reference map when research artifacts are available.</p>
      </section>

      <section className="readiness-strip" aria-label="Artifact readiness">
        <Readiness label="Application" ready={health?.application.healthy ?? apiReachable} />
        <Readiness label="Prediction model" ready={health?.model.ready ?? false} detail={health ? `${health.model.checkpoint_count} checkpoint(s)` : "Not connected"} />
        <Readiness label="Reference map" ready={health?.map_index.ready ?? false} />
        <div className="readiness-note"><CircleHelp size={14} /> Model artifacts are optional for structure rendering and UI exploration.</div>
      </section>

      <div className="workspace-grid">
        <section className="panel molecule-panel">
          <PanelTitle icon={<Beaker size={17} />} eyebrow="MOLECULE INPUT" title="Start with a structure" />
          <label className="field-label" htmlFor="smiles">SMILES notation</label>
          <textarea id="smiles" value={smiles} onChange={(event) => setSmiles(event.target.value)} spellCheck={false} rows={3} placeholder="Paste a valid SMILES string..." />
          <div className="input-foot"><span>v1 standardisation removes stereochemistry</span><span>{smiles.length}/2000</span></div>
          <div className="preset-head"><span>TRY A PRESET</span><span>Examples only · not expected outputs</span></div>
          <div className="preset-grid">
            {PRESETS.map((preset) => (
              <button key={preset.name} className={`preset-button ${smiles === preset.smiles ? "selected" : ""}`} onClick={() => { setSmiles(preset.smiles); setPrediction(null); setError(null); }}>
                <strong>{preset.name}</strong><small>{preset.note}</small>
              </button>
            ))}
          </div>
          <div className="action-row">
            <label className="topk-control">Top-k <select value={topK} onChange={(event) => setTopK(Number(event.target.value))}>
              {(topKOptions.length ? topKOptions : [topK]).map((value) => <option key={value} value={value}>{value}</option>)}
            </select></label>
            <button className="primary-button" onClick={() => void runPrediction()} disabled={busy || !apiReachable || !health?.model.ready}>
              {busy ? <LoaderCircle className="spin" size={17} /> : <Search size={17} />}
              {busy ? "Analysing" : "Predict odor profile"}<ArrowUpRight size={16} />
            </button>
          </div>
          {!apiReachable && <div className="inline-notice"><AlertCircle size={15} /> Start the FastAPI service to render structures and request predictions. The interface remains available without model weights.</div>}
          {apiReachable && !health?.model.ready && <div className="inline-notice"><AlertCircle size={15} /> The API is healthy, but compatible model artifacts are not installed. Structure rendering remains available; predictions are disabled until model files are ready.</div>}
          {error && <div className="error-notice"><AlertCircle size={15} />{error}</div>}
          {selectedPreset && <div className="preset-disclaimer">Selected preset: <strong>{selectedPreset.name}</strong>. Presets are illustrative input molecules, not pre-labelled ground truth.</div>}
        </section>

        <section className="panel structure-panel">
          <PanelTitle icon={<FlaskConical size={17} />} eyebrow="2D MOLECULAR STRUCTURE" title="Structure preview" />
          <StructurePreview smiles={smiles} apiBase={API_BASE} />
          {prediction && <div className="canonical-block"><span className="micro-label">CANONICAL, STEREO-STRIPPED SMILES</span><code>{prediction.canonical_smiles}</code></div>}
        </section>
      </div>

      <section className="panel results-panel">
        <PanelTitle icon={<Activity size={17} />} eyebrow="MODEL OUTPUT" title="Predicted odor profile" />
        {!prediction && <div className="result-empty"><Sparkles size={22} /><strong>Awaiting a prediction</strong><span>Run a prediction to see the model's highest-scoring odor descriptors. No output is fabricated when artifacts are missing.</span></div>}
        {prediction && <>
          <div className="result-meta">
            <span className={`calibration-badge ${prediction.calibration.status === "calibrated_ensemble" ? "calibrated" : "uncalibrated"}`}>
              {prediction.calibration.status === "calibrated_ensemble" ? <ShieldCheck size={14} /> : <AlertCircle size={14} />}
              {prediction.calibration.status === "calibrated_ensemble" ? "All labels calibrated" : prediction.calibration.status === "partially_calibrated_labels" ? "Partial calibration" : "Uncalibrated scores"}
            </span>
            <span>{prediction.artifact_versions.ensemble_checkpoints ?? 1} prediction model(s)</span>
            <span>256-D representation {prediction.embedding ? "available" : "unavailable"}</span>
          </div>
          <div className="predictions-list">
            {prediction.predictions.map((item, index) => (
              <div className="prediction-row" key={item.descriptor}>
                <span className="rank">{String(index + 1).padStart(2, "0")}</span>
                <strong>{item.descriptor}{!item.calibrated && <small className="label-calibration-note"> · uncalibrated</small>}</strong>
                <div className="probability-track"><span style={{ width: `${Math.max(0, Math.min(100, item.probability * 100))}%` }} /></div>
                <span className="probability-value">{(item.probability * 100).toFixed(1)}%</span>
              </div>
            ))}
          </div>
          <p className="score-note">Scores are model outputs over curated annotations. They are not measured odor intensity or proof of presence/absence.</p>
        </>}
      </section>

      <div className="lower-grid">
        <section className="panel map-panel">
          <PanelTitle icon={<OrbitIcon />} eyebrow="REFERENCE EMBEDDING SPACE" title="OlfactoMap" />
          <MapPanel map={map} />
          {prediction?.map.status === "ready" && prediction.map.position && <div className="query-position">Query position <strong>x {prediction.map.position.x.toFixed(3)}</strong><strong>y {prediction.map.position.y.toFixed(3)}</strong></div>}
        </section>
        <section className="panel neighbours-panel">
          <PanelTitle icon={<Network size={17} />} eyebrow="REFERENCE MODEL RETRIEVAL" title="Nearest neighbours" />
          {prediction?.map.status === "ready" && prediction.map.nearest_neighbours.length > 0 ? (
            <div className="neighbour-list">
              {prediction.map.nearest_neighbours.map((item, index) => (
                <div className="neighbour-row" key={`${item.inchikey}-${index}`}>
                  <span className="rank">{String(index + 1).padStart(2, "0")}</span>
                  <div><code>{item.smiles}</code><small>{item.inchikey}</small></div>
                  <span className="distance">{item.distance.toFixed(3)}</span>
                </div>
              ))}
            </div>
          ) : (
            <div className="result-empty compact"><Network size={22} /><strong>Neighbour index unavailable</strong><span>Five nearest molecules will appear after the final reference model and its 256-D index are generated.</span></div>
          )}
        </section>
      </div>

      <footer className="footer">
        <span>OLFACTOMAP · RESEARCH SOFTWARE · 2026</span>
        <span>Not for safety or toxicology decisions</span>
      </footer>
    </main>
  );
}

function Readiness({ label, ready, detail }: { label: string; ready: boolean; detail?: string }) {
  return <div className="readiness-item"><span className={`readiness-icon ${ready ? "ready" : "not-ready"}`}>{ready ? <CheckCircle2 size={15} /> : <AlertCircle size={15} />}</span><span><strong>{label}</strong><small>{detail ?? (ready ? "Ready" : "Not available")}</small></span></div>;
}

function PanelTitle({ icon, eyebrow, title }: { icon: React.ReactNode; eyebrow: string; title: string }) {
  return <div className="panel-title"><span className="panel-title-icon">{icon}</span><div><small>{eyebrow}</small><h2>{title}</h2></div></div>;
}

function OrbitIcon() { return <Sparkles size={17} />; }
