import { useEffect, useState } from "react";
import { FlaskConical } from "lucide-react";

type Props = { smiles: string; apiBase: string };

export function StructurePreview({ smiles, apiBase }: Props) {
  const [failed, setFailed] = useState(false);
  useEffect(() => setFailed(false), [smiles]);
  if (!smiles.trim()) {
    return <div className="structure-empty"><FlaskConical size={28} /><span>Enter a SMILES string to render its 2D structure.</span></div>;
  }
  if (failed) {
    return <div className="structure-empty"><FlaskConical size={28} /><span>Structure rendering is unavailable. Check the API connection or SMILES syntax.</span></div>;
  }
  return (
    <div className="structure-stage">
      <img className="structure-image" src={`${apiBase}/structure?smiles=${encodeURIComponent(smiles)}`}
        alt={`2D molecular structure for ${smiles}`} onError={() => setFailed(true)} />
      <span className="micro-label">RDKit 2D depiction · stereochemistry omitted in v1</span>
    </div>
  );
}
