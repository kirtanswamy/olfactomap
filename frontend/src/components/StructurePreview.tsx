import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { ContactShadows, Environment, Html, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { apiUrl } from "../apiBase";
import type { ConformerResponse } from "../types";

type Props = { smiles: string; apiBase: string; allowZoom?: boolean };
const atomColor = (element: string) => element === "C" ? "#103FE8" : element === "H" ? "#EAE4D8" : element === "N" ? "#00C2A8" : "#CBEB10";
const atomName = (element: string) => ({ C: "Carbon", H: "Hydrogen", O: "Oxygen", N: "Nitrogen", S: "Sulfur", F: "Fluorine", Cl: "Chlorine", Br: "Bromine", I: "Iodine" }[element] ?? element);

function ClayAtom({ atom, isDraggingRef }: { atom: ConformerResponse["atoms"][number]; isDraggingRef: React.RefObject<boolean> }) {
  const [hover, setHover] = useState(false);
  const radius = atom.element === "H" ? 0.23 : atom.element === "C" ? 0.42 : 0.4;
  const roughness = atom.element === "H" ? 0.72 : atom.element === "O" || atom.element === "S" ? 0.56 : 0.62;
  return <mesh position={[atom.x, atom.y, atom.z]} scale={hover ? 1.12 : 1} onPointerOver={event => { event.stopPropagation(); if (!isDraggingRef.current) setHover(true); }} onPointerOut={() => { if (!isDraggingRef.current) setHover(false); }}><sphereGeometry args={[radius, 36, 28]} /><meshStandardMaterial color={atomColor(atom.element)} roughness={roughness} metalness={atom.element === "H" ? 0.02 : 0.04} />{hover && <Html distanceFactor={10} position={[0, radius + 0.16, 0]} center><span className="atom-tooltip">{atomName(atom.element)} · {atom.element}</span></Html>}</mesh>;
}

function ClayBond({ a, b, order }: { a: THREE.Vector3; b: THREE.Vector3; order: number }) {
  const direction = new THREE.Vector3().subVectors(b, a), length = direction.length(), midpoint = new THREE.Vector3().addVectors(a, b).multiplyScalar(0.5);
  direction.normalize();
  let perpendicular = new THREE.Vector3().crossVectors(direction, new THREE.Vector3(0, 0, 1));
  if (perpendicular.length() < 0.1) perpendicular = new THREE.Vector3().crossVectors(direction, new THREE.Vector3(0, 1, 0));
  perpendicular.normalize();
  const triple = order >= 2.8, double = order >= 1.8 || order === 1.5;
  const offsets = triple ? [-0.11, 0, 0.11] : double ? [-0.068, 0.068] : [0];
  const radius = triple ? 0.055 : double ? 0.068 : 0.105;
  return <group>{offsets.map((offset, index) => <mesh key={index} position={midpoint.clone().addScaledVector(perpendicular, offset)} quaternion={new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction)}><cylinderGeometry args={[radius, radius, length, 12]} /><meshStandardMaterial color="#1442E6" roughness={0.62} metalness={0.04} /></mesh>)}</group>;
}

function ClayMolecule({ data, allowZoom, isDraggingRef, setDragging }: { data: ConformerResponse; allowZoom: boolean; isDraggingRef: React.MutableRefObject<boolean>; setDragging: (value: boolean) => void }) {
  const group = useRef<THREE.Group>(null);
  const points = useMemo(() => data.atoms.map(atom => new THREE.Vector3(atom.x, atom.y, atom.z)), [data]);
  useFrame((_, delta) => { if (!isDraggingRef.current && group.current) { group.current.rotation.y += delta * 0.045; group.current.position.y = Math.sin(performance.now() * 0.0006) * 0.035; } });
  return <><group ref={group}>{data.bonds.map((bond, index) => <ClayBond key={index} a={points[bond.from]} b={points[bond.to]} order={bond.order} />)}{data.atoms.map(atom => <ClayAtom key={atom.id} atom={atom} isDraggingRef={isDraggingRef} />)}</group><OrbitControls makeDefault enableZoom={allowZoom} enablePan={false} enableDamping dampingFactor={0.09} rotateSpeed={1.45} onStart={() => { isDraggingRef.current = true; setDragging(true); }} onEnd={() => { isDraggingRef.current = false; setDragging(false); }} /></>;
}

function AutoFrame({ data }: { data: ConformerResponse }) {
  const { camera, size } = useThree();
  useEffect(() => {
    const points = data.atoms.map(atom => new THREE.Vector3(atom.x, atom.y, atom.z));
    const sphere = new THREE.Sphere().setFromPoints(points);
    const perspective = camera as THREE.PerspectiveCamera;
    const vertical = THREE.MathUtils.degToRad(perspective.fov), horizontal = 2 * Math.atan(Math.tan(vertical / 2) * size.width / size.height);
    const distance = THREE.MathUtils.clamp((sphere.radius / Math.sin(Math.min(vertical, horizontal) / 2)) * 1.18, 2.8, 22);
    camera.position.set(sphere.center.x, sphere.center.y, sphere.center.z + distance);
    camera.lookAt(sphere.center); camera.updateProjectionMatrix();
  }, [camera, data, size.height, size.width]);
  return null;
}

export function StructurePreview({ smiles, apiBase, allowZoom = false }: Props) {
  const [data, setData] = useState<ConformerResponse | null>(null), [mode, setMode] = useState<"3d" | "2d">("3d"), [failed, setFailed] = useState(false), [dragging, setDragging] = useState(false);
  const isDraggingRef = useRef(false);
  useEffect(() => { let current = true; setData(null); setFailed(false); if (!smiles.trim()) return; fetch(apiUrl("/conformer"), { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ smiles }) }).then(async response => { if (!response.ok) throw new Error("Conformer unavailable"); return response.json() as Promise<ConformerResponse>; }).then(value => { if (current) setData(value); }).catch(() => { if (current) setFailed(true); }); return () => { current = false; }; }, [smiles, apiBase]);
  if (!smiles.trim()) return <div className="stage-empty"><span className="stage-empty-mark">✳</span><span>Paste a molecule to wake the specimen.</span></div>;
  return <div className={`molecule-stage${dragging ? " molecule-dragging" : ""}`}><div className="stage-toggle"><button className={mode === "3d" ? "active" : ""} onClick={() => setMode("3d")}>3D CLAY</button><button className={mode === "2d" ? "active" : ""} onClick={() => setMode("2d")}>2D SVG</button></div>{mode === "3d" && data ? <Canvas camera={{ position: [0, 0, 10], fov: 38 }} dpr={[1, 2]} className="clay-canvas"><AutoFrame data={data} /><ambientLight intensity={1.15} /><directionalLight position={[4, 5, 7]} intensity={3.2} color="#fff2d9" /><directionalLight position={[-4, 1, -4]} intensity={1.3} color="#c8dcff" /><pointLight position={[0, -2, 4]} intensity={0.65} color="#d8ff00" /><Environment preset="studio" /><ClayMolecule data={data} allowZoom={allowZoom} isDraggingRef={isDraggingRef} setDragging={setDragging} /><ContactShadows position={[0, -3.3, 0]} opacity={0.32} scale={10} blur={2.4} /></Canvas> : mode === "2d" ? <div className="svg-stage"><img className="rdkit-svg" src={apiUrl(`/structure?format=svg&smiles=${encodeURIComponent(smiles)}`)} alt={`2D molecular structure for ${smiles}`} /></div> : <div className="stage-loading">{failed ? "CONFORMER UNAVAILABLE" : "CONFORMER / LOADING"}</div>}<div className="stage-telemetry">{data && <><span>{data.formula}</span><span>MW {data.molecular_weight.toFixed(1)}</span><span>LogP {data.logp.toFixed(2)}</span><span>{data.heavy_atom_count} HEAVY ATOMS</span></>}</div></div>;
}
