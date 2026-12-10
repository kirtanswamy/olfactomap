import { useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { ContactShadows, Html, OrbitControls } from "@react-three/drei";
import * as THREE from "three";

type Ingredient = { smiles: string; name: string };
const FLASK_PROFILE=[new THREE.Vector2(.08,-1.2),new THREE.Vector2(.62,-1.2),new THREE.Vector2(.91,-1.14),new THREE.Vector2(1.02,-1.02),new THREE.Vector2(1.03,-.88),new THREE.Vector2(.94,-.68),new THREE.Vector2(.76,-.36),new THREE.Vector2(.53,.02),new THREE.Vector2(.34,.43),new THREE.Vector2(.29,.67),new THREE.Vector2(.29,1.25),new THREE.Vector2(.34,1.3),new THREE.Vector2(.34,1.38),new THREE.Vector2(.24,1.38),new THREE.Vector2(.23,1.29),new THREE.Vector2(.23,.69),new THREE.Vector2(.28,.48),new THREE.Vector2(.47,.05),new THREE.Vector2(.7,-.39),new THREE.Vector2(.87,-.74),new THREE.Vector2(.9,-.89),new THREE.Vector2(.82,-1.0),new THREE.Vector2(.59,-1.05),new THREE.Vector2(.08,-1.05)];
function Vessel({ ingredients, tint }: { ingredients: Ingredient[]; tint: string }) {
  const core = useMemo(() => new THREE.Color(tint), [tint]);
  const group = useRef<THREE.Group>(null);
  useFrame(({ clock }) => { if(group.current)group.current.rotation.y = Math.sin(clock.elapsedTime * 0.2) * 0.08; });
  return <group ref={group}>
    <mesh><latheGeometry args={[FLASK_PROFILE,72]}/><meshPhysicalMaterial color="#dce8ff" roughness={0.19} metalness={0.025} transmission={0.42} thickness={0.7} transparent opacity={0.48} side={THREE.DoubleSide}/></mesh>
    <mesh position={[0,1.36,0]} rotation={[Math.PI/2,0,0]}><torusGeometry args={[.295,.035,12,64]}/><meshPhysicalMaterial color="#f7fbff" roughness={.2} metalness={.04} transmission={.22} transparent opacity={.88}/></mesh>
    <mesh position={[0,-.72,0]} rotation={[Math.PI/2,0,0]}><torusGeometry args={[.94,.018,8,72]}/><meshBasicMaterial color="#ffffff" transparent opacity={.58}/></mesh>
    {[{r:.42,y:.34},{r:.54,y:.08},{r:.68,y:-.2}].map(mark=><mesh key={mark.y} position={[0,mark.y,0]} rotation={[Math.PI/2,0,0]}><torusGeometry args={[mark.r,.008,6,56]}/><meshBasicMaterial color="#ffffff" transparent opacity={.34}/></mesh>)}
    <mesh position={[0,-1.04,0]} scale={[.78,.2,.78]}><sphereGeometry args={[1,48,32]}/><meshBasicMaterial color={core} transparent opacity={ingredients.length ? 0.34 : 0.1}/></mesh>
    {ingredients.map((item, index) => <OrbitMolecule key={`${item.smiles}-${index}`} index={index} total={ingredients.length}/>) }
    {ingredients.length === 0 && <Html center position={[0, -0.1, 0]}><span className="flask-prompt">Drop or click<br/>2–3 molecules to brew</span></Html>}
    {ingredients.length > 0 && Array.from({ length: 12 }, (_, index) => <Bubble key={index} index={index} tint={tint}/>) }
  </group>;
}
function OrbitMolecule({ index, total }: { index: number; total: number }) {
  const ref = useRef<THREE.Group>(null), angle = (index / total) * Math.PI * 2;
  useFrame(({ clock }) => { const t = clock.elapsedTime * (0.45 + index * 0.06) + angle; if(ref.current){ref.current.position.set(Math.cos(t) * 0.58, -0.45 + Math.sin(t * 1.35) * 0.28, Math.sin(t) * 0.48);ref.current.rotation.y=t;} });
  return <group ref={ref}>{[[0,0,0],[0.26,0.16,0],[-0.2,0.2,0.12],[0,-0.22,-0.12]].map(([x,y,z], i)=><mesh key={i} position={[x,y,z]}><sphereGeometry args={[i===0?0.13:0.085,20,16]}/><meshStandardMaterial color={i===1?"#D8FF00":i===3?"#EAE4D8":"#103FE8"} roughness={0.65}/></mesh>)}<mesh position={[0.13,0.08,0]} rotation={[0,0,-0.7]}><cylinderGeometry args={[0.04,0.04,0.25,10]}/><meshStandardMaterial color="#1442E6" roughness={0.62}/></mesh></group>;
}
function Bubble({ index, tint }: { index: number; tint: string }) { const ref = useMemo(() => new THREE.Mesh(new THREE.SphereGeometry(0.035 + index % 3 * 0.012, 12, 10), new THREE.MeshBasicMaterial({ color: tint, transparent: true, opacity: 0.56 })), []); useFrame(({ clock }) => { const t = (clock.elapsedTime * 0.18 + index / 12) % 1; ref.position.set(Math.sin(index * 12.7) * (0.2 + t * 0.18), -0.9 + t * 2.05, Math.cos(index * 9.1) * (0.18 + t * 0.15)); }); return <primitive object={ref}/>; }
export function MixingFlask3D({ ingredients, tint = "#D8FF00", onDrop }: { ingredients: Ingredient[]; tint?: string; onDrop: (smiles: string) => void }) { const [dragging, setDragging] = useState(false); return <div className={`mixing-flask ${dragging ? "is-dragging" : ""}`} onDragOver={event=>{event.preventDefault();setDragging(true)}} onDragLeave={()=>setDragging(false)} onDrop={event=>{event.preventDefault();setDragging(false);const smiles=event.dataTransfer.getData("text/smiles");if(smiles)onDrop(smiles)}}><Canvas camera={{ position:[0,0,5.8], fov:36 }} dpr={[1,2]}><ambientLight intensity={1.1}/><directionalLight position={[3,5,4]} intensity={2.4} color="#fff8e8"/><pointLight position={[-2,0,3]} intensity={1.3} color="#0033FF"/><Vessel ingredients={ingredients.slice(0,3)} tint={tint}/><ContactShadows position={[0,-1.85,0]} scale={5} opacity={0.24} blur={2}/><OrbitControls enableZoom={false} enablePan={false} enableDamping dampingFactor={0.08}/></Canvas>{dragging&&<div className="flask-drop-badge">Release to drop in flask!</div>}</div>; }
