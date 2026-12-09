import { Compass, Orbit } from "lucide-react";
import type { MapPoint, MapResponse } from "../types";

type Props = { map: MapResponse | null; selectedSmiles?: string };

function project(points: MapPoint[], width: number, height: number) {
  if (!points.length) return [];
  const xs = points.map((point) => point.x);
  const ys = points.map((point) => point.y);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const dx = maxX - minX || 1, dy = maxY - minY || 1;
  return points.map((point) => ({
    ...point,
    px: 18 + ((point.x - minX) / dx) * (width - 36),
    py: height - 18 - ((point.y - minY) / dy) * (height - 36),
  }));
}

export function MapPanel({ map }: Props) {
  if (!map || map.status !== "ready" || map.points.length === 0) {
    return <div className="map-unavailable"><Orbit size={28} /><strong>Reference map unavailable</strong>
      <span>The unified map appears after a final full-data reference model and its UMAP index have been generated.</span></div>;
  }
  const points = project(map.points, 760, 340);
  return (
    <div className="map-wrap">
      <div className="map-headline"><span><Compass size={15} /> Final reference space</span><span>{map.n_points_total.toLocaleString()} molecules</span></div>
      <svg className="map-svg" viewBox="0 0 760 340" role="img" aria-label="Final reference model molecular UMAP map">
        <defs><pattern id="map-grid" width="34" height="34" patternUnits="userSpaceOnUse"><path d="M 34 0 L 0 0 0 34" fill="none" stroke="#253247" strokeWidth="1" /></pattern></defs>
        <rect width="760" height="340" fill="url(#map-grid)" />
        {points.map((point, index) => <circle key={`${point.inchikey}-${index}`} cx={point.px} cy={point.py} r="2.6" fill="#38bdf8" opacity="0.67"><title>{point.smiles}</title></circle>)}
      </svg>
      <p className="map-disclaimer">Full-data in-sample visualisation. This map is exploratory and is not evidence of held-out benchmark performance.</p>
    </div>
  );
}
