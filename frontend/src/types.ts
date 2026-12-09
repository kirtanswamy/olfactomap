export type HealthResponse = {
  status: string;
  application: { healthy: boolean };
  model: {
    ready: boolean;
    checkpoint_count: number;
    label_count: number | null;
    readiness_basis: string;
    weights_loaded: boolean;
    reference_model_ready: boolean;
    training_key_index_ready: boolean;
  };
  map_index: { ready: boolean; index_file_ready: boolean; map_metadata_ready: boolean };
};

export type OdorPrediction = {
  descriptor: string;
  probability: number;
  calibrated: boolean;
};

export type Neighbour = {
  smiles: string;
  inchikey: string;
  distance: number;
  x: number;
  y: number;
};

export type PredictionResponse = {
  canonical_smiles: string;
  calibration: { applied: boolean; status: string };
  artifact_versions: Record<string, string | number>;
  predictions: OdorPrediction[];
  embedding?: number[];
  map: {
    status: "ready" | "unavailable";
    position: { x: number; y: number } | null;
    coordinate_scope?: string;
    nearest_neighbours: Neighbour[];
    message?: string;
  };
};

export type MapPoint = { x: number; y: number; smiles: string; inchikey: string };
export type MapResponse = {
  status: string;
  coordinate_scope: string;
  projection_dim: number;
  points: MapPoint[];
  n_points_returned: number;
  n_points_total: number;
};
