# Frontend

The frontend is React + Vite + TypeScript and is branded as **OlfactoMap**. Start the API separately, then run:

```bash
cd frontend
npm install
npm run dev
```

Set `VITE_API_BASE_URL` when the FastAPI service is not running at `http://127.0.0.1:8000`. The UI supports SMILES entry and five demonstration presets, requests a 2-D RDKit depiction from `/structure`, and requests predictions from `/predict`.

The frontend does not ship placeholder predictions, fake coordinates or generated neighbours. The prediction and map sections clearly show unavailable states until the API and final-reference artifacts are ready. A displayed unified map is always sourced from the final full-data reference model; CV fold embeddings are never plotted together.


Direct frontend dependencies are pinned to exact versions in `package.json`. A `package-lock.json` could not be generated in the offline implementation environment because the npm registry metadata and packages were not cached. Generate and review the lock file in a network-enabled Node 20 environment before a production release, then use `npm ci` in CI for a fully locked frontend dependency graph. Until then, direct dependencies are pinned but transitive npm resolution is not fully locked.
