# Production deployment: Vercel + Hugging Face Spaces

## 1. Publish the runtime artifact bundle

Run `python scripts/bundle_release_artifacts.py` from the repository root. The command validates every required model, calibration, OOF, dataset, map, and benchmark file and writes the deterministic archive and SHA-256 sidecar under ignored `dist/`. Create or update the GitHub Release tagged `v1.0.0`, then upload both files from `dist/` as release assets. Keep these generated weights and datasets out of Git.

## 2. Deploy the API to Hugging Face Spaces

Create a Docker SDK Space and push a clean staging tree with `scripts/deploy_hf_space.ps1 -SpaceRemote <space-git-url>`. Review the staged directory first; add `-Push` only when ready to publish. The Docker image runs one CPU Uvicorn worker and downloads/verifies the release artifact archive at startup when map sentinels are absent.

Set these Space variables (the checksum is strongly recommended):

- `OLF_ARTIFACTS_URL`: direct GitHub Release archive URL for `olfactomap-v1.0.0-artifacts.tar.gz`.
- `OLF_ARTIFACTS_SHA256`: SHA-256 value from the matching `.sha256` release asset.
- `OLF_ALLOWED_ORIGINS`: comma-separated production Vercel origin(s), including the custom domain, for example `https://olfactomap.vercel.app,https://olfactomap.example`.
- Optional `OLF_ALLOWED_ORIGIN_REGEX`: explicit preview-origin regular expression. When unset, `SPACE_ID` enables `https://*.vercel.app` origins automatically.

The container enables non-blocking model warmup. Check `https://<space-subdomain>.hf.space/health`; its `warmup` object reports `idle`, `warming`, `ready`, or `failed` without loading weights during the health request.

## 3. Deploy the frontend to Vercel

Import the repository into Vercel and set the project root to `frontend/`. Configure the production environment variable `VITE_API_BASE_URL` to the Space origin, such as `https://kirtanswamy-olfactomap-api.hf.space`, then deploy and attach the custom domain in Vercel project settings. `frontend/vercel.json` provides the SPA fallback and immutable cache headers for hashed assets; API requests go directly from the browser to the Space, avoiding serverless rewrite timeouts. The local Vite proxy remains active when `VITE_API_BASE_URL` is empty.

## 4. Optional keep-alive

On free CPU Spaces, an external uptime monitor may request `/health` periodically to reduce cold starts. Health checks remain lightweight and do not trigger model loading.
