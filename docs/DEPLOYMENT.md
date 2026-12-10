# Production deployment: Vercel + Hugging Face Spaces or Oracle Cloud

The CPU image targets Python 3.11 on both AMD64 (`x86_64`) and ARM64 (`aarch64`). On AMD64 pip selects the official `2.5.1+cpu` PyTorch wheel; on ARM64 it selects the PyPI `2.5.1` build. The remaining runtime dependencies are pinned to versions with Python 3.11 Linux ARM64 builds. Docker also probes `/health` every 30 seconds after a 180-second startup grace period.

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

## 5. Oracle Cloud Always Free ARM64 + Coolify + Vercel

### Create the OCI instance

In your OCI home region, create an Ubuntu 22.04 or 24.04 instance using `VM.Standard.A1.Flex`. The Always Free allowance currently covers up to 2 OCPUs and 12 GB RAM across A1 instances in a tenancy, subject to region capacity and OCI account eligibility. Allocate a public IPv4 address and use an SSH key. See [OCI Always Free resources](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm) and the [A1 instance launch guide](https://docs.oracle.com/en-us/iaas/Content/Compute/tutorials/first-linux-instance/overview.htm).

### Configure the OCI network firewall

In the VCN subnet's Network Security Group (preferred) or Security List, add stateful ingress rules:

| Protocol | Source CIDR | Destination port | Purpose |
|---|---|---:|---|
| TCP | Your administrator public IP `/32` | 22 | SSH; keep this rule while configuring the host |
| TCP | `0.0.0.0/0` | 80 | Coolify HTTP ingress and certificate issuance |
| TCP | `0.0.0.0/0` | 443 | Coolify HTTPS ingress |
| TCP | Your administrator public IP `/32` | 8000, 6001, 6002 | Temporary direct Coolify dashboard, realtime, and terminal access |

If the VCN uses IPv6, add corresponding rules with `::/0` for public web ingress and your administrator IPv6 `/128` for SSH/admin ports. After the Coolify dashboard is available through its domain, remove public access to 8000, 6001, and 6002; do not open port 7860. Coolify routes the API container through its proxy on 80/443. The [Coolify firewall guide](https://coolify.io/docs/core/infrastructure/servers/firewall) lists the current server ports.

### Configure Ubuntu iptables

SSH in and set `ADMIN_CIDR` to your own public IP range before running the commands. The OCI NSG is the primary perimeter firewall: restrict SSH there to your admin CIDR and allow public TCP 80/443. These host `INPUT` rules add matching allowances for host services. Docker-published traffic is forwarded and may bypass ordinary `INPUT`/UFW filtering, so do not publish backend port 7860; rely on OCI ingress rules for Docker-forwarded traffic and route API requests through Coolify's 80/443 proxy.

```bash
ADMIN_CIDR="203.0.113.10/32" # replace with your administrator public IP/CIDR
sudo iptables -I INPUT 1 -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT
sudo iptables -I INPUT 2 -i lo -j ACCEPT
sudo iptables -I INPUT 3 -p tcp -s "$ADMIN_CIDR" --dport 22 -j ACCEPT
sudo iptables -I INPUT 4 -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 5 -p tcp --dport 443 -j ACCEPT

sudo apt-get update
sudo apt-get install -y iptables-persistent
sudo netfilter-persistent save
sudo iptables -S INPUT
```

Install and save these host rules before ending the SSH session, then open a second SSH session to verify access. If IPv6 ingress is enabled, add matching `ip6tables` rules for your administrator IPv6 `/128`, plus TCP 80/443, and save them as well. Docker-published container ports do not traverse the host `INPUT` chain; the OCI NSG must therefore remain restricted to 22, 80, and 443 (plus the temporary admin-only Coolify ports during setup). Do not publish 7860 in Coolify or OCI.

### Install Coolify and deploy the backend

Install Coolify using its [official installation instructions](https://coolify.io/docs/installation), then connect the OCI host and deploy this repository's root `Dockerfile` through Coolify. Configure the build context so it includes `requirements/docker-cpu.txt`, `smell/`, `configs/`, `artifacts/reports/`, and `scripts/hf_entrypoint.sh`. Configure the service's public hostname and route it through the Coolify proxy; keep application port `7860` internal. Set `OLF_ARTIFACTS_URL`, `OLF_ARTIFACTS_SHA256`, `OLF_ALLOWED_ORIGINS`, and optional `OLF_ALLOWED_ORIGIN_REGEX` in Coolify's environment settings as described above. Wait for the image healthcheck to pass, then test `https://<api-domain>/health`.

### Connect Vercel

Keep the frontend deployment rooted at `frontend/` and set `VITE_API_BASE_URL` to the HTTPS API hostname served by Coolify. Add the Vercel custom domain as well as any required preview origins to the backend's `OLF_ALLOWED_ORIGINS`, redeploy the API, and then verify browser requests to `/health`, `/resolve`, `/explore`, and `/blend`. Do not point the frontend at port 7860 directly; use the HTTPS Coolify domain.
