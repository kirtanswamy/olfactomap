# Security Policy

## Reporting

Report suspected vulnerabilities privately to the repository maintainers before public disclosure. Do not include live credentials or personal data in issues.

## Secret handling

- Never commit API keys, access tokens, passwords, signing keys, cloud credentials, `.env` files, private certificates, or credential exports.
- Use environment variables or an approved secret manager for local/runtime configuration. `.env.example` may contain names and safe placeholders only.
- Never print secrets in logs, command output, notebooks, CI artifacts or reports.
- Rotate any credential accidentally exposed in a local log or commit; deleting the visible line does not revoke it.
- Do not place secrets in YAML configs, dataset manifests, checkpoints, frontend source, or release notes.

## Model and cache artifacts

- Checkpoints must be state dictionaries loaded with `torch.load(..., weights_only=True)`.
- Graph caches use NPZ with `allow_pickle=False` and a JSON manifest.
- The generated UMAP model uses joblib and is trusted-local-only. Never load a user-supplied or downloaded joblib/pickle file.
- Do not deserialize arbitrary `.pt`, pickle, joblib, or Python object archives from untrusted sources.
- Validate checkpoint hashes and metadata before inference or ensemble averaging.
- Release downloads are restricted to named expected assets and verified against a `SHA256SUMS` file.

## Data

No external dataset or generated model artifact should be committed to source control. Do not treat odor predictions as safety determinations.
