# Phasic AI Build Gate (Cloudflare Worker + Private R2 + KV)

Lightweight, zero-dependency Cloudflare Worker that gates **both**:

1. **Web downloads** on `https://phasicapp.com/download` (`POST /api/ai/unlock` → 5-minute HMAC-signed attachment links at `GET /api/ai/file/<tag>/<file>`).
2. **In-app AI Build live updates** (`GET /updates/ai-latest.json`, `GET /updates/ai-latest.json.sig`, `GET /updates/ai/<tag>/<file>` authenticated via `Authorization: Bearer <code>`).

Access codes are stored in Cloudflare KV **only as SHA-256 hashes** (`key:<sha256>`). Once installed, Phasic AI Build runs 100% offline with zero runtime DRM.

---

## One-time setup (~10 minutes)

### 1. Create the private R2 bucket and KV namespace

```sh
cd deploy/ai-gate-worker
npm install

# Private R2 bucket (do NOT enable public access)
npx wrangler r2 bucket create phasic-ai-releases

# KV namespace for hashed access codes
npx wrangler kv namespace create ACCESS_KEYS
```

Paste the returned KV namespace `id` into `wrangler.toml`, and uncomment the `routes` block for `phasicapp.com/updates/*` and `phasicapp.com/api/ai/*`.

### 2. Set the Worker HMAC secret & deploy

```sh
# Generate a random 32-byte hex secret and store it on the Worker
python3 -c 'import secrets; print(secrets.token_hex(32))' | npx wrangler secret put DOWNLOAD_SIGNING_SECRET

# Type-check and deploy
npm run typecheck
npm run deploy
```

*(Optional but recommended)* In Cloudflare Dashboard → **Security → WAF → Rate limiting rules**, add a simple rate limit (e.g., 20 requests / minute / IP) on `/api/ai/unlock` and `/updates/ai-latest.json`.

### 3. Configure GitHub Actions secrets for `release-ai.yml`

In Cloudflare Dashboard → **R2 → Manage R2 API Tokens**, create an API token with **Object Read & Write** scoped to `phasic-ai-releases`, then add these GitHub repository secrets:

| Secret | Value |
|---|---|
| `PHASIC_UPDATE_SIGNING_KEY` | Already set (same Ed25519 private seed used by `release.yml`) |
| `R2_ACCOUNT_ID` | Your Cloudflare Account ID |
| `R2_BUCKET` | `phasic-ai-releases` |
| `R2_ACCESS_KEY_ID` | R2 S3 Access Key ID |
| `R2_SECRET_ACCESS_KEY` | R2 S3 Secret Access Key |

### 4. Build & publish an AI Build release

In GitHub Actions → **Release AI Build** → **Run workflow**:

- First run with `upload_to_r2 = false` to verify all 8 packages + `ai-latest.json` + `ai-latest.json.sig` build cleanly.
- Re-run with `upload_to_r2 = true` to publish `vX.Y.Z/phasic-ai-*` and `ai-latest.json(.sig)` to private R2.

---

## Minting, listing & revoking invite/access codes

```sh
# Mint a new per-user code (prints plaintext once to share with the user)
python3 deploy/ai-gate-worker/manage_keys.py generate \
  --label "Dr. Jane Smith (EEG Lab)" \
  --email jane@lab.edu \
  --push

# List all issued users & their key IDs
python3 deploy/ai-gate-worker/manage_keys.py list

# Revoke by plaintext code OR by `key:<sha256>` from `list`
python3 deploy/ai-gate-worker/manage_keys.py revoke PHASIC-XXXX-XXXX-XXXX-XXXX --push
python3 deploy/ai-gate-worker/manage_keys.py revoke key:<sha256> --push

# Watch live per-user download & update logs
cd deploy/ai-gate-worker && npx wrangler tail
```

Users can paste the same code both on `https://phasicapp.com/download` and inside Phasic AI Build's **Phasic Updates** modal (or set `PHASIC_AI_ACCESS_KEY`).

---

## Drop-in snippet for `phasicapp.com/download`

```html
<form id="ai-unlock-form">
  <input id="ai-code" type="password" placeholder="PHASIC-XXXX-XXXX-XXXX-XXXX" required />
  <button type="submit">Unlock AI Build</button>
</form>
<div id="ai-downloads"></div>

<script>
document.getElementById("ai-unlock-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const out = document.getElementById("ai-downloads");
  const code = document.getElementById("ai-code").value.trim();
  out.textContent = "Checking access code…";
  const res = await fetch("/api/ai/unlock", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ code }),
  });
  const data = await res.json();
  if (!res.ok) {
    out.textContent = data.error || "Invalid access code.";
    return;
  }
  const items = data.files
    .map((f) => `<li><a href="${f.download_url}">${f.filename}</a> (${(f.size / 1048576).toFixed(1)} MB)</li>`)
    .join("");
  out.innerHTML = `<p>Phasic AI Build v${data.version} (links expire in ${Math.round(data.expires_in_secs / 60)} min):</p><ul>${items}</ul>`;
});
</script>
```

## Upgrading to paid licenses later (Polar.sh / Lemon Squeezy)

When you are ready to sell licenses, replace only `verifyAccessCode()` in `src/index.ts` to call Polar.sh or Lemon Squeezy's `/validate` endpoint (with a short KV cache). No changes are needed in the Phasic desktop app, CI workflow, or R2 bucket.
