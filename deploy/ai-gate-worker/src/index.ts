/**
 * Cloudflare Worker gating Phasic AI Build downloads and signed live updates.
 *
 * Routes:
 *   GET  /updates/ai-latest.json           (Bearer access code -> R2 ai-latest.json)
 *   GET  /updates/ai-latest.json.sig       (Bearer access code -> R2 ai-latest.json.sig)
 *   GET  /updates/ai/<tag>/<filename>      (Bearer access code -> R2 <tag>/<filename>)
 *   POST /api/ai/unlock                    (JSON { code } -> short-lived HMAC download links)
 *   GET  /api/ai/file/<tag>/<filename>     (?exp=<unix>&sig=<hex> -> R2 attachment download)
 *
 * Security notes:
 * - Access codes are stored in KV only as SHA-256 hashes (`key:<hex>`).
 * - Web download links use 5-minute WebCrypto HMAC-SHA256 tokens so permanent access codes
 *   never appear in browser URLs, Referer headers, or browser history.
 * - Phasic's in-app updater uses `Authorization: Bearer <code>` against static URLs in
 *   `ai-latest.json`, preserving the Ed25519 signature generated once in CI.
 */

export interface Env {
  AI_BUCKET: R2Bucket;
  ACCESS_KEYS: KVNamespace;
  DOWNLOAD_SIGNING_SECRET: string;
  ALLOWED_ORIGIN: string;
  DOWNLOAD_TTL_SECS?: string;
}

interface AccessKeyRecord {
  label?: string;
  email?: string;
  created_at?: string;
  expires_at?: string | null;
  revoked?: boolean;
}

interface VerifiedKey {
  record: AccessKeyRecord;
  keyId: string;
}

interface ManifestArtifact {
  url: string;
  sha256: string;
  size: number;
}

interface AiManifest {
  schema: number;
  version: string;
  channel: string;
  pub_date?: string;
  notes?: string;
  release_url?: string | null;
  artifacts: Record<string, ManifestArtifact>;
}

const TAG_RE = /^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$/;
const KEY_ID_RE = /^[0-9a-f]{12}$/;
const ALLOWED_FILES = new Set<string>([
  "phasic-ai-windows-x86_64.msi",
  "phasic-ai-windows-x86_64.zip",
  "phasic-ai-macos-aarch64.dmg",
  "phasic-ai-macos-aarch64-app.tar.gz",
  "phasic-ai-macos-aarch64.tar.gz",
  "phasic-ai-linux-x86_64.AppImage",
  "phasic-ai-linux-x86_64.deb",
  "phasic-ai-linux-x86_64.tar.gz",
  "SHA256SUMS.txt",
]);

function toHex(buf: ArrayBuffer): string {
  return Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, "0")).join("");
}

function fromHex(hex: string): Uint8Array | null {
  if (hex.length === 0 || hex.length % 2 !== 0 || !/^[0-9a-fA-F]+$/.test(hex)) {
    return null;
  }
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

async function sha256Hex(input: string): Promise<string> {
  const bytes = new TextEncoder().encode(input);
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return toHex(digest);
}

async function importHmacKey(secret: string): Promise<CryptoKey> {
  return crypto.subtle.importKey(
    "raw",
    new TextEncoder().encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign", "verify"],
  );
}

async function signDownloadToken(
  secret: string,
  tag: string,
  filename: string,
  exp: number,
  keyId: string,
): Promise<string> {
  const key = await importHmacKey(secret);
  const msg = new TextEncoder().encode(`v1:${tag}:${filename}:${exp}:${keyId}`);
  const sig = await crypto.subtle.sign("HMAC", key, msg);
  return toHex(sig);
}

async function verifyDownloadToken(
  secret: string,
  tag: string,
  filename: string,
  exp: number,
  keyId: string,
  sigHex: string,
): Promise<boolean> {
  const sigBytes = fromHex(sigHex);
  if (!sigBytes || sigBytes.length !== 32) {
    return false;
  }
  const key = await importHmacKey(secret);
  const msg = new TextEncoder().encode(`v1:${tag}:${filename}:${exp}:${keyId}`);
  return crypto.subtle.verify("HMAC", key, sigBytes, msg);
}

async function verifyAccessCode(
  env: Env,
  rawCode: string | null | undefined,
): Promise<VerifiedKey | null> {
  const code = (rawCode ?? "").trim();
  if (code.length < 8 || code.length > 256) {
    return null;
  }
  const hash = await sha256Hex(code);
  const raw = await env.ACCESS_KEYS.get(`key:${hash}`);
  if (!raw) {
    return null;
  }
  let rec: AccessKeyRecord;
  try {
    rec = JSON.parse(raw) as AccessKeyRecord;
  } catch {
    return null;
  }
  if (rec.revoked) {
    return null;
  }
  if (rec.expires_at) {
    const expMs = Date.parse(rec.expires_at);
    if (!Number.isFinite(expMs) || Date.now() > expMs) {
      return null;
    }
  }
  return { record: rec, keyId: hash.slice(0, 12) };
}

function logEvent(req: Request, event: string, extra: Record<string, unknown>): void {
  const cf = (req as Request & { cf?: { country?: string } }).cf;
  console.log(
    JSON.stringify({
      ts: new Date().toISOString(),
      event,
      country: cf?.country ?? null,
      ...extra,
    }),
  );
}

function extractBearer(req: Request): string | null {
  const auth = req.headers.get("Authorization");
  if (!auth) return null;
  const m = /^Bearer\s+(.+)$/i.exec(auth.trim());
  return m ? m[1].trim() : null;
}

function corsHeaders(req: Request, env: Env): Headers {
  const h = new Headers();
  const origin = req.headers.get("Origin");
  if (origin && origin === env.ALLOWED_ORIGIN) {
    h.set("Access-Control-Allow-Origin", origin);
    h.set("Vary", "Origin");
  }
  h.set("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  h.set("Access-Control-Allow-Headers", "Content-Type");
  return h;
}

function jsonResponse(body: unknown, status: number, extra?: Headers): Response {
  const h = new Headers(extra);
  h.set("Content-Type", "application/json; charset=utf-8");
  h.set("Cache-Control", "private, no-store");
  return new Response(JSON.stringify(body), { status, headers: h });
}

function unauthorized(msg = "Valid AI Build access key required"): Response {
  return new Response(JSON.stringify({ error: msg }), {
    status: 401,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "WWW-Authenticate": 'Bearer realm="phasic-ai"',
      "Cache-Control": "private, no-store",
    },
  });
}

async function streamR2Object(
  req: Request,
  bucket: R2Bucket,
  key: string,
  opts: { contentType?: string; attachmentName?: string },
): Promise<Response> {
  const rangeHeader = req.headers.get("Range");
  const obj = rangeHeader
    ? await bucket.get(key, { range: req.headers })
    : await bucket.get(key);
  if (!obj) {
    return new Response("Not found", { status: 404, headers: { "Cache-Control": "private, no-store" } });
  }
  const h = new Headers();
  obj.writeHttpMetadata(h);
  if (opts.contentType) {
    h.set("Content-Type", opts.contentType);
  } else if (!h.has("Content-Type")) {
    h.set("Content-Type", "application/octet-stream");
  }
  h.set("ETag", obj.httpEtag);
  h.set("Accept-Ranges", "bytes");
  h.set("Cache-Control", "private, no-store");
  if (opts.attachmentName) {
    h.set("Content-Disposition", `attachment; filename="${opts.attachmentName}"`);
  }

  if (rangeHeader && obj.range && "offset" in obj.range && "length" in obj.range) {
    const start = obj.range.offset ?? 0;
    const len = obj.range.length ?? obj.size - start;
    const end = start + len - 1;
    h.set("Content-Range", `bytes ${start}-${end}/${obj.size}`);
    h.set("Content-Length", String(len));
    return new Response(obj.body, { status: 206, headers: h });
  }

  h.set("Content-Length", String(obj.size));
  return new Response(obj.body, { status: 200, headers: h });
}

export default {
  async fetch(req: Request, env: Env): Promise<Response> {
    const url = new URL(req.url);
    const path = url.pathname;

    // CORS preflight for web download unlock API
    if (req.method === "OPTIONS" && path.startsWith("/api/ai/")) {
      return new Response(null, { status: 204, headers: corsHeaders(req, env) });
    }

    // 1. In-app updater: signed manifest & detached Ed25519 signature
    if (req.method === "GET" && (path === "/updates/ai-latest.json" || path === "/updates/ai-latest.json.sig")) {
      const verified = await verifyAccessCode(env, extractBearer(req));
      if (!verified) return unauthorized();
      const key = path.slice("/updates/".length);
      logEvent(req, "ai_update_manifest", {
        key_id: verified.keyId,
        label: verified.record.label ?? "",
        email: verified.record.email ?? "",
        file: key,
      });
      const ct = key.endsWith(".json") ? "application/json; charset=utf-8" : "text/plain; charset=utf-8";
      return streamR2Object(req, env.AI_BUCKET, key, { contentType: ct });
    }

    // 2. In-app updater: versioned AI Build package download (Bearer authenticated)
    const updMatch = /^\/updates\/ai\/([^/]+)\/([^/]+)$/.exec(path);
    if (req.method === "GET" && updMatch) {
      const [, tag, filename] = updMatch;
      if (!TAG_RE.test(tag) || !ALLOWED_FILES.has(filename)) {
        return new Response("Not found", { status: 404 });
      }
      const verified = await verifyAccessCode(env, extractBearer(req));
      if (!verified) return unauthorized();
      logEvent(req, "ai_update_download", {
        key_id: verified.keyId,
        label: verified.record.label ?? "",
        email: verified.record.email ?? "",
        tag,
        file: filename,
      });
      return streamR2Object(req, env.AI_BUCKET, `${tag}/${filename}`, {});
    }

    // 3. Web download page: exchange access code for short-lived HMAC download links
    if (req.method === "POST" && path === "/api/ai/unlock") {
      const cors = corsHeaders(req, env);
      let payload: { code?: string };
      try {
        payload = (await req.json()) as { code?: string };
      } catch {
        return jsonResponse({ error: "Invalid JSON body" }, 400, cors);
      }
      const verified = await verifyAccessCode(env, payload.code);
      if (!verified) {
        return jsonResponse({ error: "Invalid, expired, or revoked access code." }, 401, cors);
      }
      if (!env.DOWNLOAD_SIGNING_SECRET) {
        return jsonResponse({ error: "Server signing secret not configured" }, 500, cors);
      }

      const manObj = await env.AI_BUCKET.get("ai-latest.json");
      if (!manObj) {
        return jsonResponse({ error: "No AI Build release published yet." }, 404, cors);
      }
      const manifest = (await manObj.json()) as AiManifest;
      const tag = `v${manifest.version.replace(/^v/i, "")}`;
      if (!TAG_RE.test(tag)) {
        return jsonResponse({ error: "Malformed manifest version" }, 500, cors);
      }

      const ttl = Math.max(60, Math.min(3600, parseInt(env.DOWNLOAD_TTL_SECS ?? "300", 10) || 300));
      const exp = Math.floor(Date.now() / 1000) + ttl;
      const files: Array<{
        key: string;
        filename: string;
        size: number;
        sha256: string;
        download_url: string;
      }> = [];

      for (const [key, art] of Object.entries(manifest.artifacts ?? {})) {
        const filename = art.url.split("/").pop() ?? "";
        if (!ALLOWED_FILES.has(filename)) continue;
        const sig = await signDownloadToken(
          env.DOWNLOAD_SIGNING_SECRET,
          tag,
          filename,
          exp,
          verified.keyId,
        );
        files.push({
          key,
          filename,
          size: art.size,
          sha256: art.sha256,
          download_url: `/api/ai/file/${tag}/${filename}?exp=${exp}&kid=${verified.keyId}&sig=${sig}`,
        });
      }

      logEvent(req, "ai_unlock", {
        key_id: verified.keyId,
        label: verified.record.label ?? "",
        email: verified.record.email ?? "",
        version: manifest.version,
      });

      return jsonResponse(
        {
          version: manifest.version,
          pub_date: manifest.pub_date ?? "",
          notes: manifest.notes ?? "",
          key_label: verified.record.label ?? "",
          expires_in_secs: ttl,
          files,
        },
        200,
        cors,
      );
    }

    // 4. Web download page: short-lived HMAC-verified file attachment download
    const fileMatch = /^\/api\/ai\/file\/([^/]+)\/([^/]+)$/.exec(path);
    if (req.method === "GET" && fileMatch) {
      const [, tag, filename] = fileMatch;
      if (!TAG_RE.test(tag) || !ALLOWED_FILES.has(filename)) {
        return new Response("Not found", { status: 404 });
      }
      const expStr = url.searchParams.get("exp") ?? "";
      const kid = url.searchParams.get("kid") ?? "";
      const sig = url.searchParams.get("sig") ?? "";
      const exp = Number(expStr);
      const now = Math.floor(Date.now() / 1000);
      if (!Number.isInteger(exp) || exp < now) {
        return new Response("Download link expired. Re-enter your access code to get a fresh link.", {
          status: 403,
          headers: { "Cache-Control": "private, no-store" },
        });
      }
      if (!KEY_ID_RE.test(kid)) {
        return new Response("Invalid download token.", {
          status: 403,
          headers: { "Cache-Control": "private, no-store" },
        });
      }
      if (!env.DOWNLOAD_SIGNING_SECRET) {
        return new Response("Server misconfigured", { status: 500 });
      }
      const ok = await verifyDownloadToken(env.DOWNLOAD_SIGNING_SECRET, tag, filename, exp, kid, sig);
      if (!ok) {
        return new Response("Invalid download signature.", {
          status: 403,
          headers: { "Cache-Control": "private, no-store" },
        });
      }
      logEvent(req, "ai_web_download", { key_id: kid, tag, file: filename });
      return streamR2Object(req, env.AI_BUCKET, `${tag}/${filename}`, { attachmentName: filename });
    }

    return new Response("Not found", { status: 404 });
  },
};
