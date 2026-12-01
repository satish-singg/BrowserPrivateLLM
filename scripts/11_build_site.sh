#!/usr/bin/env bash
# 11_build_site.sh - assembles the static site published at https://quantum-rishi.in on Cloudflare Pages
# (the CI workflow deploy.yml runs it), in build/site/:
#   _headers, _redirects           response headers (security policy, cross-origin isolation); old /app/ links
#                                  forwarded to /
#   index.html, *.mjs, style.css,  the app (app/ of the repository), at the root of the site
#   og.png
#   build/engine_scalar.wasm       the engines the app loads (engine_simd_mt.wasm: the threaded one, on a
#   build/engine_simd.wasm         shared memory, with app/engine_thread.mjs for its helper threads)
#   build/engine_simd_mt.wasm
#   manifest.json                  SHA-256 and size of every file, and the source commit
#   .nojekyll                      serve the files as they are
# The site is rebuilt from scratch every time, so it is always the current source (nothing to resume).
#   bash scripts/11_build_site.sh               build it
#   bash scripts/11_build_site.sh --path devustad
#                                               build it to be served under /devustad/ (the development site:
#                                               not indexed by search engines, "(dev)" in its title); deploy.yml
#                                               places it inside the main site's build
#   bash scripts/11_build_site.sh --serve 8090  build it and preview it at http://127.0.0.1:8090/ with a plain
#                                               static server (it ignores _headers and _redirects)
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
bpl_log_start 11_build_site
SERVE=""; SUBPATH=""
while (($#)); do
  case "$1" in
    --serve) SERVE="$2"; shift 2 ;;
    --path) SUBPATH="$2"; shift 2
            [[ "$SUBPATH" =~ ^[a-z0-9-]+$ ]] || { echo "[11_build_site] --path takes one lowercase path segment, got '$SUBPATH'"; exit 1; } ;;
    *) echo "[11_build_site] unknown argument $1"; exit 1 ;;
  esac
done
bash "$BPL_ROOT/scripts/03_build_engine.sh" | tail -1
SITE="$BPL_BUILD/site"
rm -rf "$SITE"
mkdir -p "$SITE/build"
cp -R "$BPL_ROOT/app/." "$SITE/"          # the app at the root of the site, its engines in build/ next to it
# In the repository the engines are at ../build/ from app/; on the site they sit next to the app, so the
# worker asks for ./build/ (which also works when the site is served under a path such as /devustad/)
sed -i.bak -e 's#new URL(`\.\./build/engine_#new URL(`./build/engine_#' "$SITE/worker.mjs" && rm -f "$SITE/worker.mjs.bak"
grep -q 'new URL(`./build/engine_' "$SITE/worker.mjs" || { echo "[11_build_site] FAILED: could not point the worker at ./build/"; exit 1; }
cp "$BPL_BUILD/engine_scalar.wasm" "$BPL_BUILD/engine_simd.wasm" "$BPL_BUILD/engine_simd_mt.wasm" "$SITE/build/"
cp "$BPL_ROOT/tools/pages/_headers" "$BPL_ROOT/tools/pages/_redirects" "$SITE/"
touch "$SITE/.nojekyll"
COMMIT="$(git -C "$BPL_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
# the page asks for this build's style and script by version, so no cache can hand it an older one
V="${COMMIT:0:12}"
sed -i.bak -e "s#href=\"style.css\"#href=\"style.css?v=$V\"#" -e "s#src=\"main.mjs\"#src=\"main.mjs?v=$V\"#" "$SITE/index.html" && rm -f "$SITE/index.html.bak"
grep -q "style.css?v=$V" "$SITE/index.html" && grep -q "main.mjs?v=$V" "$SITE/index.html" || { echo "[11_build_site] FAILED: could not version style.css and main.mjs in index.html"; exit 1; }
if [[ -n "$SUBPATH" ]]; then
  # the development site: kept out of search results, marked in the tab title
  sed -i.bak -e 's#<head>#<head>\n  <meta name="robots" content="noindex, nofollow">#' -e 's#<title>\([^<]*\)</title>#<title>\1 (dev)</title>#' "$SITE/index.html" && rm -f "$SITE/index.html.bak"
  grep -q 'name="robots" content="noindex' "$SITE/index.html" && grep -q '(dev)</title>' "$SITE/index.html" || { echo "[11_build_site] FAILED: could not mark the development site"; exit 1; }
  rm -f "$SITE/_headers" "$SITE/_redirects"     # the main site's own apply to the whole domain
fi
python3 - "$SITE" "$COMMIT" <<'PY'
import hashlib, json, os, sys
site, commit = sys.argv[1], sys.argv[2]
files = {}
for d, _, names in os.walk(site):
    for n in sorted(names):
        p = os.path.join(d, n)
        rel = os.path.relpath(p, site)
        if rel == "manifest.json":
            continue
        b = open(p, "rb").read()
        files[rel] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
json.dump({"commit": commit, "files": dict(sorted(files.items()))}, open(os.path.join(site, "manifest.json"), "w"), indent=1)
print(f"[11_build_site] {len(files)} files, {sum(f['bytes'] for f in files.values()) / 2**20:.1f} MiB, commit {commit[:12]}")
PY
echo "[11_build_site] Finished: the site is in $SITE"
if [[ -n "$SERVE" ]]; then
  echo "[11_build_site] Previewing at http://127.0.0.1:$SERVE/ (Ctrl+C to stop)"
  python3 -m http.server "$SERVE" --bind 127.0.0.1 --directory "$SITE"
fi
