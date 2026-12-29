# Hosting the CloudSecRAG V2.4 demo

The public demo can run on a static HTTPS host. It includes a local search index, example questions, saved results, model answers and AI evaluations. Anyone with access can read all embedded data. Custom searches use the browser’s keyword search. The local Python app offers full hybrid search separately.

## Preview a packaged site

From the project root, serve only the site directory on your machine.

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory reports/runs/v24/site
```

Open [the local preview](http://127.0.0.1:8000/). Select an example, open a citation, try a custom question and inspect **Benchmark**. Press Ctrl+C to stop. This preview exercises the HTML content security policy. The simple Python server does not apply the additional HTTP rules in `_headers`.

## Build a new site from source

Use the project’s Python environment and run the following commands from the project root. The new site directory must be absent. The first command writes a fresh offline HTML export.

```bash
python scripts/app_v24.py --export reports/runs/v24/app.html
python scripts/bundle_v24.py
```

The bundler compares the input with a fresh offline rendering from project data. It refuses edited or server-mode pages, symlink paths and existing output directories. Use `--out reports/runs/v24/site-next` to keep a previous site intact. Changes to the template or embedded data require a new export and bundle.

Only two files belong in the output directory.

| File | Purpose |
| --- | --- |
| `index.html` | Standalone app with a policy that allows the bundled script and stylesheet by hash and blocks background connections |
| `_headers` | HTTP rules for compatible hosts, covering cache revalidation, framing, permissions, referrer policy and content type handling |

## Prepare a public release

1. Inspect the exported page and embedded examples. Keep private review decisions, credentials, project sources, model weights and the parent run directory out of the upload. The bundler checks export integrity but cannot establish whether the underlying data are suitable for public release.
2. Use a static host with HTTPS or an object storage origin behind an HTTPS CDN. Select only the site directory as the publishing root. On a host without `_headers` support, configure the listed response headers through the host and serve just `index.html` as UTF-8 HTML.
3. Preserve the HTML bytes. Automatic minification, script injection and style rewriting can invalidate the hashes. Publish the HTML and corresponding headers together.
4. Verify the served response headers and repeat the preview checks over HTTPS. Inspect the browser console for policy errors. Custom searches should create no network requests. Following a documentation link takes the visitor to the external publication.

Building and previewing the site make no changes to any hosting account.
