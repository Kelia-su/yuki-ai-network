# Yuki landing page

Static HTML pages, JavaScript and assets. No build step.

## Local preview

```bash
cd site
python -m http.server 8080
# open http://127.0.0.1:8080
```

## GitHub Pages

GitHub Pages branch deployment can only serve `/` or `/docs`, not `/site`. This
repository uses a small Actions workflow instead:

1. Merge the reviewed `site/` changes into `main`.
2. Repository **Settings → Pages**.
3. Source: **GitHub Actions** (not "Deploy from a branch").
4. Run the `pages` workflow, or push a change under `site/`.
5. The URL is the `page_url` shown by the deploy job,
   normally `https://<user>.github.io/<repo>/`.

Workflow: [`.github/workflows/pages.yml`](../.github/workflows/pages.yml).

## Standalone hosting

The Pages workflow publishes only to GitHub Pages. It does not update a
separately hosted copy of `yukiainetwork.com`. Confirm the actual host and
document root with the site operator before deploying. The paths below are
examples, not a production configuration.

Caddy:

```caddy
yuki.example.com {
    root * /srv/yuki-site
    file_server
}
```

Nginx:

```nginx
server {
    listen 443 ssl http2;
    server_name yuki.example.com;
    root /srv/yuki-site;
    index index.html;
    location / { try_files $uri $uri/ =404; }
}
```

Publish the complete contents of `site/` from the same commit as the successful
Pages deployment, including the dashboard, explorer, scripts and `assets/`.
Compare the public home and dashboard pages on both hosts: check the audit
status, the Quickstart step count and the copied wheel URL. Confirm that the
scripts and assets load before declaring the sites in sync.

## Links

The page uses absolute GitHub links so it works both on Pages and on a standalone
domain. If the repository is forked, update the `github.com/Kelia-su/yuki-ai-network`
links in `index.html`.

## Scope

This is a project introduction, not a token sale page. Keep the honest-boundary
section: test YUKI has no value, the coordinator is centralized, and replay proves
reproduction rather than convergence.
