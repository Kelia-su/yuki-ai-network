# Yuki landing page

Single static HTML file with inline CSS. No build step, no external fonts, no JavaScript.

## Local preview

```bash
cd site
python -m http.server 8080
# open http://127.0.0.1:8080
```

## GitHub Pages

1. Push `site/index.html` to `main`.
2. Repository **Settings → Pages**.
3. Source: **Deploy from a branch**.
4. Branch: `main`, folder: `/site`.
5. Save; the page appears at `https://<user>.github.io/<repo>/`.

## VPS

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

Copy `site/index.html` to `/srv/yuki-site/index.html`.

## Links

The page uses absolute GitHub links so it works both on Pages and on a standalone
domain. If the repository is forked, update the `github.com/Kelia-su/yuki-ai-network`
links in `index.html`.

## Scope

This is a project introduction, not a token sale page. Keep the honest-boundary
section: test YUKI has no value, the coordinator is centralized, and replay proves
reproduction rather than convergence.
