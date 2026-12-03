# Choro is Free — disclosure site (draft)

Static site for GitHub Pages: plain HTML/CSS, no build step, no external
resources.

- `index.html` — English
- `pt/index.html` — Portuguese (pt-BR)
- `style.css`, `favicon.svg`
- `paper/` — the English and Portuguese PDFs
- `artifacts/` — cleaned reproducibility artifacts (Apache-2.0); source: `../evidence/public/`
- `files/choro-is-free-artifacts.zip` — the same artifacts as one download
- `.nojekyll` — tells GitHub Pages to serve files as-is

Preview locally:

    python3 -m http.server -d site 8000   # then open http://localhost:8000

## Before publishing

- [x] Draft banner and TODO markers removed; group-call wording, timeline and
      release date (December 4, 2026) filled in.
- [x] PDFs in `paper/` (built from `overleaf/` and `overleaf-pt/` on Dec 3).
      Replace them if the final papers are rebuilt.
- [ ] Add an ePrint/arXiv link and venue to the BibTeX entry when available.
- [ ] Make the repo public and enable Pages (Settings → Pages → deploy from
      `main`, root).

## Deploying

Same setup as LINE-Break (`line-break-attack/line-break-attack.github.io`):
create a GitHub account or organization (e.g. `choro-is-free`), create a repo
named `<name>.github.io` in it, and push the contents of this folder to its
default branch. The site is then served at `https://<name>.github.io/`.
Push only after the embargo ends; a public repo is visible immediately.
