# Choro is Free — disclosure site (draft)

Static site for GitHub Pages: plain HTML/CSS, no build step, no external
resources.

- `index.html` — English
- `pt/index.html` — Portuguese (pt-BR)
- `style.css`, `favicon.svg`
- `paper/` — put `choro-is-free.pdf` and `choro-is-free-pt.pdf` here at release
- `.nojekyll` — tells GitHub Pages to serve files as-is

Preview locally:

    python3 -m http.server -d site 8000   # then open http://localhost:8000

## Before publishing

- [ ] Remove the `.draft-banner` div and every `.todo` span from both pages
      (`grep -n todo site/index.html site/pt/index.html`).
- [ ] Revise the group-call wording (table, "service operator" card,
      "what you can do") to match the final paper.
- [ ] Fill in the release date and the version 4 / fix status.
- [ ] Add both PDFs under `paper/` and the ePrint/arXiv link; complete the
      BibTeX entry.
- [ ] Check the artifacts link is the final one.

## Deploying

Same setup as LINE-Break (`line-break-attack/line-break-attack.github.io`):
create a GitHub account or organization (e.g. `choro-is-free`), create a repo
named `<name>.github.io` in it, and push the contents of this folder to its
default branch. The site is then served at `https://<name>.github.io/`.
Push only after the embargo ends; a public repo is visible immediately.
