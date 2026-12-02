# DGAlert web demo

A single static page (`index.html`) for the live model. It has no build step and no dependencies
besides two Google Fonts.

Design: the Claude Design canvas "DGAlert redesign" (landing, scan, result), wired to the live API.

What it shows:
- **Landing page (`#/`):** the DGAlert wordmark, a feed of labelled example domains, how it works,
  the hyphen-trick story and headline numbers, with **Scan a domain** buttons into the app.
- **Scan (`#/scan`):** a domain box, a scoring step while the live model answers, then the result:
  - the verdict, the score as a large percentage and how clear-cut it is (close call, clear,
    very clear: the distance from the threshold);
  - the biggest push toward DGA and pull toward benign;
  - the score on a meter against the model's flag line (its threshold);
  - **Explainability:** a SHAP waterfall from the starting point through the five strongest
    features and the other ten combined to the final score, with a running score column;
  - **Stress test:** inserts one hyphen and rescans, side by side.
- **Scan a list (`#/batch`):** up to 25 domains through `/predict`, a tally and a CSV download.
- **Model report (`#/model`):** figures from the committed reports at `v3.0-final`, hard-coded in
  `MODEL_CARD` at the top of the script with their sources; update them if the model changes.
- **Live monitor (`#/monitor`):** the drift block of `/stats` (drift score, alert, recent scores
  against the reference).

## How it reaches the API

`vercel.json` rewrites `/api/*` to `https://dgalert.onrender.com/*`, so the browser only talks to the
Vercel domain and the API needs no CORS settings. The free Render instance sleeps when idle; the page
retries `/health` for up to two minutes and says so in the status pill.

Every check from this page is a real request, so it counts in `/stats` and in the drift window.

## Deploy on Vercel

1. Sign in at vercel.com with the GitHub account that owns the repo.
2. **Add New → Project**, import `Piranchall/DGAlert` (allow the Vercel GitHub app to access it).
3. Set **Root Directory** to `frontend`, **Framework Preset** to **Other**, and leave the build
   command empty.
4. **Deploy.** Later pushes to `main` redeploy it automatically.

Or from this folder with Node installed: `npx vercel --prod`.

## Try it locally

`npx vercel dev` in this folder serves the page with the same `/api` rewrite. Opening `index.html`
directly will not work, because the browser blocks calls from a file to the API.
