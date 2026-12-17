# Public VectraFlow-D website

The public site contains the project overview, an arXiv research monitor, local installation instructions and data credits. Header navigation is internal; the homepage resource row links to the paper, code and documentation. Authors appear once below the introduction. `/about/` redirects to `/data/`.

## Build and review

From a source checkout, with Python 3.10+:

```bash
python3 web/site/build.py
python3 -m http.server 8082 --bind 127.0.0.1 --directory web/site/dist
```

On Oscar, builds, servers and browser tests require an approved Slurm job. `web/site/qa.py` runs the static and browser acceptance checks. Generated previews, screenshots and ZIP archives are ignored local outputs. The build needs only the Python standard library; it calls no inference service.

The build replaces only its own `dist/` directory from a fresh staging tree and emits a deterministic SHA-256 manifest. Relative navigation supports GitHub Pages project paths and a standalone review ZIP. `publication.json` controls release links, author names and noindex metadata. Missing whitepaper URLs produce no placeholder link. No deployment is performed by building.

## Public data boundary

W2E news and all eight W2E/MiDe22 operator recordings are excluded from the public build, including JSON downloads, recording manifests, gallery metadata and any setup inputs containing news records. Original research recordings remain unchanged in the private workspace. Example configurations and loaders remain in `examples/pipelines/` and the runtime. The build does not invoke the news or Studio replay builders. Old generated files disappear when rebuilding.

The research monitor uses `site.arxiv_observations.v1`: a partial retained history, not a complete replay. Fourteen retained ranking updates and selected decision observations are derived from `web/site/data/arxiv/`. Cumulative counts are distinct from retained events. Exact sequences, source times, model identity, source hashes and shutdown evidence are preserved. No missing events are inferred. Host diagnostics are not shipped.

arXiv titles, abstracts and identifiers are descriptive metadata under CC0 1.0; paper PDFs and full text are not shipped. See [arXiv API terms](https://info.arxiv.org/help/api/tou.html). [W2E](https://github.com/smutahoang/w2e) publishes article links without a grant for republishing text; [MiDe22](https://github.com/metunlp/MiDe22) publishes tweet IDs rather than post content. W2E/MiDe22 text and recordings are intentionally excluded from both the public source repository and the website. Users obtain and supply datasets separately as described in [dataset setup](../../docs/datasets.md).

## Verification

`qa.py` checks deterministic rebuilds, stale asset removal, hashes, local links, excluded content, preserved arXiv evidence and migrated pipeline configuration. Browser checks cover public navigation, the old About redirect, research revisions, inspection, downloads and mobile layouts under `/vectraflow-d/`, rejecting remote asset and API requests. Screenshots and a deterministic review ZIP are retained with its receipt.

The overview's whitepaper link points to the canonical [arXiv abstract page](https://arxiv.org/abs/2612.25349). The public build ships no W2E or hydrated MiDe22 assets.
