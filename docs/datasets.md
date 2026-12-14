# Supply datasets locally

W2E article text and hydrated MiDe22 tweet text are intentionally absent from
this release, including fixtures, recordings, website downloads and Git history.
The original research data and outputs remain private. No automatic download,
hydration or permission request is performed by VectraFlow.

## W2E

Start with the [W2E authors' release](https://github.com/smutahoang/w2e), which
provides event information and article URLs. Obtain article content directly
from sources you are entitled to access and use, or use your own news records.
The public W2E release does not itself grant a licence to republish article text.

The existing `w2e_cuba` replay loader accepts a local JSON file containing an
`articles` array. Each article needs a unique string `id`, nonempty `text`, and
an ISO `published_at` timestamp. For example, using your own authored text:

```json
{"articles": [{"id": "my-article-1", "text": "Your locally supplied article text.", "published_at": "2020-01-01T00:00:00Z"}]}
```

```bash
mkdir -p local-data
# Save your locally prepared articles JSON as local-data/news.json.
export VECTRAFLOW_W2E_CAPTURE="$PWD/local-data/news.json"
python -m vectraflow.pipeline.studio --port 8081
```

The loader sorts by publication timestamp, then applies `offset` and `count`.
Supply enough rows for the selected slice, or edit those parameters and validate
again. The supplied profiles retain their original questions; alternative inputs
are not a reproduction of the original experiment. Source labels are not used
as model inputs. Keep data, endpoints and credentials out of Git.

The older watchlist API uses the same environment variable but requires a full
`watchlist.v1` capture with config/events/provenance, not just an articles array.
That API is optional; Studio authoring does not require a saved recording.

## MiDe22

Obtain IDs and annotations from the [MiDe22 authors' repository](https://github.com/metunlp/MiDe22)
and consult the [dataset paper](https://aclanthology.org/2024.lrec-main.986/).
The upstream release publishes IDs rather than tweet text. Acquire any post
content yourself using access permitted by the platform and content owners;
missing or deleted posts must not be reconstructed from this release.

Prepare a UTF-8 tab-separated file with at least `tweet_id` and `text` columns.
Use a TSV writer so embedded tabs, quotes and newlines are escaped correctly.
Preserve your chosen row order; the loader uses file order and the profile's
`offset` and `count`. It neither downloads posts nor reproduces the private
research preprocessing. Set a slice valid for the rows you actually obtained.

```bash
export VECTRAFLOW_MIDE_TSV="$PWD/local-data/mide.tsv"
python -m vectraflow.pipeline.studio --port 8081
```

These paths are set in the server process environment, not browser configuration.
Restart Studio after changing them. The legacy default paths remain recognized
for local compatibility, but contain no distributed text.

## Without these datasets

Studio startup, schema inspection, pipeline planning and configuration
import/export need neither dataset. The existing RSS/arXiv and Jetstream profiles
use their configured sources instead. Actual runs still need their configured
model capabilities. `python tools/verify_install.py` checks a fake filter execution
using temporary, explicitly synthetic protocol inputs with no network dataset or
model service. Tests use the same authored fixtures and do not read research text.

## Local recordings

Create recordings from your own authorized runs using the maintained recording
exporter. Set `STUDIO_RECORDINGS_DIR` to your own recording directory, or use
Studio's local JSON import. No original W2E/MiDe22 capture or manifest is bundled.
A recording always replays its captured question; it cannot run arbitrary edits.
