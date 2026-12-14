# Data-free release boundary

W2E article content and hydrated MiDe22 tweet content are intentionally not
part of the public release. Do not add them to source files, test fixtures,
recordings, website assets, archives or Git history. Example configurations,
loaders and dataset acquisition instructions remain public. Originals and prior
recordings are preserved in the private research workspace, without rewriting
their content, scores or provenance.

`release/excluded-content.json` lists the previously distributed text-bearing
paths. `.gitignore` keeps local dataset and recording inputs out of normal adds.
The list is an enforceable boundary, not an exhaustive detector of renamed copies.
The private release audit also compares normalized content fingerprints across
source, compressed artifacts and reachable history. No source text or credential
is written to its reports.

## Prepare a release without inherited text

Deleting files in a new commit does not remove their earlier blobs. A normal
merge or pull request into the old history therefore cannot establish this
boundary. Preserve the old repository privately, then export a new release root:

```bash
python tools/export_release.py --output /path/to/new-empty-release --init-git
cd /path/to/new-empty-release
python tools/check_release.py --history
```

The exporter copies only release source files, honors the exclusion policy,
omits generated artifacts and private directories, and initializes a single
root commit when requested. It never rewrites a remote or modifies the source
repository. Only publish from the clean repository; do not merge or push old
branches or tags into it. Audit the generated source archive and website ZIP too.
There is no wheel or PyPI package in this source-only release.

## Existing hosted copies

Replacing a branch does not by itself remove other branches, tags, pull-request
refs, release attachments, Actions artifacts, previous Pages deployments or
copies in clones/caches/forks. Before treating an existing host as clean, review
and remove affected hosted artifacts and references through its administration
controls. Host-retained cached or pull-request objects may require GitHub Support.
These remote operations require authenticated access and a separate concrete
publication/history-change review. Local checks cannot establish their absence.

## Verification

Run `python tools/verify_install.py`, the backend tests, public-site browser QA,
and `python tools/check_release.py --history` from the clean export. The install
checker creates temporary authored protocol inputs and executes the existing
fake filter profile; it needs neither external datasets nor model weights.
The private corpus is used only for exclusion checks, never runtime fallback.
