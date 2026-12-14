"""Build the complete public review site. Python standard library only; no inference."""
from __future__ import annotations

import gzip
import hashlib
import html
import importlib.util
import json
from pathlib import Path
import re
import shutil
import tempfile
from urllib.parse import urlparse

SITE = Path(__file__).resolve().parent
ROOT = SITE.parents[1]

NAVIGATION = (
    ('home', 'Overview', ''), ('arxiv', 'Research monitor', 'arxiv/'),
    ('get-started', 'Get started', 'get-started/'),
)


def project_header(prefix, current):
    links = ''.join(
        f'<a href="{prefix}{path}"' + (' aria-current="page"' if key == current else '')
        + f'>{label}</a>' for key, label, path in NAVIGATION)
    return (f'<header class="project-header page-width"><a class="project-brand" href="{prefix}">'
            f'<img src="{prefix}assets/mark.svg" width="30" height="30" alt="">'
            f'Vectra<span>Flow-D</span></a><nav aria-label="Project">{links}</nav></header>')


def project_footer(prefix):
    return (f'<footer class="project-footer page-width"><span>VectraFlow-D · Continuous semantic queries</span>'
            f'<a href="{prefix}data/">Data sources</a></footer>')


def public_styles(out):
    """Resolve the maintained CSS at build time, before a browser can paint.

    Each page requests one render-blocking stylesheet. Native Studio/watchlist
    source styles remain unchanged; only public build output is bundled.
    """
    shared = (ROOT / 'web/shared/styles.css').read_text()
    site = (SITE / 'src/assets/site.css').read_text()
    stable = ('\n:root {--sans:system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;}\n'
              'html {scrollbar-gutter:stable;-webkit-text-size-adjust:100%;text-size-adjust:100%;}\n')
    (out / 'assets/site.css').write_text('\n'.join([shared, site]) + stable)



def read(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def public_url(value):
    parsed = urlparse(value)
    if parsed.scheme != 'https' or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError('Publication links must be public HTTPS URLs')
    return html.escape(value, quote=True)


def paper_href(value):
    parsed = urlparse(value)
    if parsed.scheme or parsed.netloc:
        return public_url(value)
    root = (SITE / 'src').resolve()
    asset = (root / parsed.path).resolve()
    if not parsed.path or parsed.path.startswith('/') or not asset.is_relative_to(root) or not asset.is_file():
        raise ValueError('A relative whitepaper URL must identify an existing public site asset')
    return '{{SITE_PREFIX}}' + html.escape(value, quote=True)


def arxiv_assets(destination):
    source = SITE / 'data/arxiv'
    observations = read(source / 'observations.json')
    if (observations['schema_version'] != 'site.arxiv_observations.v1'
            or observations['complete_recording'] is not False
            or observations['cumulative_counts'] != {'arrivals': 782, 'decisions': 946, 'inference_errors': 0, 'ranking_updates': 39, 'windows': 0}
            or len(observations['rankings']) != 14):
        raise ValueError('Review the arXiv narrative before changing its published observations')
    target = destination / 'arxiv'
    target.mkdir(exist_ok=True)
    for name in ('observations.json', 'pipeline.json'):
        shutil.copyfile(source / name, target / name)
    migration = module('arxiv_authoring_migration', ROOT / 'src/vectraflow/pipeline/migrate.py')
    write_json(target / 'pipeline.v2.json', migration.convert_v1_shape(read(source / 'pipeline.json')))


def build(publication_path=None):
    publication = read(Path(publication_path) if publication_path else SITE / 'publication.json')
    code = public_url(publication['code_url'])
    code_ref = publication.get('code_ref', 'main')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', code_ref):
        raise ValueError('Release source ref must be a branch, tag or commit name')
    source_url = code + '/blob/' + code_ref
    continuous_prompts = f'<a href="{public_url(publication["continuous_prompts_url"])}">Continuous Prompts</a>'
    website = (f'<a href="{public_url(publication["website_url"])}">Project website</a>'
               if publication.get('website_url') else '')
    paper = (f'<a href="{paper_href(publication["paper_url"])}">Read the whitepaper</a>'
             if publication.get('paper_url') else
             '')
    authors = publication.get('authors', [])
    author_entries = []
    for author in authors:
        name = html.escape(author['name'])
        if author.get('url'):
            name = f'<a href="{public_url(author["url"])}">{name}</a>'
        author_entries.append(f'<li>{name}<span>{html.escape(author.get("affiliation", ""))}</span></li>')
    author_html = ''.join(author_entries)
    author_html = '<ul class="authors">' + author_html + '</ul>' if authors else (
        '<p class="muted">The confirmed author list, affiliations and author links '
        'will be added with the public manuscript.</p>')
    replacements = {'{{CODE_URL}}': code, '{{PAPER_LINK}}': paper,
                    '{{DOCS_URL}}': code + '/tree/' + code_ref + '/docs',
                    '{{SOURCE_URL}}': source_url, '{{CODE_REF}}': html.escape(code_ref),
                    '{{CONTINUOUS_PROMPTS_LINK}}': continuous_prompts,
                    '{{WEBSITE_LINK}}': website,
                    '{{AUTHORS}}': author_html,
                    '{{PUBLICATION_NOTE}}': html.escape(publication['publication_note']),
                    '{{REDISTRIBUTION_NOTE}}': html.escape(publication['redistribution_note'])}
    # A fresh staging tree makes removed assets disappear and keeps inputs intact.
    with tempfile.TemporaryDirectory(prefix='.build-', dir=SITE) as staging:
        out = Path(staging)
        for source in sorted((SITE / 'src').rglob('*')):
            if source.relative_to(SITE / 'src').parts[0] == 'examples' or source.name in {
                'news-public.css', 'viewer-public.css', 'viewer-public.js',
            }:
                continue
            if not source.is_file():
                continue
            target = out / source.relative_to(SITE / 'src')
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.suffix.lower() == '.pdf':
                shutil.copyfile(source, target)
                continue
            text = source.read_text()
            for key, value in replacements.items():
                text = text.replace(key, value)
            if source.suffix == '.html':
                relative = source.relative_to(SITE / 'src')
                current = 'home' if len(relative.parts) == 1 else relative.parts[0]
                prefix = './' if current == 'home' else '../'
                text = text.replace('{{PROJECT_HEADER}}', project_header(prefix, current))
                text = text.replace('{{PROJECT_FOOTER}}', project_footer(prefix))
                text = text.replace('{{SITE_PREFIX}}', prefix)
            target.write_text(text)
        (out / 'assets').mkdir(exist_ok=True)
        for name in ('mark.svg',):
            shutil.copyfile(ROOT / 'web/shared' / name, out / 'assets' / name)
        public_styles(out)
        arxiv_assets(out)
        if publication.get('unlisted'):
            for page in out.rglob('*.html'):
                page.write_text(page.read_text().replace(
                    '</head>', '<meta name="robots" content="noindex, nofollow"></head>'))
        # One authoritative manifest covers the final integrated assets.
        for nested in out.rglob('build-manifest.json'):
            nested.unlink()
        write_json(out / 'build-manifest.json', {
            'schema_version': 'vectraflow.public_site.v1', 'inference_requests': 0,
            'excluded_sources': ['W2E', 'MiDe22'],
            'publication': publication,
            'files': {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob('*')) if p.is_file()},
        })
        destination = SITE / 'dist'
        if destination.is_symlink():
            raise ValueError('Refusing to replace a symlink output directory')
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(out, destination)
    print(f'Public review site ready: {destination}')
    print('W2E and MiDe22 recordings excluded; review release links before publishing.')
    return destination


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publication', type=Path, help='Release publication JSON (defaults to web/site/publication.json)')
    args = parser.parse_args()
    build(args.publication)
