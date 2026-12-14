"""Authored protocol test inputs, not datasets or recorded model evidence."""
import csv
import json
from pathlib import Path


def write_inputs(directory):
    """Generate local test files without reading research data or recordings."""
    from vectraflow.watchlist.schema import RunRequest
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    articles = [{'id': f'fixture:{i}', 'text': f'Synthetic protocol input {i}. Item {i} is an authored test value.',
                 'published_at': f'2020-01-01T00:{i // 60:02}:{i % 60:02}Z'} for i in range(100)]
    events = []
    # Hand-authored scores exercise insertion, displacement and stable membership.
    scores = [.6, .7, .9, .1, .8] + [.1] * 95
    eligible, previous, revision = [], [], 0
    for i, (article, score) in enumerate(zip(articles, scores)):
        events.append({'at_s': i * .2, 'type': 'article', 'data': {'article': article, 'arrival_elapsed_s': i * .2}})
        events.append({'at_s': i * .2, 'type': 'decision', 'data': {
            'article_id': article['id'], 'query_id': 'cuba-us', 'score': score,
            'outcome': 'eligible' if score >= .5 else 'ineligible', 'error_code': None,
            'processing_s': 0., 'arrival_to_emission_s': 0.}})
        if score >= .5:
            eligible.append((score, article['id']))
        items = [{'article_id': identity, 'score': value, 'rank': rank + 1}
                 for rank, (value, identity) in enumerate(sorted(eligible, reverse=True)[:3])]
        if items != previous:
            revision += 1
            events.append({'at_s': i * .2, 'type': 'ranking_update', 'data': {
                'query_id': 'cuba-us', 'revision': revision, 'items': items,
                'trigger_article_id': article['id'], 'before_source_eof': i < 99,
                'processing_s': 0., 'arrival_to_emission_s': 0.}})
            previous = items
    capture = directory / 'synthetic-watchlist.json'
    capture.write_text(json.dumps({'schema_version': 'watchlist.v1',
        'config': RunRequest().model_dump(exclude={'mode', 'replay_speed'}),
        'articles': articles, 'events': events,
        'provenance': {'capture_id': 'synthetic-protocol-fixture', 'synthetic_decisions': True,
                       'model': 'authored-test-values', 'execution': 'synthetic_fixture'}}) + '\n')
    mide = directory / 'synthetic-posts.tsv'
    with mide.open('w', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(['tweet_id', 'text'])
        writer.writerows((f'fixture-{i}', f'Synthetic protocol post {i}. This is an authored test input.') for i in range(6000))
    return capture, mide
