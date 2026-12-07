# SPDX-License-Identifier: MIT
"""Create a Zenodo deposit for a release tag and publish it, printing the DOI.

Zenodo's GitHub integration needs a one-time toggle in the Zenodo web interface. When that
is not available, this script performs the same deposit through the Zenodo API.

    $env:ZENODO_TOKEN = '<personal access token with deposit:write>'
    python scripts/zenodo_deposit.py --tag v1.0.0

Use --sandbox to exercise the flow against sandbox.zenodo.org, and --dry-run to print the
metadata that would be sent without contacting Zenodo.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = 'https://github.com/Cybermatics-prog/fedbrain-federated-brain-network'


def metadata(tag: str) -> dict:
    source = json.loads((ROOT / '.zenodo.json').read_text(encoding='utf-8'))
    return {
        'metadata': {
            'title': source['title'],
            'upload_type': source.get('upload_type', 'software'),
            'description': source['description'],
            'creators': source['creators'],
            'access_right': source.get('access_right', 'open'),
            'license': source.get('license', 'MIT'),
            'keywords': source.get('keywords', []),
            'language': source.get('language', 'eng'),
            'version': tag.lstrip('v'),
            'related_identifiers': [{
                'identifier': f'{REPO}/tree/{tag}',
                'relation': 'isSupplementTo',
                'scheme': 'url',
            }],
        }
    }



def discard_open_drafts(token: str, base: str, title: str) -> int:
    """Remove unpublished drafts left over from an interrupted run."""
    listing = call(f'{base}/api/deposit/depositions?size=100', token)
    removed = 0
    for item in listing if isinstance(listing, list) else []:
        if item.get('submitted'):
            continue
        item_title = item.get('title') or item.get('metadata', {}).get('title')
        if item_title == title:
            call(f"{base}/api/deposit/depositions/{item['id']}", token, method='DELETE')
            removed += 1
    return removed


def call(url: str, token: str, method: str = 'GET', payload: dict | None = None,
         data: bytes | None = None, content_type: str = 'application/json') -> dict:
    headers = {'Authorization': f'Bearer {token}', 'User-Agent': 'fedbrain-zenodo'}
    body = None
    if payload is not None:
        body = json.dumps(payload).encode('utf-8')
        headers['Content-Type'] = content_type
    elif data is not None:
        body = data
        headers['Content-Type'] = content_type
    request = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode('utf-8'))
    except urllib.error.HTTPError as error:
        detail = error.read().decode('utf-8', 'replace')[:500]
        raise SystemExit(f'Zenodo API error {error.code}: {detail}') from error


def archive(tag: str) -> bytes:
    result = subprocess.run(['git', 'archive', '--format=tar.gz', '--prefix=fedbrain-v1.0.0/',
                             tag], cwd=ROOT, capture_output=True)
    if result.returncode != 0:
        raise SystemExit(f'git archive failed: {result.stderr.decode("utf-8", "replace")}')
    return result.stdout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='v1.0.0')
    parser.add_argument('--sandbox', action='store_true', help='use sandbox.zenodo.org')
    parser.add_argument('--dry-run', action='store_true', help='print metadata and stop')
    args = parser.parse_args()

    payload = metadata(args.tag)
    if args.dry_run:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    token = os.environ.get('ZENODO_TOKEN', '').strip()
    if not token:
        raise SystemExit('Set ZENODO_TOKEN to a personal access token with deposit:write.')
    base = 'https://sandbox.zenodo.org' if args.sandbox else 'https://zenodo.org'

    discarded = discard_open_drafts(token, base, payload['metadata']['title'])
    if discarded:
        print(f'removed {discarded} unpublished draft(s) from an earlier attempt', flush=True)
    print('creating deposition ...', flush=True)
    deposition = call(f'{base}/api/deposit/depositions', token, method='POST', payload={})
    deposition_id = deposition['id']
    bucket = deposition['links']['bucket']

    print('uploading archive ...', flush=True)
    blob = archive(args.tag)
    name = f'fedbrain-{args.tag}.tar.gz'
    call(f'{bucket}/{name}', token, method='PUT', data=blob,
         content_type='application/octet-stream')

    print('setting metadata ...', flush=True)
    call(f'{base}/api/deposit/depositions/{deposition_id}', token, method='PUT', payload=payload)

    print('publishing ...', flush=True)
    published = call(f'{base}/api/deposit/depositions/{deposition_id}/actions/publish',
                     token, method='POST', payload={})
    doi = published.get('doi') or published.get('metadata', {}).get('doi')
    print(json.dumps({'deposition': deposition_id, 'doi': doi,
                      'url': published.get('links', {}).get('html')}, indent=2))
    print('\nAdd this DOI to CITATION.cff (field doi) and to the README archiving section.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
