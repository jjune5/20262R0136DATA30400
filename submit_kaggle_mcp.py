"""Submit a prediction CSV to the course competition through Kaggle's MCP server and read back the public score.

MCP endpoint: https://www.kaggle.com/mcp (streamable HTTP, JSON-RPC). Tools used:
start_competition_submission_upload -> upload the file -> submit_to_competition -> search_competition_submissions.
The Kaggle API token is read from KAGGLE_API_TOKEN or from the private file written by `submit_kaggle.py --login`.
Only the prediction CSV (query ids and product ids) and a short description are sent.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
URL = 'https://www.kaggle.com/mcp'
COMPETITION = 'big-data-analysis-final-project-1'
FILENAME = '2023250160_final.csv'
TOKEN_FILE = Path.home() / 'SageMaker' / '.data304-kaggle' / 'credentials' / 'access_token'
HISTORY = ROOT / 'outputs' / 'kaggle'


def read_token():
    token = os.environ.get('KAGGLE_API_TOKEN', '').strip()
    if not token and TOKEN_FILE.is_file():
        token = TOKEN_FILE.read_text().strip()
    return token


class KaggleMCP:
    def __init__(self, token):
        self.token, self.session, self.next_id = token, None, 0

    def _post(self, body):
        headers = {'Content-Type': 'application/json', 'Accept': 'application/json, text/event-stream'}
        if self.token:
            headers['Authorization'] = 'Bearer ' + self.token
        if self.session:
            headers['Mcp-Session-Id'] = self.session
        request = urllib.request.Request(URL, data=json.dumps(body).encode(), headers=headers, method='POST')
        with urllib.request.urlopen(request, timeout=180) as response:
            self.session = response.headers.get('Mcp-Session-Id') or self.session
            return response.read().decode('utf-8', 'replace')

    def rpc(self, method, params=None, notify=False):
        body = {'jsonrpc': '2.0', 'method': method}
        if params is not None:
            body['params'] = params
        if notify:
            self._post(body)
            return None
        self.next_id += 1
        body['id'] = self.next_id
        raw = self._post(body)
        payload = None
        for line in raw.splitlines():  # server answers as an SSE stream: "data: {...}"
            if line.startswith('data:'):
                candidate = json.loads(line[5:].strip())
                if candidate.get('id') == body['id']:
                    payload = candidate
        if payload is None:
            payload = json.loads(raw)
        if 'error' in payload:
            raise RuntimeError(f"MCP error for {method}: {payload['error']}")
        return payload['result']

    def connect(self):
        info = self.rpc('initialize', {'protocolVersion': '2025-03-26', 'capabilities': {},
                                       'clientInfo': {'name': 'mcp-client', 'version': '1.0'}})
        self.rpc('notifications/initialized', notify=True)
        return info

    def call(self, tool, request):
        result = self.rpc('tools/call', {'name': tool, 'arguments': {'request': request}})
        text = '\n'.join(part.get('text', '') for part in result.get('content', []) if part.get('type') == 'text')
        if result.get('isError'):
            raise RuntimeError(f'{tool} failed: {text[:500]}')
        if result.get('structuredContent') is not None:
            return result['structuredContent']
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {'text': text}


def field(item, *names):
    """Kaggle answers use snake_case in some tools and camelCase in others."""
    for name in names:
        if item.get(name) not in (None, ''):
            return item[name]
    return None


def check_csv(path):
    with open(path, newline='', encoding='utf-8') as file:
        reader = csv.reader(file)
        header = next(reader)
        assert header == ['query_id'] + [f'item_id_{i}' for i in range(1, 11)], header
        rows = 0
        for row in reader:
            assert len(row) == 11 and len(set(row[1:])) == 10, f'bad row {rows + 1}'
            rows += 1
    assert rows == 19858, rows
    return rows


def find_submission(client, tag):
    listing = client.call('search_competition_submissions',
                          {'competitionName': COMPETITION, 'sortBy': 'Date', 'group': 'All', 'pageSize': 50})
    items = listing.get('submissions') or listing.get('results') or []
    for item in items:
        if tag in str(item.get('description', '')):
            return item
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', nargs='?', help='prediction file to submit')
    parser.add_argument('-m', '--message', default='', help='method name stored in the submission description')
    parser.add_argument('--list', action='store_true', help='only list my recent submissions')
    parser.add_argument('--wait', type=int, default=600, help='seconds to wait for the public score')
    args = parser.parse_args()

    token = read_token()
    if not token:
        sys.exit('No Kaggle token. Run `.venv/bin/python submit_kaggle.py --login` once (hidden prompt), '
                 'or export KAGGLE_API_TOKEN.')
    client = KaggleMCP(token)
    info = client.connect()
    print('MCP connected:', info.get('serverInfo'))
    if args.list:
        listing = client.call('search_competition_submissions',
                              {'competitionName': COMPETITION, 'sortBy': 'Date', 'group': 'All', 'pageSize': 50})
        for item in (listing.get('submissions') or listing.get('results') or []):
            print({k: item.get(k) for k in ('ref', 'date', 'description', 'status', 'public_score', 'file_name')})
        return

    path = Path(args.csv)
    rows = check_csv(path)
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    tag = 'sha256=' + digest[:16]
    HISTORY.mkdir(parents=True, exist_ok=True)
    receipt = HISTORY / (digest + '.json')
    record = json.loads(receipt.read_text()) if receipt.exists() else {}
    existing = find_submission(client, tag)
    if existing is None:
        if record.get('status') == 'submitted':
            sys.exit(f'{receipt} says this file was already uploaded but it is not in the listing yet; retry later.')
        start = client.call('start_competition_submission_upload',
                            {'competitionName': COMPETITION, 'contentLength': len(payload),
                             'lastModifiedEpochSeconds': int(path.stat().st_mtime), 'fileName': FILENAME})
        upload_url, blob = field(start, 'createUrl', 'create_url'), field(start, 'token')
        assert upload_url and blob, f'unexpected upload response keys: {sorted(start)}'
        put = urllib.request.Request(upload_url, data=payload, method='PUT',
                                     headers={'Content-Type': 'application/octet-stream'})
        with urllib.request.urlopen(put, timeout=300) as response:
            assert response.status in (200, 201), response.status
        description = f'{args.message or path.parent.name} | {tag}'
        answer = client.call('submit_to_competition', {'competitionName': COMPETITION, 'blobFileTokens': blob,
                                                       'submissionDescription': description})
        record = {'competition': COMPETITION, 'method': args.message, 'file': str(path), 'rows': rows,
                  'sha256': digest, 'status': 'submitted', 'response': answer}
        receipt.write_text(json.dumps(record, indent=2))
        print('submitted:', answer)
    else:
        print('this exact file was already submitted; reading its score')

    deadline = time.monotonic() + args.wait
    while True:
        item = find_submission(client, tag)
        if item:
            status = str(item.get('status', '')).upper().split('.')[-1]
            score = field(item, 'public_score', 'publicScore')
            if status == 'COMPLETE' and score not in (None, ''):
                record.update(status='COMPLETE', public_score=score, ref=item.get('ref'), date=str(item.get('date')))
                receipt.write_text(json.dumps(record, indent=2))
                print(f'PUBLIC SCORE {score} | {args.message} | {tag}')
                return
            if status in {'ERROR', 'FAILED', 'CANCELLED', 'CANCELED'}:
                record.update(status=status, error=field(item, 'error_description', 'errorDescription'))
                receipt.write_text(json.dumps(record, indent=2))
                sys.exit(f'Kaggle scoring status {status}: {record.get("error")}')
        if time.monotonic() >= deadline:
            sys.exit('score not available yet; run again with the same file to read it')
        time.sleep(10)


if __name__ == '__main__':
    main()
