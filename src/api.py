"""OpenAI-compatible requests and in-memory per-question usage accounting."""
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
import urllib.error
import urllib.request
from src.utils import get_llm_base_url

STATE = None


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def set_context():
    global STATE
    STATE = SimpleNamespace(calls=[], graph_queries={})


def context():
    if STATE is None:
        raise RuntimeError('Initialize the question context before inference')
    return STATE


class LoggedOpenAI:
    def __init__(self, api_key, base_url=None, **kwargs):
        self.api_key = api_key
        self.url = (base_url or get_llm_base_url()).rstrip('/') + '/chat/completions'
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **payload):
        for attempt in range(3):
            try:
                request = urllib.request.Request(self.url, json.dumps(payload).encode(), {
                    'Content-Type': 'application/json', 'Authorization': 'Bearer ' + self.api_key})
                with urllib.request.urlopen(request, timeout=150) as stream:
                    response = json.loads(stream.read())
                if not response.get('choices'):
                    raise ValueError('API response has no choices')
                context().calls.append({'usage': response.get('usage', {})})
                return self.response(response)
            except Exception as exc:
                if isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 402, 403):
                    raise RuntimeError('API authorization/balance failure HTTP ' + str(exc.code)) from None
                if attempt == 2:
                    raise RuntimeError('API failed after transport retries: ' + type(exc).__name__) from None
                time.sleep(2 ** attempt)

    @staticmethod
    def response(raw):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=c['message'].get('content') or ''), finish_reason=c.get('finish_reason'))
            for c in raw['choices']], usage=SimpleNamespace(**raw.get('usage', {})), model=raw.get('model'))
