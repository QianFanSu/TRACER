"""Runtime paths, the shared embedding model, and token accounting."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = None


def dataset():
    name = os.environ.get('TRACER_DATASET', 'cwq').lower()
    if name not in ('cwq', 'webqsp', 'grailqa'):
        raise ValueError('Choose cwq, webqsp or grailqa')
    return name


def is_grailqa():
    return dataset() == 'grailqa'


def required_env(name):
    value = os.environ.get(name, '').strip()
    if not value:
        raise ValueError('Set ' + name + ' before inference')
    return value


def get_llm_base_url():
    return required_env('TRACER_API_BASE').rstrip('/')


def get_freebase_sparql_url():
    return required_env('FREEBASE_SPARQL_URL')


def get_project_root():
    return ROOT


def get_bge_model_path():
    return os.environ.get('TRACER_BGE_MODEL', str(ROOT / 'models/bge-large-en-v1.5'))


def get_default_cases_path():
    return os.environ.get('TRACER_TINC_CASES_PATH', str(ROOT / 'outputs' / dataset() / 'TINC.json'))


def get_tinc_cache_dir():
    return os.environ.get('TRACER_TINC_CACHE_DIR', str(Path(get_default_cases_path()).parent / '.cache'))


def get_schema_path():
    return Path(os.environ.get('TRACER_SCHEMA_PATH', str(Path(__file__).with_name('schema.json'))))


class Encoder:
    def __init__(self, model):
        self.model = model

    def encode(self, *args, **kwargs):
        kwargs.setdefault('show_progress_bar', False)
        return self.model.encode(*args, **kwargs)


def get_model():
    global MODEL
    if MODEL is None:
        from sentence_transformers import SentenceTransformer
        MODEL = Encoder(SentenceTransformer(get_bge_model_path()))
    return MODEL


def phase_usage(records):
    calls = [c for row in records for c in row.get('runtime', {}).get('llm_calls', [])]
    return {'input_tokens': sum(c.get('usage', {}).get('prompt_tokens', 0) for c in calls),
        'output_tokens': sum(c.get('usage', {}).get('completion_tokens', 0) for c in calls),
        'total_tokens': sum(c.get('usage', {}).get('total_tokens', 0) for c in calls),
        'calls': len(calls)}


def usage_summary(agent1, agent3):
    result = {'agent1': phase_usage(agent1), 'agent2_and_agent3': phase_usage(agent3)}
    result['total'] = {key: sum(x[key] for x in result.values())
        for key in ('input_tokens', 'output_tokens', 'total_tokens', 'calls')}
    return result


TOKEN_USAGE_KEYS = ('input', 'output', 'total', 'calls')

def empty_token_usage() -> dict:
    return {key: 0 for key in TOKEN_USAGE_KEYS}

def normalize_token_usage(token_usage) -> dict:
    normalized = empty_token_usage()
    if not token_usage:
        return normalized
    for key in TOKEN_USAGE_KEYS:
        normalized[key] = int(token_usage.get(key, 0) or 0)
    return normalized

def extract_token_usage(response) -> dict:
    usage = getattr(response, 'usage', None)
    if usage is None:
        data = empty_token_usage()
        data['calls'] = 1
        return data
    if isinstance(usage, dict):
        return {'input': int(usage.get('prompt_tokens', usage.get('input_tokens', 0)) or 0), 'output': int(usage.get('completion_tokens', usage.get('output_tokens', 0)) or 0), 'total': int(usage.get('total_tokens', 0) or 0), 'calls': 1}
    return {'input': int(getattr(usage, 'prompt_tokens', 0) or 0), 'output': int(getattr(usage, 'completion_tokens', 0) or 0), 'total': int(getattr(usage, 'total_tokens', 0) or 0), 'calls': 1}

class TokenUsageTracker:

    def __init__(self):
        self._usage = empty_token_usage()

    def add_usage(self, token_usage) -> None:
        token_usage = normalize_token_usage(token_usage)
        for key in TOKEN_USAGE_KEYS:
            self._usage[key] += token_usage[key]

    def add_response(self, response) -> None:
        self.add_usage(extract_token_usage(response))

    def as_dict(self) -> dict:
        return dict(self._usage)

def record_response_usage(tracker: TokenUsageTracker | None, response) -> None:
    if tracker is not None:
        tracker.add_response(response)

def merge_token_usage_dicts(usages) -> dict:
    merged = empty_token_usage()
    for usage in usages:
        normalized = normalize_token_usage(usage)
        for key in TOKEN_USAGE_KEYS:
            merged[key] += normalized[key]
    return merged

def summarize_token_usage(usages, sample_count: int=0) -> dict:
    usage_list = [normalize_token_usage(usage) for usage in usages]
    total = merge_token_usage_dicts(usage_list)
    count = int(sample_count or len(usage_list) or 0)
    average = {key: round(total[key] / count, 4) if count else 0 for key in TOKEN_USAGE_KEYS}
    return {'samples': count, 'total': total, 'average_per_sample': average}

def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
