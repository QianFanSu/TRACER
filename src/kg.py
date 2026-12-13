from types import SimpleNamespace
from src.utils import get_llm_base_url, get_schema_path
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from src.api import context, digest

def query(engine, sparql):
    ctx = context()
    key = digest(sparql)
    if key in ctx.graph_queries:
        observation = ctx.graph_queries[key]
        return (observation['rows'], observation['error'])
    error = ''
    for attempt in range(3):
        try:
            request = urllib.request.Request(engine.url, urllib.parse.urlencode({'query': sparql, 'format': 'json'}).encode(), {'Accept': 'application/sparql-results+json', 'User-Agent': 'TRACEo1/1.0'})
            started = time.time()
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(request, timeout=30) as stream:
                headers = {k.lower(): v for (k, v) in stream.headers.items()}
                raw = json.loads(stream.read())
            rows = raw.get('results', {}).get('bindings', [])
            states = [v for (k, v) in headers.items() if 'sql-state' in k or 'sqlstate' in k]
            partial = [x for x in states if x not in ('00000', '0', '')]
            if partial:
                raise RuntimeError('Endpoint partial result SQL state ' + str(partial))
            if 'results' not in raw:
                raise ValueError('SELECT bindings missing in endpoint response')
            ctx.graph_queries[key] = {'sparql': sparql, 'rows': rows, 'error': None, 'head': raw.get('head', {}), 'elapsed_s': time.time() - started, 'headers': {k: v for (k, v) in headers.items() if 'sql' in k}}
            return (rows, None)
        except Exception as exc:
            error = type(exc).__name__ + ': ' + str(exc)[:240]
            if isinstance(exc, urllib.error.HTTPError):
                error += ' ' + exc.read(800).decode(errors='replace')
                if exc.code == 400:
                    break
            if attempt < 2:
                time.sleep(2)
    ctx.graph_queries[key] = {'sparql': sparql, 'rows': [], 'error': error}
    return ([], error)
import json, re, time, urllib.request, urllib.parse
from collections import defaultdict
from src.utils import get_freebase_sparql_url

class FreebaseEngine:

    def __init__(self, sparql_url: str=None):
        self.url = sparql_url or get_freebase_sparql_url()
        self.mid_to_label = {}

    def _query(self, sparql: str) -> tuple:
        from src.kg import query
        return query(self, sparql)

    def get_relations(self, mid: str, direction: str='forward') -> list:
        """查 Freebase MID 的所有关系"""
        if direction == 'forward':
            query = f'PREFIX ns: <http://rdf.freebase.com/ns/> SELECT DISTINCT ?relation WHERE {{ ns:{mid} ?relation ?x . }}'
        else:
            query = f'PREFIX ns: <http://rdf.freebase.com/ns/> SELECT DISTINCT ?relation WHERE {{ ?x ?relation ns:{mid} . }}'
        (bindings, _) = self._query(query)
        return [b['relation']['value'].replace('http://rdf.freebase.com/ns/', '') for b in bindings]

    def get_tails(self, mid: str, relation: str, direction: str='forward') -> list:
        """沿关系跳转获取尾部实体"""
        rel_str = relation
        if '/' in relation:
            rel_str = f'<{relation}>' if not relation.startswith('http') else f'<{relation}>'
        else:
            rel_str = f'ns:{relation}'
        if direction == 'forward':
            query = f'PREFIX ns: <http://rdf.freebase.com/ns/> SELECT ?tail WHERE {{ ns:{mid} {rel_str} ?tail . }}'
        else:
            query = f'PREFIX ns: <http://rdf.freebase.com/ns/> SELECT ?tail WHERE {{ ?tail {rel_str} ns:{mid} . }}'
        (bindings, _) = self._query(query)
        results = []
        for b in bindings:
            tail = b['tail']['value']
            if '/ns/' in str(tail):
                mid_id = tail.split('/ns/')[-1]
            elif tail.startswith('http://rdf.freebase.com/ns/'):
                mid_id = tail.replace('http://rdf.freebase.com/ns/', '')
            else:
                mid_id = tail
            if mid_id.startswith('m.'):
                results.append(mid_id)
        return results

    def _query_raw(self, sparql: str) -> tuple:
        """Agent3使用：返回 (bindings, error)"""
        return self._query(sparql)

    def get_label(self, mid: str) -> str:
        """Freebase MID → 英文标签"""
        if mid in self.mid_to_label:
            return self.mid_to_label[mid]
        query = f'PREFIX ns: <http://rdf.freebase.com/ns/> SELECT ?name WHERE {{ ns:{mid} ns:type.object.name ?name . FILTER (LANG(?name) = "en" || LANG(?name) = "") }}'
        (bindings, _) = self._query(query)
        if bindings:
            label = bindings[0]['name']['value']
            self.mid_to_label[mid] = label
            return label
        self.mid_to_label[mid] = mid
        return mid

    def extract_entities_from_sparql(self, sparql: str) -> dict:
        """从 SPARQL 语句中提取主题实体 MID"""
        mids = re.findall('ns:m\\.\\w+', sparql)
        entities = {}
        for m in mids[:5]:
            mid = m.replace('ns:', '')
            label = self.get_label(mid)
            entities[mid] = label
        return entities

    def extract_relations_from_sparql(self, sparql: str) -> list:
        """从 SPARQL 语句中提取关系名"""
        rels = re.findall('ns:([a-zA-Z_.]+)', sparql)
        relations = [r for r in rels if not r.startswith('m.')]
        return list(set(relations))

    def get_value_samples(self, mid: str, relation: str, direction: str='forward', limit: int=3) -> list:
        """获取实体某关系的字面量/非实体值样本（含格式）"""
        if '/' in relation:
            rel_str = f'<{relation}>'
        else:
            rel_str = f'ns:{relation}'
        if direction == 'forward':
            query = f'PREFIX ns: <http://rdf.freebase.com/ns/> SELECT ?v WHERE {{ ns:{mid} {rel_str} ?v . }} LIMIT {limit}'
        else:
            query = f'PREFIX ns: <http://rdf.freebase.com/ns/> SELECT ?v WHERE {{ ?v {rel_str} ns:{mid} . }} LIMIT {limit}'
        (bindings, _) = self._query(query)
        samples = []
        for b in bindings:
            val = b.get('v', {})
            value = val.get('value', '')
            val_type = val.get('type', '')
            if isinstance(value, str):
                if '/ns/' in value or value.startswith('http://rdf.freebase.com/ns/'):
                    tail_id = value.split('/ns/')[-1] if '/ns/' in value else value.replace('http://rdf.freebase.com/ns/', '')
                    if tail_id.startswith(('m.', 'g.')):
                        continue
            samples.append({'value': value, 'type': val_type, 'datatype': val.get('datatype', '')})
        return samples

    def get_relation_label(self, relation: str) -> str:
        """关系名 → 可读标签"""
        parts = relation.replace('http://rdf.freebase.com/ns/', '').split('.')
        if len(parts) >= 2:
            return parts[-1].replace('_', ' ')
        return relation.split('.')[-1] if '.' in relation else relation
