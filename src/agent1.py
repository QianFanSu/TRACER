from types import SimpleNamespace
from src.utils import is_grailqa, get_llm_base_url, get_schema_path
import json, re, os, logging, time, random
from datetime import datetime
from pathlib import Path
import torch
from src.api import LoggedOpenAI as OpenAI
from difflib import SequenceMatcher
from src.kg import FreebaseEngine
from src.utils import get_bge_model_path, get_tinc_cache_dir, get_default_cases_path
from src.utils import TokenUsageTracker, record_response_usage, summarize_token_usage, write_json
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('TRACER.Agent1')
DEFAULT_BGE_MODEL_PATH = get_bge_model_path()
DEFAULT_TINC_CACHE_DIR = get_tinc_cache_dir()
_bge_model = None
_state = SimpleNamespace()

def _openai_compat_base_url() -> str:
    return get_llm_base_url()

def _normalize_mid(value: str) -> str:
    value = str(value or '').strip()
    value = value.replace('http://rdf.freebase.com/ns/', '')
    value = value.replace('ns:', '')
    return value if value.startswith(('m.', 'g.')) else ''

def _resolve_bge_device() -> str:
    requested = os.environ.get('TRACER_BGE_DEVICE', '').strip().lower()
    if requested:
        return requested
    return 'cuda' if torch.cuda.is_available() else 'cpu'

def _get_bge():
    from src.utils import get_model
    return get_model()
_GENERIC = {'http', 'type.object', 'common.topic', 'kg.object', 'dataworld', 'rdf-syntax', 'rdf-schema', 'w3.org', 'rdf.freebase.com/key'}
_NOISY_REL_PREFIXES = ('type.', 'freebase.', 'common.', 'user.', 'base.yupgrade', 'base.ontologies', 'base.type_ontology', 'base.schemastaging')
_GENERIC_OBJECT_LABELS = {'country', 'person', 'people', 'location', 'place', 'city', 'state', 'province', 'continent', 'language', 'film', 'movie', 'television series', 'tv series', 'book', 'organization', 'company', 'sports team', 'award', 'athlete'}

def _rel_to_text(rel: str) -> str:
    parts = rel.split('.')
    seen = []
    for p in parts:
        if p not in seen:
            seen.append(p)
    return ' '.join(seen).replace('_', ' ')

def _unique_str(values: list) -> list:
    out = []
    seen = set()
    for value in values:
        value = str(value or '').strip()
        if not value or value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out

def _tokenize_signal(text: str) -> set:
    stopwords = {'what', 'which', 'where', 'when', 'who', 'whom', 'whose', 'does', 'did', 'the', 'and', 'with', 'that', 'this', 'from', 'into', 'have', 'has', 'been', 'are', 'was', 'were', 'for', 'its', 'his', 'her', 'their', 'same', 'name', 'unit', 'uses', 'used', 'using', 'also', 'all'}
    tokens = re.findall('[a-z0-9]+', str(text or '').lower().replace('_', ' '))
    return {t for t in tokens if len(t) > 2 and t not in stopwords}

def _question_feature_profile(question: str) -> dict:
    q = str(question or '').lower()
    features = {'count': bool(re.search('\\bhow many\\b|\\bnumber of\\b|\\bcount\\b', q)), 'argmax': any((k in q for k in ('largest', 'biggest', 'highest', 'most recent', 'latest', 'maximum', 'longest', 'newest'))), 'argmin': any((k in q for k in ('smallest', 'lowest', 'earliest', 'oldest', 'minimum', 'shortest'))), 'comparative': any((k in q for k in ('greater than', 'less than', 'at least', 'at most', 'more than', 'fewer than', 'before', 'after'))), 'multi_constraint': q.startswith(('whose ', 'which ', 'what ', 'who ')) and any((k in q for k in (' that ', ' whose ', ' with ', ' by ', ' from '))) or any((k in q for k in (' whose ', ' that ', ' which ', ' same ', ' include ', ' includes ', ' associated with ', ' part of ', ' followed by ')))}
    features['operators'] = [k for k in ('count', 'argmax', 'argmin', 'comparative') if features.get(k)]
    if not features['operators']:
        features['operators'] = ['none']
    features['terms'] = []
    for (key, enabled) in features.items():
        if isinstance(enabled, bool) and enabled:
            features['terms'].append(key)
    return features

def _case_operator_terms(case: dict) -> set:
    profile = case.get('graph_profile') or case.get('graph_signature') or {}
    operator = profile.get('operator') or {}
    terms = set()
    function = str(profile.get('function') or operator.get('function') or 'none').lower()
    if function:
        terms.add(function)
    for key in ('count', 'argmax', 'argmin', 'comparative'):
        if operator.get(key) is True:
            terms.add(key)
    for term in profile.get('path_operator_terms', []) or []:
        if term:
            terms.add(str(term).lower())
    return terms or {'none'}

def _relation_domain(rel: str) -> str:
    rel = str(rel or '').strip()
    if rel.startswith(('m.', 'g.')) or '.' not in rel:
        return ''
    domain = rel.split('.', 1)[0]
    if domain in {'type', 'common', 'freebase', 'kg', 'dataworld', 'rdf-syntax', 'rdf-schema'}:
        return ''
    return domain

def _relation_type(rel: str) -> str:
    rel = str(rel or '').strip()
    if rel.startswith(('m.', 'g.')):
        return ''
    parts = rel.split('.')
    if len(parts) < 2:
        return ''
    if parts[0] in {'type', 'common', 'freebase', 'kg', 'dataworld', 'rdf-syntax', 'rdf-schema'}:
        return ''
    if parts[1] in {'object', 'topic'}:
        return ''
    return '.'.join(parts[:2])

def _bge_match(query_text: str, candidate_texts: list) -> list:
    if not candidate_texts:
        return []
    model = _get_bge()
    from sentence_transformers import util
    q_emb = model.encode(query_text, convert_to_tensor=True)
    c_embs = model.encode(candidate_texts, convert_to_tensor=True)
    scores = util.cos_sim(q_emb, c_embs)[0]
    scored = sorted(zip(candidate_texts, scores.tolist()), key=lambda x: x[1], reverse=True)
    return scored

def _merge_retrieved_cases(*case_lists, limit: int=8) -> list:
    merged = []
    seen = set()
    for cases in case_lists:
        for case in cases or []:
            key = case.get('grailqa_qid') or case.get('qid') or case.get('question') or case.get('skeleton')
            if not key:
                key = json.dumps(case.get('graph_signature') or case.get('graph_profile') or {}, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            merged.append(case)
            if len(merged) >= limit:
                return merged
    return merged

def get_label_robust(engine: FreebaseEngine, mid: str) -> str:
    """鲁棒标签解析：type.object.name + common.topic.alias"""
    label = engine.get_label(mid)
    if label != mid:
        return label
    query = f'PREFIX ns: <http://rdf.freebase.com/ns/>\nSELECT ?name WHERE {{\n  {{ ns:{mid} ns:common.topic.alias ?name . FILTER(LANG(?name)="en") }}\n  UNION\n  {{ ns:{mid} ns:type.object.name ?name }}\n}} LIMIT 1'
    try:
        (bindings, _) = engine._query(query)
        if bindings:
            return bindings[0]['name']['value']
    except:
        pass
    return mid

class SPARQLCaseRetriever:

    def __init__(self, cases_path: str, cache_dir: str=DEFAULT_TINC_CACHE_DIR, model_path: str=DEFAULT_BGE_MODEL_PATH):
        self.cases_path = str(Path(cases_path).resolve())
        self.model_path = model_path
        self.cache_dir = Path(cache_dir)
        self.cases = []
        if os.path.exists(cases_path):
            with open(cases_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.cases = data.get('cases', data if isinstance(data, list) else [])
        if is_grailqa():
            self.case_questions = [self._case_search_text(c) for c in self.cases]
        else:
            self.case_questions = [c.get('question', '') for c in self.cases]
        self.c_embs = None
        cache_stem = f"{Path(cases_path).stem}.{Path(model_path).name.replace('.', '_')}"
        self.cache_path = self.cache_dir / f'{cache_stem}.pt'
        self.cache_meta_path = self.cache_dir / f'{cache_stem}.meta.json'

    def _case_search_text(self, case: dict) -> str:
        explicit = str(case.get('retrieval_text') or '').strip()
        if explicit:
            return explicit
        profile = case.get('graph_profile') or case.get('graph_signature') or {}
        answer_classes = ' '.join((f"{c.get('label', '')} {_rel_to_text(c.get('id', ''))}" for c in profile.get('answer_classes', []) if isinstance(c, dict)))
        constraint_classes = ' '.join((f"{c.get('label', '')} {_rel_to_text(c.get('id', ''))}" for c in profile.get('constraint_classes', []) if isinstance(c, dict)))
        relation_text = ' '.join((_rel_to_text(r) for r in profile.get('relations', []) or []))
        domain_text = ' '.join((str(d) for d in profile.get('domains', []) or []))
        path_text = ' '.join([str(profile.get('path_signature') or ''), ' '.join((str(x) for x in profile.get('edge_signature_terms', []) or []))])
        operator_text = ' '.join(sorted(_case_operator_terms(case)))
        return ' '.join([case.get('question', ''), case.get('skeleton', ''), case.get('constraint_skeleton', ''), answer_classes, constraint_classes, relation_text, domain_text, operator_text, path_text])

    def _case_signal_score(self, query_text: str, case: dict) -> float:
        q_tokens = _tokenize_signal(query_text)
        if not q_tokens:
            return 0.0
        profile = case.get('graph_profile') or case.get('graph_signature') or {}
        signal_parts = [case.get('retrieval_text') or '', case.get('skeleton') or '']
        signal_parts.extend((_rel_to_text(r) for r in profile.get('relations', []) or []))
        signal_parts.extend((_rel_to_text(r) for r in profile.get('sparql_relations', []) or []))
        signal_parts.extend((str(d) for d in profile.get('domains', []) or []))
        signal_parts.append(str(profile.get('path_signature') or ''))
        signal_parts.extend((str(x) for x in profile.get('edge_signature_terms', []) or []))
        signal_parts.extend(_case_operator_terms(case))
        for cls in profile.get('answer_classes', []) or []:
            if isinstance(cls, dict):
                signal_parts.append(cls.get('label', ''))
                signal_parts.append(_rel_to_text(cls.get('id', '')))
        for cls in profile.get('constraint_classes', []) or []:
            if isinstance(cls, dict):
                signal_parts.append(cls.get('label', ''))
                signal_parts.append(_rel_to_text(cls.get('id', '')))
        c_tokens = _tokenize_signal(' '.join(signal_parts))
        if not c_tokens:
            return 0.0
        overlap = len(q_tokens & c_tokens)
        return min(1.0, overlap / max(4, min(len(q_tokens), 12)))

    def _case_schema_domains(self, case: dict) -> set:
        profile = case.get('graph_profile') or case.get('graph_signature') or {}
        values = []
        values.extend(profile.get('domains', []) or [])
        values.extend(case.get('sparql_relations') or [])
        values.extend(case.get('graph_relations') or [])
        values.extend(profile.get('relations') or [])
        values.extend(profile.get('sparql_relations') or [])
        for cls in case.get('answer_classes') or profile.get('answer_classes') or []:
            values.append(cls.get('id', '') if isinstance(cls, dict) else cls)
        for cls in case.get('constraint_classes') or profile.get('constraint_classes') or []:
            values.append(cls.get('id', '') if isinstance(cls, dict) else cls)
        domains = set()
        for value in values:
            value = str(value or '').strip()
            if not value:
                continue
            if '.' not in value and (not value.startswith(('m.', 'g.'))):
                domains.add(value.lower())
                continue
            domain = _relation_domain(value)
            if domain:
                domains.add(domain.lower())
        return domains

    def _case_schema_types(self, case: dict) -> set:
        profile = case.get('graph_profile') or case.get('graph_signature') or {}
        values = []
        values.extend(case.get('sparql_relations') or [])
        values.extend(case.get('graph_relations') or [])
        values.extend(profile.get('relations') or [])
        values.extend(profile.get('sparql_relations') or [])
        for cls in case.get('answer_classes') or profile.get('answer_classes') or []:
            values.append(cls.get('id', '') if isinstance(cls, dict) else cls)
        for cls in case.get('constraint_classes') or profile.get('constraint_classes') or []:
            values.append(cls.get('id', '') if isinstance(cls, dict) else cls)
        return {t for t in (_relation_type(value) for value in values) if t}

    def _case_domain_alignment_score(self, case: dict, domain_hints: list=None, relation_hints: list=None) -> float:
        hint_domains = {_relation_domain(h).lower() for h in domain_hints or [] if _relation_domain(h)}
        hint_domains.update((str(h).lower() for h in domain_hints or [] if h and '.' not in str(h)))
        hint_domains.update((_relation_domain(h).lower() for h in relation_hints or [] if _relation_domain(h)))
        hint_types = {_relation_type(h) for h in relation_hints or [] if _relation_type(h)}
        hint_types.update((str(h) for h in domain_hints or [] if _relation_type(h)))
        case_domains = self._case_schema_domains(case)
        case_types = self._case_schema_types(case)
        score_parts = []
        if hint_domains:
            score_parts.append(len(hint_domains & case_domains) / max(1, len(hint_domains)))
        if hint_types:
            score_parts.append(len(hint_types & case_types) / max(1, min(len(hint_types), 8)))
        return min(1.0, sum(score_parts) / len(score_parts)) if score_parts else 0.0

    def _case_operator_alignment_score(self, case: dict, query_features: dict=None) -> float:
        if not query_features:
            return 0.0
        query_terms = set((str(x).lower() for x in query_features.get('operators', []) if x))
        if not query_terms:
            return 0.0
        case_terms = _case_operator_terms(case)
        if query_terms == {'none'} and ('none' in case_terms or not case_terms - {'none'}):
            return 1.0
        if query_terms & case_terms:
            return 1.0
        if query_terms & {'argmax', 'argmin', 'comparative'} and case_terms & {'argmax', 'argmin', 'comparative'}:
            return 0.45
        return 0.0

    def _expected_cache_meta(self) -> dict:
        stat = Path(self.cases_path).stat()
        return {'cases_path': self.cases_path, 'case_count': len(self.case_questions), 'cases_file_size': stat.st_size, 'cases_file_mtime': int(stat.st_mtime), 'model_path': self.model_path}

    def _load_cached_embeddings(self) -> bool:
        if not self.cache_path.exists() or not self.cache_meta_path.exists():
            return False
        try:
            with open(self.cache_meta_path, 'r', encoding='utf-8') as f:
                meta = json.load(f)
            if meta != self._expected_cache_meta():
                logger.info('TINC cache metadata changed, rebuilding case embeddings.')
                return False
            cached = torch.load(self.cache_path, map_location='cpu')
            if getattr(cached, 'shape', None) is None or cached.shape[0] != len(self.case_questions):
                logger.info('TINC cache tensor shape mismatch, rebuilding case embeddings.')
                return False
            self.c_embs = cached
            logger.info(f'Loaded TINC case embedding cache: {self.cache_path}')
            return True
        except Exception as e:
            logger.warning(f'Failed to load TINC case embedding cache: {e}')
            return False

    def _save_cached_embeddings(self):
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.c_embs.cpu(), self.cache_path)
        with open(self.cache_meta_path, 'w', encoding='utf-8') as f:
            json.dump(self._expected_cache_meta(), f, ensure_ascii=False, indent=2)
        logger.info(f'Saved TINC case embedding cache: {self.cache_path}')

    def prepare_case_embeddings(self, force_rebuild: bool=False) -> Path:
        if self.c_embs is not None and (not force_rebuild):
            return self.cache_path
        if not force_rebuild and self._load_cached_embeddings():
            return self.cache_path
        model = _get_bge()
        logger.info(f'Building TINC case embeddings for {len(self.case_questions)} cases ...')
        self.c_embs = model.encode(self.case_questions, convert_to_tensor=True)
        self._save_cached_embeddings()
        return self.cache_path
    if is_grailqa():

        def retrieve(self, question: str, target_skeleton: str, concepts: list=None, top_k: int=3, domain_hints: list=None, relation_hints: list=None, query_features: dict=None) -> list:
            """拓扑主导的混合检索机制：Skeleton拓扑结构匹配 (85%) + BGE语义匹配 (15%)"""
            if not self.cases:
                return []
            model = _get_bge()
            from sentence_transformers import util
            if self.c_embs is None:
                self.prepare_case_embeddings()
            concept_text = ' '.join((str(c) for c in concepts or [] if c))
            query_text = ' '.join([question or '', target_skeleton or '', concept_text]).strip()
            q_emb = model.encode(query_text or question, convert_to_tensor=True)
            if hasattr(self.c_embs, 'device') and q_emb.device != self.c_embs.device:
                q_emb = q_emb.to(self.c_embs.device)
            bge_scores = util.cos_sim(q_emb, self.c_embs)[0].tolist()
            scored = []
            for (i, c) in enumerate(self.cases):
                bge_score = bge_scores[i]
                case_skeleton = c.get('skeleton', '').lower()
                case_constraint_skeleton = c.get('constraint_skeleton', case_skeleton).lower()
                seq_score = max(SequenceMatcher(None, target_skeleton.lower(), case_skeleton).ratio(), SequenceMatcher(None, target_skeleton.lower(), case_constraint_skeleton).ratio(), SequenceMatcher(None, (question or '').lower(), c.get('question', '').lower()).ratio())
                signal_score = self._case_signal_score(query_text, c)
                base_score = seq_score * 0.5 + bge_score * 0.3 + signal_score * 0.2
                alignment_score = self._case_domain_alignment_score(c, domain_hints, relation_hints)
                operator_score = self._case_operator_alignment_score(c, query_features)
                if domain_hints or relation_hints:
                    final_score = base_score * 0.64 + alignment_score * 0.26 + operator_score * 0.1
                    if alignment_score <= 0.0:
                        final_score *= 0.88
                else:
                    final_score = base_score * 0.9 + operator_score * 0.1
                scored.append((final_score, c))
            scored.sort(key=lambda x: x[0], reverse=True)
            return [c for (s, c) in scored[:top_k]]
    else:

        def retrieve(self, question: str, target_skeleton: str, top_k: int=3) -> list:
            """拓扑主导的混合检索机制：Skeleton拓扑结构匹配 (85%) + BGE语义匹配 (15%)"""
            if not self.cases:
                return []
            model = _get_bge()
            from sentence_transformers import util
            if self.c_embs is None:
                self.prepare_case_embeddings()
            q_emb = model.encode(question, convert_to_tensor=True)
            bge_scores = util.cos_sim(q_emb, self.c_embs.to(q_emb.device))[0].tolist()
            scored = []
            for (i, c) in enumerate(self.cases):
                bge_score = bge_scores[i]
                case_skeleton = c.get('skeleton', '').lower()
                seq_score = SequenceMatcher(None, target_skeleton.lower(), case_skeleton).ratio()
                final_score = seq_score * 0.85 + bge_score * 0.15
                scored.append((final_score, c))
            scored.sort(key=lambda x: x[0], reverse=True)
            return [c for (s, c) in scored[:top_k]]

class Agent1Parser:
    if is_grailqa():

        def __init__(self, api_key: str, cases_path: str, engine: FreebaseEngine, model: str='gpt-4o-mini', tinc_cache_dir: str=DEFAULT_TINC_CACHE_DIR):
            self.llm = OpenAI(api_key=api_key, base_url=_openai_compat_base_url())
            self.model = model
            self.engine = engine
            self.retriever = SPARQLCaseRetriever(cases_path, cache_dir=tinc_cache_dir)
    else:

        def __init__(self, api_key: str, cases_path: str, engine: FreebaseEngine, model: str='deepseek-chat', tinc_cache_dir: str=DEFAULT_TINC_CACHE_DIR):
            self.llm = OpenAI(api_key=api_key, base_url=get_llm_base_url())
            self.model = model
            self.engine = engine
            self.retriever = SPARQLCaseRetriever(cases_path, cache_dir=tinc_cache_dir)

    def _get_entity_schema(self, mid: str) -> list:
        try:
            fwd = self.engine.get_relations(mid, 'forward')
            bwd = self.engine.get_relations(mid, 'backward')
            schema = []
            seen = set()
            for rel in fwd + bwd:
                if any((rel.startswith(g) for g in _GENERIC)):
                    continue
                if rel in seen:
                    continue
                seen.add(rel)
                schema.append(rel)
            return schema
        except:
            return []

    def _is_noisy_relation(self, rel: str) -> bool:
        return any((rel.startswith(prefix) for prefix in _NOISY_REL_PREFIXES))

    def _filter_schema_relations(self, relations: list) -> list:
        filtered = []
        seen = set()
        for rel in relations:
            if self._is_noisy_relation(rel):
                continue
            if rel in seen:
                continue
            seen.add(rel)
            filtered.append(rel)
        return filtered

    def _is_generic_schema_object(self, label: str, schema: list) -> bool:
        label_norm = (label or '').strip().lower()
        if label_norm not in _GENERIC_OBJECT_LABELS:
            return False
        noisy_count = sum((1 for rel in schema[:25] if self._is_noisy_relation(rel)))
        usable_count = sum((1 for rel in schema[:25] if not self._is_noisy_relation(rel)))
        return noisy_count >= max(3, usable_count)

    def _get_tail_labels(self, mid: str, rel: str, limit: int=3) -> list:
        try:
            fwd = self.engine.get_relations(mid, 'forward')
            direction = 'forward' if rel in fwd else 'backward'
        except:
            direction = 'forward'
        tails = self.engine.get_tails(mid, rel, direction)
        return [get_label_robust(self.engine, t) for t in tails[:limit]] if tails else []

    def _get_value_samples(self, mid: str, rel: str, direction: str='forward', limit: int=2) -> list:
        try:
            return self.engine.get_value_samples(mid, rel, direction=direction, limit=limit)
        except:
            return []

    def _pass1_scoring(self, signal_texts: list, relations: list, top_k: int=3) -> dict:
        if not signal_texts or not relations:
            return {}
        rel_texts = [_rel_to_text(r) for r in relations]
        text_to_rel = {_rel_to_text(r): r for r in relations}
        results = {}
        for signal in signal_texts:
            scored = _bge_match(signal, rel_texts)
            results[signal] = [(text_to_rel.get(t, t), s) for (t, s) in scored[:top_k] if s > 0.15]
        return results

    def _pass2_bonus(self, concepts: list, tail_labels: list) -> float:
        readable = [t for t in tail_labels if t and (not t.startswith('m.'))]
        if not readable or not concepts:
            return 0.0
        best = 0.0
        for concept in concepts:
            scored = _bge_match(concept, readable)
            if scored and scored[0][1] > 0.15:
                best = max(best, scored[0][1])
        return best * 0.3

    def _triple_sentence_match(self, question: str, mid: str, schema: list, concepts: list=None, top_n: int=10) -> dict:
        """三元组转自然语句，引入CVT穿透、Namespace对齐与Concept权重奖励"""
        label = get_label_robust(self.engine, mid)
        sentences = []
        triples = []
        try:
            fwd_rels = set(self.engine.get_relations(mid, 'forward'))
        except:
            fwd_rels = set()
        for rel in schema[:20]:
            direction = 'forward' if rel in fwd_rels else 'backward'
            tail_mids = self.engine.get_tails(mid, rel, direction)
            domain = rel.split('.')[0] if '.' in rel else ''
            rel_built = 0
            for tail_mid in tail_mids[:3]:
                if not tail_mid.startswith('m.'):
                    continue
                tail_label = get_label_robust(self.engine, tail_mid)
                is_cvt = tail_label == tail_mid
                if is_cvt:
                    try:
                        cvt_fwd = self.engine.get_relations(tail_mid, 'forward')
                        valid_cvt_rels = self._filter_schema_relations([r for r in cvt_fwd if not any((r.startswith(g) for g in _GENERIC))])
                        for cvt_rel in valid_cvt_rels[:5]:
                            cvt_tails = self.engine.get_tails(tail_mid, cvt_rel, 'forward')
                            for cvt_tail_mid in cvt_tails[:2]:
                                if not cvt_tail_mid.startswith('m.'):
                                    continue
                                cvt_tail_label = get_label_robust(self.engine, cvt_tail_mid)
                                if cvt_tail_label == cvt_tail_mid:
                                    continue
                                pseudo_rel = f'{rel} -> {cvt_rel}'
                                rel_text = _rel_to_text(rel) + ' ' + _rel_to_text(cvt_rel)
                                if direction == 'forward':
                                    sent = f'[{domain}] {label} {rel_text} {cvt_tail_label}'
                                else:
                                    sent = f'[{domain}] {cvt_tail_label} {rel_text} {label}'
                                sentences.append(sent)
                                triples.append((pseudo_rel, cvt_tail_mid, cvt_tail_label, direction))
                                rel_built += 1
                    except Exception as e:
                        logger.warning(f'CVT probe failed for {tail_mid}: {e}')
                else:
                    rel_text = _rel_to_text(rel)
                    if direction == 'forward':
                        sent = f'[{domain}] {label} {rel_text} {tail_label}'
                    else:
                        sent = f'[{domain}] {tail_label} {rel_text} {label}'
                    sentences.append(sent)
                    triples.append((rel, tail_mid, tail_label, direction))
                    rel_built += 1
            if rel_built == 0 and direction == 'forward':
                rel_text = _rel_to_text(rel)
                for sample in self._get_value_samples(mid, rel, direction='forward', limit=2):
                    sample_value = str(sample.get('value', '')).strip()
                    if not sample_value:
                        continue
                    if len(sample_value) > 80:
                        sample_value = sample_value[:77] + '...'
                    sent = f'[{domain}] {label} {rel_text} {sample_value}'
                    sentences.append(sent)
                    triples.append((rel, '', sample_value, direction))
                    rel_built += 1
        log = {'schema_total': len(schema), 'sentences_built': len(sentences), 'hops': []}
        if not sentences:
            return log
        scored_base = _bge_match(question, sentences)
        base_score_map = {sent: score for (sent, score) in scored_base}
        concept_score_map = {}
        if concepts:
            concept_str = ' '.join(concepts)
            scored_concepts = _bge_match(concept_str, sentences)
            concept_score_map = {sent: score for (sent, score) in scored_concepts}
        combined_scored = []
        for (idx, sent) in enumerate(sentences):
            score = base_score_map.get(sent, 0.0)
            c_score = concept_score_map.get(sent, 0.0)
            final_score = score + 0.2 * c_score
            combined_scored.append((final_score, idx, sent))
        combined_scored.sort(key=lambda x: x[0], reverse=True)
        seen = set()
        hop_results = []
        for (final_score, idx, sent) in combined_scored:
            if final_score < 0.1:
                continue
            (rel, tail_mid, tail_label, direction) = triples[idx]
            key = (rel, tail_mid)
            if key not in seen:
                seen.add(key)
                hop_results.append({'rel': rel, 'tail_mid': tail_mid, 'tail_label': tail_label, 'direction': direction, 'sentence': sent, 'score': round(final_score, 3)})
            if len(hop_results) >= top_n:
                break
        log['hops'].append(hop_results)
        log['final'] = [(h['rel'], h['score']) for h in hop_results]
        return log

    def _entity_mids_from_item(self, item: dict) -> list:
        allowed = item.get('allowed_entities') or item.get('entities') or item.get('test_entities') or item.get('topic_entities') or []
        mids = []
        if isinstance(allowed, dict):
            allowed = [{'mid': k, 'label': v} for (k, v) in allowed.items()]
        if isinstance(allowed, list):
            for ent in allowed:
                if isinstance(ent, dict):
                    mid = _normalize_mid(ent.get('mid') or ent.get('id') or ent.get('entity_id') or ent.get('value'))
                else:
                    mid = _normalize_mid(ent)
                if mid and mid not in mids:
                    mids.append(mid)
        return mids
    if is_grailqa():

        def _mask_question(self, question: str, sparql: str, entity_mids: list=None) -> str:
            if entity_mids:
                mids_unique = [f'ns:{m}' for m in entity_mids if _normalize_mid(m)]
            else:
                mids = re.findall('ns:m\\.\\w+', sparql)
                mids_unique = list(dict.fromkeys(mids))
            entity_names = []
            seen = set()
            for m in mids_unique[:10]:
                mid = m.replace('ns:', '')
                label = get_label_robust(self.engine, mid)
                if label and label != mid and (label.lower() not in seen) and (len(label) >= 3):
                    entity_names.append(label)
                    seen.add(label.lower())
            entity_names.sort(key=len, reverse=True)
            masked = question
            for label in entity_names:
                pattern = re.compile(re.escape(label), re.IGNORECASE)
                masked = pattern.sub('<entity>', masked)
            masked = re.sub('\\b\\d{4}\\b', '<value>', masked)
            masked = re.sub('\\b\\d+\\.\\d+\\b', '<value>', masked)
            return masked
    else:

        def _mask_question(self, question: str, sparql: str) -> str:
            mids = re.findall('ns:m\\.\\w+', sparql)
            mids_unique = list(dict.fromkeys(mids))
            entity_names = []
            seen = set()
            for m in mids_unique[:10]:
                mid = m.replace('ns:', '')
                label = get_label_robust(self.engine, mid)
                if label and label != mid and (label.lower() not in seen) and (len(label) >= 3):
                    entity_names.append(label)
                    seen.add(label.lower())
            entity_names.sort(key=len, reverse=True)
            masked = question
            for label in entity_names:
                pattern = re.compile(re.escape(label), re.IGNORECASE)
                masked = pattern.sub('<entity>', masked)
            masked = re.sub('\\b\\d{4}\\b', '<value>', masked)
            masked = re.sub('\\b\\d+\\.\\d+\\b', '<value>', masked)
            return masked

    def _find_connections(self, probed_schema: dict) -> list:
        connections = []
        mid_list = list(probed_schema.keys())
        for i in range(len(mid_list)):
            for j in range(i + 1, len(mid_list)):
                (mid_a, mid_b) = (mid_list[i], mid_list[j])
                info_a = probed_schema.get(mid_a, {})
                info_b = probed_schema.get(mid_b, {})
                matches_a = info_a.get('triple_matches', [])
                matches_b = info_b.get('triple_matches', [])
                tails_a = {m['tail_mid']: m for m in matches_a if m.get('tail_mid')}
                tails_b = {m['tail_mid']: m for m in matches_b if m.get('tail_mid')}
                shared = set(tails_a.keys()) & set(tails_b.keys())
                for tail_mid in shared:
                    (ma, mb) = (tails_a[tail_mid], tails_b[tail_mid])
                    connections.append({'entity_a': mid_a, 'entity_b': mid_b, 'label_a': info_a.get('label', mid_a), 'label_b': info_b.get('label', mid_b), 'rel_a': ma['rel'], 'rel_b': mb['rel'], 'tail_mid': tail_mid, 'tail_label': ma.get('tail_label', tail_mid), 'score_a': ma.get('score', 0), 'score_b': mb.get('score', 0), 'sentence_a': ma.get('sentence', ''), 'sentence_b': mb.get('sentence', '')})
        connections.sort(key=lambda c: c['score_a'] + c['score_b'], reverse=True)
        return connections

    def _case_schema_tokens(self, case: dict) -> list:
        profile = case.get('graph_profile') or case.get('graph_signature') or {}
        tokens = []
        tokens.extend(case.get('sparql_relations') or [])
        tokens.extend(case.get('graph_relations') or [])
        tokens.extend(profile.get('relations') or [])
        tokens.extend(profile.get('sparql_relations') or [])
        for cls in case.get('answer_classes') or profile.get('answer_classes') or []:
            tokens.append(cls.get('id', '') if isinstance(cls, dict) else cls)
        for cls in case.get('constraint_classes') or profile.get('constraint_classes') or []:
            tokens.append(cls.get('id', '') if isinstance(cls, dict) else cls)
        tokens.extend(profile.get('entity_classes') or [])
        return _unique_str([t for t in tokens if not str(t).startswith(('m.', 'g.'))])

    def _derive_probe_domains(self, relations: list) -> list:
        return _unique_str([_relation_domain(rel) for rel in relations if _relation_domain(rel)])

    def _derive_probe_answer_classes(self, probed_schema: dict) -> list:
        scores = {}
        labels = {}
        support = {}
        for info in probed_schema.values():
            for (pos, rel) in enumerate((info.get('relations') or [])[:12]):
                cls = _relation_type(rel)
                if not cls:
                    continue
                weight = max(1, 12 - pos)
                scores[cls] = scores.get(cls, 0) + weight
                labels[cls] = _rel_to_text(cls)
                support.setdefault(cls, [])
                if rel not in support[cls]:
                    support[cls].append(rel)
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return [{'class': cls, 'label': labels.get(cls, cls), 'score': score, 'source': 'probe_derived', 'support_relations': support.get(cls, [])[:4]} for (cls, score) in ranked[:8]]

    def _build_tinc_graph_hints(self, cases: list, probe_answer_class_candidates: list=None, probe_domains: list=None) -> dict:
        answer_counts = {}
        answer_labels = {}
        constraint_counts = {}
        constraint_labels = {}
        paths = []
        domains = []
        functions = []
        for item in probe_answer_class_candidates or []:
            if not isinstance(item, dict):
                continue
            cid = item.get('class', '')
            if not cid:
                continue
            answer_counts[cid] = answer_counts.get(cid, 0) + int(item.get('score') or 1)
            answer_labels[cid] = item.get('label', cid)
        for (rank, case) in enumerate(cases, start=1):
            profile = case.get('graph_profile') or case.get('graph_signature') or {}
            weight = max(1, len(cases) - rank + 1)
            for cls in profile.get('answer_classes', []) or case.get('answer_classes', []) or []:
                if not isinstance(cls, dict):
                    continue
                cid = cls.get('id', '')
                if not cid:
                    continue
                answer_counts[cid] = answer_counts.get(cid, 0) + weight
                answer_labels[cid] = cls.get('label', cid)
            for cls in profile.get('constraint_classes', []) or case.get('constraint_classes', []) or []:
                if not isinstance(cls, dict):
                    continue
                cid = cls.get('id', '')
                if not cid:
                    continue
                constraint_counts[cid] = constraint_counts.get(cid, 0) + weight
                constraint_labels[cid] = cls.get('label', cid)
            rels = _unique_str((case.get('graph_relations') or []) + (profile.get('relations') or []))
            if rels:
                answer_classes = [c.get('id', '') for c in profile.get('answer_classes', []) if isinstance(c, dict) and c.get('id')]
                constraint_classes = [c.get('id', '') for c in profile.get('constraint_classes', []) if isinstance(c, dict) and c.get('id')]
                paths.append({'rank': rank, 'relations': rels[:8], 'answer_classes': answer_classes, 'constraint_classes': constraint_classes, 'function': profile.get('function', 'none'), 'operator': profile.get('operator', {}), 'edge_count': profile.get('edge_count', len(rels)), 'path_signature': profile.get('path_signature', ''), 'edge_profiles': profile.get('edge_profiles', [])[:6], 'edge_signature_terms': profile.get('edge_signature_terms', [])[:6], 'domains': profile.get('domains', []), 'case_qid': case.get('grailqa_qid')})
            domains.extend((str(d) for d in profile.get('domains', []) or []))
            functions.append(str(profile.get('function', 'none') or 'none'))
        domains.extend(probe_domains or [])

        def _ranked(counts: dict, labels: dict) -> list:
            ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
            return [{'class': cid, 'label': labels.get(cid, cid), 'score': score} for (cid, score) in ranked[:8]]
        return {'answer_class_candidates': _ranked(answer_counts, answer_labels), 'constraint_class_candidates': _ranked(constraint_counts, constraint_labels), 'relation_path_candidates': paths[:12], 'domains': _unique_str(domains)[:8], 'functions': _unique_str(functions)[:5], 'probe_answer_class_candidates': probe_answer_class_candidates or [], 'probe_domains': probe_domains or []}

    def parse(self, item: dict) -> dict:
        question = item.get('question', '')
        if is_grailqa():
            entity_mids_from_item = self._entity_mids_from_item(item)
        sparql = item.get('sparql', '')
        if is_grailqa():
            skeleton = self._mask_question(question, sparql, entity_mids_from_item)
            query_features = _question_feature_profile(question)
            token_tracker = TokenUsageTracker()
        else:
            skeleton = self._mask_question(question, sparql)
        sys_p = 'Extract abstract concepts from the question.\n[OUTPUT JSON]: {"concepts": ["film", "president", "band member", "sports team"]}'
        concepts = []
        if is_grailqa():
            for _ in range(2):
                try:
                    resp = self.llm.chat.completions.create(model=self.model, messages=[{'role': 'system', 'content': sys_p}, {'role': 'user', 'content': question}], response_format={'type': 'json_object'}, temperature=0.1, max_tokens=200)
                    record_response_usage(token_tracker, resp)
                    concepts = json.loads(resp.choices[0].message.content).get('concepts', [])
                    break
                except:
                    time.sleep(1)
            concept_terms = _unique_str((concepts or []) + query_features.get('terms', []) + query_features.get('operators', []))
            structural_cases = self.retriever.retrieve(question, skeleton, concepts=concept_terms, top_k=8, query_features=query_features)
            cases = structural_cases
            if entity_mids_from_item:
                entity_mids_raw = [f'ns:{mid}' for mid in entity_mids_from_item]
            else:
                entity_mids_raw = re.findall('ns:m\\.\\w+', sparql)
        else:
            for _ in range(2):
                try:
                    resp = self.llm.chat.completions.create(model=self.model, messages=[{'role': 'system', 'content': sys_p}, {'role': 'user', 'content': question}], response_format={'type': 'json_object'}, temperature=0.1, max_tokens=200)
                    concepts = json.loads(resp.choices[0].message.content).get('concepts', [])
                    break
                except:
                    time.sleep(1)
            cases = self.retriever.retrieve(question, skeleton, top_k=3)
            tinc_relations = []
            for c in cases:
                tinc_sp = c.get('sparql', '')
                tinc_rels = re.findall('ns:([a-zA-Z_.]+)', tinc_sp)
                tinc_relations.extend([r for r in tinc_rels if not r.startswith('m.')])
            tinc_relations = list(set(tinc_relations))
            entity_mids_raw = re.findall('ns:m\\.\\w+', sparql)
        all_mids = list(dict.fromkeys(entity_mids_raw))[:5]
        if is_grailqa():

            def _mid_role(mid_ns: str) -> str:
                if entity_mids_from_item:
                    return 'subject'
                mid = mid_ns.replace('ns:', '')
                if re.search(f'ns:{re.escape(mid)}\\s+(ns:|\\?)', sparql):
                    return 'subject'
                return 'object'
        else:

            def _mid_role(mid_ns: str) -> str:
                mid = mid_ns.replace('ns:', '')
                if re.search(f'ns:{re.escape(mid)}\\s+(ns:|\\?)', sparql):
                    return 'subject'
                return 'object'
        probed_schema = {}
        filter_logs = {}
        all_filtered_rels = set()
        topic_entities = {}
        for m in all_mids:
            mid = m.replace('ns:', '')
            role = _mid_role(m)
            label = get_label_robust(self.engine, mid)
            if label and label != mid:
                topic_entities[mid] = label
            schema = self._get_entity_schema(mid)
            if not schema:
                continue
            if role == 'object' and self._is_generic_schema_object(label, schema):
                topic_entities.pop(mid, None)
                logger.info(f'Skip generic object probe: {label} ({mid})')
                continue
            filtered_schema = self._filter_schema_relations(schema)
            if not filtered_schema:
                continue
            log = self._triple_sentence_match(question, mid, filtered_schema, concepts=concepts, top_n=15)
            filtered = [r for (r, _) in log.get('final', [])]
            if not filtered:
                continue
            topic_entities[mid] = label
            probed_schema[mid] = {'role': role, 'label': label, 'relations': filtered, 'triple_matches': log.get('hops', [[], []])[0] if log.get('hops') else [], 'schema_total': len(filtered_schema), 'sentences_built': log.get('sentences_built', 0)}
            filter_logs[mid] = log
            for r in filtered:
                all_filtered_rels.add(r)
        connections = self._find_connections(probed_schema)
        if is_grailqa():
            probe_relation_hints = _unique_str(list(all_filtered_rels))
            probe_domains = self._derive_probe_domains(probe_relation_hints)
            probe_answer_class_candidates = self._derive_probe_answer_classes(probed_schema)
            probe_class_ids = [item.get('class', '') for item in probe_answer_class_candidates if isinstance(item, dict) and item.get('class')]
            domain_aligned = False
            if probe_relation_hints:
                aligned_cases = self.retriever.retrieve(question, skeleton, concepts=concept_terms + probe_domains + probe_class_ids, top_k=8, domain_hints=probe_domains, relation_hints=probe_relation_hints + probe_class_ids, query_features=query_features)
                if aligned_cases:
                    cases = _merge_retrieved_cases(aligned_cases, structural_cases, limit=8)
                    domain_aligned = True
            tinc_relations = []
            for c in cases:
                tinc_sp = c.get('sparql', '')
                tinc_rels = re.findall('ns:([a-zA-Z_.]+)', tinc_sp)
                tinc_relations.extend([r for r in tinc_rels if not r.startswith(('m.', 'g.'))])
                tinc_relations.extend(self._case_schema_tokens(c))
            tinc_relations = _unique_str(tinc_relations)
            tinc_graph_hints = self._build_tinc_graph_hints(cases, probe_answer_class_candidates=probe_answer_class_candidates, probe_domains=probe_domains)
            return ({'question_skeleton': skeleton, 'topic_entities': topic_entities, 'relations': list(all_filtered_rels), 'raw_concepts_llm': concepts, 'query_features': query_features, 'probe_domains': probe_domains, 'probe_relation_hints': probe_relation_hints, 'probe_answer_class_candidates': probe_answer_class_candidates, 'tinc_relations': tinc_relations, 'tinc_graph_hints': tinc_graph_hints, 'probed_schema': probed_schema, 'filter_logs': filter_logs, 'connections': connections, 'retrieved_cases': cases, 'tinc_alignment_debug': {'domain_aligned_after_probe': domain_aligned, 'structural_case_count': len(structural_cases), 'final_case_count': len(cases), 'probe_domain_count': len(probe_domains), 'probe_relation_count': len(probe_relation_hints)}, 'test_sparql_usage_policy': item.get('test_sparql_usage_policy', '')}, token_tracker.as_dict())
        else:
            return {'question_skeleton': skeleton, 'topic_entities': topic_entities, 'relations': list(all_filtered_rels), 'raw_concepts_llm': concepts, 'tinc_relations': tinc_relations, 'probed_schema': probed_schema, 'filter_logs': filter_logs, 'connections': connections, 'retrieved_cases': cases}
