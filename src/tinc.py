from types import SimpleNamespace
import json, re, os, logging, time
from pathlib import Path
from src.utils import dataset, is_grailqa
from src.kg import FreebaseEngine
logger = logging.getLogger('BuildTINC')
engine = FreebaseEngine()

def get_label_robust(mid: str) -> str:
    label = engine.get_label(mid)
    if label != mid:
        return label
    query = f'PREFIX ns: <http://rdf.freebase.com/ns/>\nSELECT ?name WHERE {{\n  {{ ns:{mid} ns:common.topic.alias ?name . FILTER(LANG(?name)="en") }}\n  UNION\n  {{ ns:{mid} ns:type.object.name ?name }}\n}} LIMIT 1'
    try:
        bindings = engine._query(query)
        if bindings:
            return bindings[0]['name']['value']
    except:
        pass
    return mid

def _dedupe(values: list) -> list:
    out = []
    seen = set()
    for value in values:
        if value is None:
            continue
        if isinstance(value, str):
            value = value.strip()
        key = json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, dict) else value
        if not value or key in seen:
            continue
        seen.add(key)
        out.append(value)
    return out

def _rel_to_text(rel: str) -> str:
    return str(rel or '').replace('.', ' ').replace('_', ' ').strip()

def _normalize_sparql(sparql: str) -> str:
    sparql = str(sparql or '')
    sparql = re.sub('PREFIX\\s+:\\s*<http://rdf\\.freebase\\.com/ns/>\\s*', 'PREFIX ns: <http://rdf.freebase.com/ns/>\n', sparql, flags=re.IGNORECASE)
    if 'PREFIX ns:' not in sparql:
        sparql = 'PREFIX ns: <http://rdf.freebase.com/ns/>\n' + sparql
    sparql = re.sub('<http://rdf\\.freebase\\.com/ns/([^>]+)>', 'ns:\\1', sparql)
    sparql = re.sub('(?<![A-Za-z0-9_/]):([A-Za-z_][A-Za-z0-9_]*(?:\\.[A-Za-z0-9_]+)+)', 'ns:\\1', sparql)
    sparql = re.sub('(?<![A-Za-z0-9_/]):(m\\.[A-Za-z0-9_]+)', 'ns:\\1', sparql)
    return sparql

def _extract_mids(sparql: str) -> list[str]:
    mids = []
    patterns = ['ns:(m\\.[A-Za-z0-9_]+)', ':(m\\.[A-Za-z0-9_]+)', 'http://rdf\\.freebase\\.com/ns/(m\\.[A-Za-z0-9_]+)']
    for pattern in patterns:
        for mid in re.findall(pattern, sparql or ''):
            if mid not in mids:
                mids.append(mid)
    return mids

def _extract_sparql_schema_tokens(sparql: str) -> list[str]:
    tokens = re.findall('ns:([A-Za-z_][A-Za-z0-9_]*(?:\\.[A-Za-z0-9_]+)+)', sparql or '')
    return _dedupe((t for t in tokens if not t.startswith(('m.', 'g.'))))

def _graph_entity_labels(item: dict) -> dict[str, str]:
    graph = item.get('graph_query') or {}
    labels = {}
    for node in graph.get('nodes', []) or []:
        if not isinstance(node, dict):
            continue
        mid = str(node.get('id', '')).strip()
        if not mid.startswith('m.'):
            continue
        label = str(node.get('friendly_name') or node.get('name') or '').strip()
        if label:
            labels[mid] = label
    return labels

def _graph_literal_values(item: dict) -> list[str]:
    graph = item.get('graph_query') or {}
    values = []
    for node in graph.get('nodes', []) or []:
        if not isinstance(node, dict):
            continue
        if str(node.get('node_type', '')).lower() != 'literal':
            continue
        for key in ('friendly_name', 'id', 'value'):
            value = str(node.get(key, '')).strip()
            if value and value not in values:
                values.append(value)
    return values

def _get_label(mid: str, graph_labels: dict[str, str]) -> str:
    if graph_labels.get(mid):
        return graph_labels[mid]
    try:
        label = engine.get_label(mid)
        if label and label != mid:
            return label
    except Exception:
        pass
    return mid

def _mask_question(question: str, mids: list[str], graph_labels: dict[str, str], literal_values: list[str]) -> str:
    masked = question or ''
    labels = []
    seen = set()
    for mid in mids[:10]:
        label = _get_label(mid, graph_labels)
        if label and label != mid and (label.lower() not in seen) and (len(label) >= 3):
            labels.append(label)
            seen.add(label.lower())
    for label in sorted(labels, key=len, reverse=True):
        masked = re.sub(re.escape(label), '<entity>', masked, flags=re.IGNORECASE)
    for value in sorted((v for v in literal_values if len(v) >= 2), key=len, reverse=True):
        masked = re.sub(re.escape(value), '<value>', masked, flags=re.IGNORECASE)
    masked = re.sub('\\b\\d{4}-\\d{2}-\\d{2}\\b', '<value>', masked)
    masked = re.sub('\\b\\d{4}\\b', '<value>', masked)
    masked = re.sub('\\b\\d+\\.\\d+\\b', '<value>', masked)
    masked = re.sub('\\b\\d+\\b', '<value>', masked)
    return re.sub('\\s+', ' ', masked).strip()

def _node_is_answer(node: dict) -> bool:
    marker = node.get('question_node')
    return marker is True or str(marker).strip() == '1'

def _node_label(node: dict) -> str:
    return str(node.get('friendly_name') or node.get('name') or node.get('id') or '').strip()

def _class_entry(node: dict) -> dict:
    class_id = str(node.get('id') or node.get('class') or '').strip()
    return {'id': class_id, 'label': _node_label(node)}

def _detect_operator(item: dict, sparql: str) -> dict:
    text = ' '.join([str(item.get('function') or ''), str(item.get('s_expression') or ''), str(item.get('question') or ''), str(sparql or '')]).lower()
    return {'function': str(item.get('function', 'none') or 'none').lower(), 'count': 'count(' in text or '(count' in text or ' how many ' in f' {text} ', 'argmax': 'argmax' in text or any((k in text for k in ('largest', 'highest', 'most recent', 'latest', 'maximum'))), 'argmin': 'argmin' in text or any((k in text for k in ('smallest', 'lowest', 'earliest', 'oldest', 'minimum'))), 'comparative': any((k in text for k in ('greater than', 'less than', 'at least', 'more than', 'before', 'after')))}

def _edge_signature(edge_profile: dict) -> str:
    relation = str(edge_profile.get('relation') or '').strip()
    friendly = str(edge_profile.get('friendly_name') or '').strip()
    start_type = str(edge_profile.get('start_type') or 'node').strip()
    end_type = str(edge_profile.get('end_type') or 'node').strip()
    start_class = str(edge_profile.get('start_class') or '').strip()
    end_class = str(edge_profile.get('end_class') or '').strip()
    start_role = 'answer' if edge_profile.get('start_is_answer') else start_type
    end_role = 'answer' if edge_profile.get('end_is_answer') else end_type
    if start_class:
        start_role = f'{start_role}:{start_class}'
    if end_class:
        end_role = f'{end_role}:{end_class}'
    rel_text = friendly or _rel_to_text(relation)
    return f'{start_role} -- {relation} ({rel_text}) --> {end_role}'

def _path_signature(edge_profiles: list[dict], answer_classes: list[dict], constraint_classes: list[dict], operator: dict, edge_count: int) -> dict:
    answer_ids = [str(c.get('id') or '').strip() for c in answer_classes if isinstance(c, dict) and c.get('id')]
    constraint_ids = [str(c.get('id') or '').strip() for c in constraint_classes if isinstance(c, dict) and c.get('id')]
    op_terms = [str(operator.get('function') or 'none')]
    op_terms.extend((k for k in ('count', 'argmax', 'argmin', 'comparative') if operator.get(k) is True))
    edge_terms = [_edge_signature(edge) for edge in edge_profiles]
    text = ' ; '.join([f'edge_count={edge_count}', 'operator=' + ','.join(op_terms), 'answer_classes=' + ','.join(answer_ids), 'constraint_classes=' + ','.join(constraint_ids), 'path=' + ' | '.join(edge_terms)])
    return {'text': text, 'edge_terms': edge_terms, 'answer_class_ids': answer_ids, 'constraint_class_ids': constraint_ids, 'operator_terms': op_terms}

def _graph_profile(item: dict, sparql: str) -> dict:
    graph = item.get('graph_query') or {}
    nodes = [n for n in graph.get('nodes', []) or [] if isinstance(n, dict)]
    edges = [e for e in graph.get('edges', []) or [] if isinstance(e, dict)]
    nodes_by_nid = {node.get('nid'): node for node in nodes}
    node_types = {}
    for node in nodes:
        t = str(node.get('node_type', 'unknown')).lower()
        node_types[t] = node_types.get(t, 0) + 1
    class_nodes = [_class_entry(n) for n in nodes if str(n.get('node_type', '')).lower() == 'class']
    answer_classes = [_class_entry(n) for n in nodes if str(n.get('node_type', '')).lower() == 'class' and _node_is_answer(n)]
    constraint_classes = [_class_entry(n) for n in nodes if str(n.get('node_type', '')).lower() == 'class' and (not _node_is_answer(n))]
    entity_classes = _dedupe((str(n.get('class') or '').strip() for n in nodes if str(n.get('node_type', '')).lower() == 'entity' and n.get('class')))
    literal_values = _graph_literal_values(item)
    edge_profiles = []
    graph_relations = []
    for edge in edges:
        rel = str(edge.get('relation', '')).strip()
        if not rel:
            continue
        graph_relations.append(rel)
        start_node = nodes_by_nid.get(edge.get('start'), {})
        end_node = nodes_by_nid.get(edge.get('end'), {})
        edge_profiles.append({'relation': rel, 'friendly_name': str(edge.get('friendly_name') or '').strip(), 'start_type': str(start_node.get('node_type', '')).lower(), 'end_type': str(end_node.get('node_type', '')).lower(), 'start_class': str(start_node.get('id') or start_node.get('class') or '').strip(), 'end_class': str(end_node.get('id') or end_node.get('class') or '').strip(), 'start_is_answer': _node_is_answer(start_node) if start_node else False, 'end_is_answer': _node_is_answer(end_node) if end_node else False})
    sparql_relations = _extract_sparql_schema_tokens(sparql)
    all_schema_tokens = _dedupe(graph_relations + sparql_relations + [c['id'] for c in answer_classes] + [c['id'] for c in constraint_classes] + entity_classes)
    operator = _detect_operator(item, sparql)
    path_sig = _path_signature(edge_profiles, answer_classes, constraint_classes, operator, len(edges))
    return {'function': str(item.get('function', 'none') or 'none').lower(), 'operator': operator, 'node_types': node_types, 'edge_count': len(edges), 'relations': _dedupe(graph_relations), 'sparql_relations': sparql_relations, 'answer_classes': _dedupe(answer_classes), 'constraint_classes': _dedupe(constraint_classes), 'all_classes': _dedupe(class_nodes), 'entity_classes': entity_classes, 'literal_values': literal_values, 'edge_profiles': edge_profiles, 'path_signature': path_sig.get('text', ''), 'edge_signature_terms': path_sig.get('edge_terms', []), 'path_answer_class_ids': path_sig.get('answer_class_ids', []), 'path_constraint_class_ids': path_sig.get('constraint_class_ids', []), 'path_operator_terms': path_sig.get('operator_terms', []), 'schema_tokens': all_schema_tokens, 'level': item.get('level', ''), 'domains': item.get('domains', [])}

def _graph_signature(item: dict, profile: dict) -> dict:
    return {'function': profile.get('function', 'none'), 'operator': profile.get('operator', {}), 'node_types': profile.get('node_types', {}), 'edge_count': profile.get('edge_count', 0), 'relations': profile.get('relations', []), 'answer_classes': profile.get('answer_classes', []), 'constraint_classes': profile.get('constraint_classes', []), 'entity_classes': profile.get('entity_classes', []), 'path_signature': profile.get('path_signature', ''), 'edge_signature_terms': profile.get('edge_signature_terms', []), 'level': item.get('level', ''), 'domains': item.get('domains', [])}

def _mask_constraint_terms(masked_question: str, profile: dict) -> str:
    masked = masked_question or ''
    replacements = []
    for cls in profile.get('answer_classes', []) or []:
        label = str(cls.get('label') or '').strip()
        if len(label) >= 3:
            replacements.append((label, '<answer_type>'))
    for cls in profile.get('constraint_classes', []) or []:
        label = str(cls.get('label') or '').strip()
        if len(label) >= 3:
            replacements.append((label, '<constraint_type>'))
    for (label, token) in sorted(replacements, key=lambda x: len(x[0]), reverse=True):
        masked = re.sub(re.escape(label), token, masked, flags=re.IGNORECASE)
    return re.sub('\\s+', ' ', masked).strip()

def _case_retrieval_text(question: str, skeleton: str, constraint_skeleton: str, profile: dict) -> str:
    answer_class_text = ' '.join((f"{cls.get('label', '')} {_rel_to_text(cls.get('id', ''))}" for cls in profile.get('answer_classes', []) or []))
    constraint_class_text = ' '.join((f"{cls.get('label', '')} {_rel_to_text(cls.get('id', ''))}" for cls in profile.get('constraint_classes', []) or []))
    relation_text = ' '.join((_rel_to_text(r) for r in profile.get('relations', []) or []))
    sparql_relation_text = ' '.join((_rel_to_text(r) for r in profile.get('sparql_relations', []) or []))
    entity_class_text = ' '.join((_rel_to_text(r) for r in profile.get('entity_classes', []) or []))
    domain_text = ' '.join((str(d) for d in profile.get('domains', []) or []))
    operator = profile.get('operator', {}) or {}
    operator_text = ' '.join((k for (k, enabled) in operator.items() if enabled is True))
    path_signature = str(profile.get('path_signature') or '')
    edge_signature_text = ' '.join((str(x) for x in profile.get('edge_signature_terms', []) or []))
    return re.sub('\\s+', ' ', ' '.join([question, skeleton, constraint_skeleton, 'answer class', answer_class_text, 'constraint class', constraint_class_text, 'entity class', entity_class_text, 'relations', relation_text, sparql_relation_text, 'domains', domain_text, 'operator', str(operator.get('function', '')), operator_text, 'typed path', path_signature, edge_signature_text])).strip()

def build_cases(input_path: str, output_path: str):
    if is_grailqa():
        data = json.loads(Path(input_path).read_text(encoding='utf-8'))
    else:
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    cases = []
    if is_grailqa():
        skipped = 0
        for (idx, item) in enumerate(data):
            question = str(item.get('question', '')).strip()
            sparql = _normalize_sparql(item.get('sparql') or item.get('sparql_query') or '')
            mids = _extract_mids(sparql)
            if not question or not sparql or (not mids):
                skipped += 1
                continue
            graph_labels = _graph_entity_labels(item)
            profile = _graph_profile(item, sparql)
            skeleton = _mask_question(question, mids, graph_labels, profile.get('literal_values', []))
            if '<entity>' not in skeleton:
                skipped += 1
                continue
            constraint_skeleton = _mask_constraint_terms(skeleton, profile)
            cases.append({'question': question, 'skeleton': skeleton, 'constraint_skeleton': constraint_skeleton, 'sparql': sparql, 'grailqa_qid': item.get('qid') or item.get('ID'), 'graph_signature': _graph_signature(item, profile), 'graph_profile': profile, 'retrieval_text': _case_retrieval_text(question, skeleton, constraint_skeleton, profile), 'answer_classes': profile.get('answer_classes', []), 'constraint_classes': profile.get('constraint_classes', []), 'graph_relations': profile.get('relations', []), 'sparql_relations': profile.get('sparql_relations', []), 's_expression': item.get('s_expression', '')})
            if (idx + 1) % 500 == 0:
                logger.info('Processed %s/%s, built %s cases', idx + 1, len(data), len(cases))
        dedup = {}
        for case in cases:
            profile = case.get('graph_profile') or {}
            key = '\t'.join([case.get('skeleton', ''), case.get('constraint_skeleton', ''), str(profile.get('edge_count', '')), str(profile.get('function', '')), str(profile.get('path_signature', ''))])
            if key not in dedup or len(case['question']) < len(dedup[key]['question']):
                dedup[key] = case
        out = {'schema': 'tinc_grailqa', 'source': str(input_path), 'skipped': skipped, 'cases': list(dedup.values())}
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
        logger.info('Saved %s cases to %s; skipped=%s', len(out['cases']), output_path, skipped)
    else:
        for (idx, item) in enumerate(data):
            if dataset() == 'webqsp':
                question = _question_from_item(item)
                sparql = _sparql_from_item(item)
            else:
                question = item.get('question', '')
                sparql = item.get('sparql', '')
            mids = re.findall('ns:m\\.\\w+', sparql)
            mids_unique = list(dict.fromkeys(mids))
            entity_names = []
            seen_labels = set()
            for m in mids_unique[:10]:
                mid = m.replace('ns:', '')
                label = get_label_robust(mid)
                if label and label != mid and (label.lower() not in seen_labels):
                    entity_names.append((mid, label))
                    seen_labels.add(label.lower())
            entity_names.sort(key=lambda x: len(x[1]), reverse=True)
            masked_q = question
            for (mid, label) in entity_names:
                if len(label) < 3:
                    continue
                pattern = re.compile(re.escape(label), re.IGNORECASE)
                masked_q = pattern.sub('<entity>', masked_q)
            masked_q = re.sub('\\b\\d{4}\\b', '<value>', masked_q)
            masked_q = re.sub('\\b\\d+\\.\\d+\\b', '<value>', masked_q)
            if '<entity>' not in masked_q:
                continue
            cases.append({'question': question, 'skeleton': masked_q, 'sparql': sparql})
            if (idx + 1) % 5000 == 0:
                logger.info(f'  Processed {idx + 1}/{len(data)}, built {len(cases)} cases')
        skeleton_map = {}
        for c in cases:
            sk = c['skeleton']
            if sk not in skeleton_map or len(c['question']) < len(skeleton_map[sk]['question']):
                skeleton_map[sk] = c
        deduped = list(skeleton_map.values())
        logger.info(f'Deduplication: {len(cases)} → {len(deduped)} cases')
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump({'cases': deduped}, f, ensure_ascii=False, indent=2)
        logger.info(f'Saved {len(deduped)} cases to {output_path}')

def _pick_primary_parse(item: dict) -> dict:
    parses = item.get('Parses') or []
    if not parses:
        return {}
    for parse in parses:
        comment = parse.get('AnnotatorComment') or {}
        if parse.get('Sparql') and (parse.get('Answers') or []) and (comment.get('ParseQuality') == 'Complete'):
            return parse
    for parse in parses:
        if parse.get('Sparql'):
            return parse
    return parses[0]

def _question_from_item(item: dict) -> str:
    return item.get('question') or item.get('RawQuestion') or item.get('ProcessedQuestion') or ''

def _sparql_from_item(item: dict) -> str:
    if item.get('sparql'):
        return item.get('sparql', '')
    return _pick_primary_parse(item).get('Sparql', '')
