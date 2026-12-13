from types import SimpleNamespace
from src.utils import get_llm_base_url, get_schema_path
AUDIT = 'Check the target-question correspondence of actual executed queries, using supplied program proofs. No target gold/answers. Return concise JSON {"decision":"pass|local_drift|global_drift|unverified","issues":[{"step_id":1,"severity":"clear|uncertain","evidence_kind":"target_constraint_missing|target_constraint_extra|relation_role|record_scope|output_focus|membership|alias|other","target_span":"verbatim target phrase","query_evidence":"actual variable/predicate/filter or MISSING: named target condition","reason":"specific observed mismatch"}],"global_reason":"cross-step issue if any","final_focus_matches_question":true,"uncertainties":[]}.\nAt most3 issues and2 uncertainties; fit1800 tokens. Pass when no established target/query mismatch exists; it is not benchmark correctness certification. local_drift is an actionable issue confined to listed steps; global_drift is a real cross-step or whole-focus error. Uncertainty alone must not erase actionable clear issues.\nProgram facts settle: SELECT safety, exact COUNT/fetch, complete carried tuples, stepwise=combined sets, graph component connections and membership facts computed from ALL rows. A displayed preview is just a sample. If a membership proof says final values occur among a step\'s complete candidates, do not claim they are absent because the preview omits them. SAME SPARQL variable names/VALUES tuples constitute the join; do not invent a missing join.\nActual KG labels, aliases, types and executed edges are authoritative, not your remembered biography. Small spelling/format corrections are not a different person without graph evidence. Use program anchor mappings and fuzzy resolution confidence to distinguish unresolved evidence from a clear replacement. Do not require the question\'s misspelling to be an exact KG label after a supported correction.\nCheck missing/extra named anchors, AND/OR, directions, CVT entity versus record output, same/separate occurrence qualifiers, threshold/extreme and requested answer roles. Cite actual query evidence and target words. TRAIN optional qualifiers are not target conditions. Declared TRAIN answer representation may return calendar-bearing championship/event entities for when/year wording: do not demand YEAR literals or extra nonexistent predicates solely on that wording. Explicit dates override documented TRAIN snapshot conventions. Distinguish a substantive mismatch from harmless identity/language policies or alternate supported schema paths. Nonempty by itself is not enough; if an essential requirement truly lacks evidence, state exactly what is missing.\nTRAIN representation conventions concern identity formats such as an event entity for a year. They do NOT permit returning parties for countries, all schools for a doctoral institution, a timezone for a language, or changing an actor to a producer. Check explicit condition realization on the correct record. Complete-set/port proofs settle mechanical facts; review only remaining semantic correspondence. Do not insist on a missing name just because only a bounded preview is shown.\n'
import re
PROTECTED = re.compile('"""[\\s\\S]*?"""|\\x27\\x27\\x27[\\s\\S]*?\\x27\\x27\\x27|"(?:\\\\.|[^"\\\\])*"|\\x27(?:\\\\.|[^\\x27\\\\])*\\x27|<[^<>\\s]*>|\\#[^\\n]*')

def normalize_query(query):
    """CWQ uses Virtuoso's OR keyword, whereas SPARQL 1.1 uses ||."""
    parts = []
    offset = 0
    for match in PROTECTED.finditer(query):
        text = query[offset:match.start()]
        text = re.sub('\\bOR\\b', '||', text, flags=re.I)
        text = re.sub('\\bAND\\b', '&&', text, flags=re.I)
        parts.extend([text, match.group()])
        offset = match.end()
    parts.append(re.sub('\\bAND\\b', '&&', re.sub('\\bOR\\b', '||', query[offset:], flags=re.I), flags=re.I))
    return ''.join(parts)
from collections import defaultdict
import json
from pathlib import Path
import sys
from rdflib import Literal, URIRef, Variable
from rdflib.plugins.sparql.parser import parseQuery
from rdflib.plugins.sparql.parserutils import CompValue
from pyparsing import ParseResults

def mask(text):
    return PROTECTED.sub(lambda m: ''.join(('\n' if c == '\n' else ' ' for c in m.group())), text)

def variables(text):
    return set(re.findall('\\?[A-Za-z_][A-Za-z_0-9]*', mask(text)))

def close_bracket(text, start, left, right):
    depth = 0
    for i in range(start, len(text)):
        if text[i] == left:
            depth += 1
        elif text[i] == right:
            depth -= 1
            if depth == 0:
                return i
    raise ValueError('Unbalanced ' + left)

def source_parts(query):
    hidden = mask(query)
    where = re.search('\\bWHERE\\s*\\{', hidden, re.I)
    if not where:
        raise ValueError('Explicit WHERE required')
    begin = hidden.index('{', where.start())
    end = close_bracket(hidden, begin, '{', '}')
    body = query[begin + 1:end]
    visible = hidden[begin + 1:end]
    filters = []
    groups = []
    i = 0
    while i < len(visible):
        found = re.match('FILTER\\b', visible[i:], re.I)
        if found:
            start = i
            i += len(found.group())
            while i < len(visible) and visible[i].isspace():
                i += 1
            if i == len(visible) or visible[i] != '(':
                raise ValueError('Unsupported unparenthesized FILTER')
            end_filter = close_bracket(visible, i, '(', ')')
            filters.append(body[start:end_filter + 1])
            i = end_filter + 1
        elif visible[i] == '{':
            start = i
            end_group = close_bracket(visible, i, '{', '}')
            while True:
                next_part = re.match('\\s*UNION\\s*\\{', visible[end_group + 1:], re.I)
                if not next_part:
                    break
                next_begin = end_group + 1 + next_part.end() - 1
                end_group = close_bracket(visible, next_begin, '{', '}')
            groups.append(body[start:end_group + 1])
            i = end_group + 1
        else:
            i += 1
    return (body, query[end + 1:].strip(), filters, groups)

def term(node):
    if isinstance(node, (Variable, URIRef, Literal)):
        return node.n3()
    if isinstance(node, CompValue):
        if node.name == 'pname':
            return node['prefix'] + ':' + node['localname']
        if node.name in ('PathAlternative', 'PathSequence') and len(node['part']) == 1:
            return term(node['part'][0])
        if node.name == 'PathElt' and 'mod' not in node:
            return term(node['part'])
        if node.name == 'literal':
            value = json.dumps(str(node['string']), ensure_ascii=False)
            if 'lang' in node:
                value += '@' + node['lang']
            if 'datatype' in node:
                value += '^^' + term(node['datatype'])
            return value
    raise ValueError('Unsupported RDF term/path ' + str(node))

def triples(node):
    found = []

    def walk(value):
        if isinstance(value, CompValue):
            if value.name == 'Filter':
                return
            if value.name == 'TriplesBlock':
                for group in value['triples']:
                    if len(group) % 3:
                        raise ValueError('Malformed triple group')
                    found.extend([[term(t) for t in group[i:i + 3]] for i in range(0, len(group), 3)])
            else:
                for child in value.values():
                    walk(child)
        elif isinstance(value, (list, tuple, ParseResults)):
            for child in value:
                walk(child)
    walk(node)
    return found

def cvt_variables(items, schema):
    result = set()
    for (s, p, o) in items:
        relation = schema['relations'].get(p[3:] if p.startswith('ns:') else p, {})
        if relation.get('cvt_expected') and o.startswith('?'):
            result.add(o)
        if relation.get('cvt_domain') and s.startswith('?'):
            result.add(s)
    return result

def compile_query(query, schema):
    parsed = parseQuery(normalize_query(query))[1]
    if parsed.name != 'SelectQuery':
        raise ValueError('Only SELECT supported')
    if any((k in parsed for k in ('groupby', 'having', 'valuesClause', 'datasetClause'))):
        raise ValueError('Unsupported query-level operator')
    projection = []
    for variable in parsed['projection']:
        if 'var' not in variable or 'expr' in variable:
            raise ValueError('Projection expression unsupported')
        projection.append(term(variable['var']))
    (body, tail, raw_filters, raw_groups) = source_parts(query)
    root_triples = []
    atomic = []
    filters = []
    fi = gi = 0
    for part in parsed['where']['part']:
        if part.name == 'TriplesBlock':
            root_triples.extend(triples(part))
        elif part.name == 'Filter':
            filters.append({'id': len(filters), 'text': raw_filters[fi]})
            fi += 1
        elif part.name == 'GroupOrUnionGraphPattern':
            contents = triples(part)
            atomic.append({'text': raw_groups[gi], 'triples': contents, 'atomic_group': True, 'union': bool(re.search('\\bUNION\\b', mask(raw_groups[gi]), re.I))})
            gi += 1
        else:
            raise ValueError('Unsupported top-level scope ' + part.name)
    if fi != len(raw_filters) or gi != len(raw_groups):
        raise ValueError('AST/source scope count differs')
    cvts = cvt_variables(root_triples, schema)
    parents = list(range(len(root_triples)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(a, b):
        parents[find(b)] = find(a)
    for cvt in cvts:
        linked = [i for (i, t) in enumerate(root_triples) if cvt in (t[0], t[2])]
        for i in linked[1:]:
            union(linked[0], i)
    grouped = defaultdict(list)
    for (i, t) in enumerate(root_triples):
        grouped[find(i)].append(t)
    units = []
    type_only = []
    for items in grouped.values():
        is_type = len(items) == 1 and items[0][1] in ('ns:type.object.type', 'ns:common.topic.notable_types') and (not items[0][2].startswith('?'))
        unit = {'text': '\n'.join((' '.join(t) + ' .' for t in items)), 'triples': items, 'atomic_group': False, 'union': False}
        (type_only if is_type else units).append(unit)
    units.extend(atomic)
    for item in type_only:
        subject = item['triples'][0][0]
        candidates = [u for u in units if any((subject in (t[0], t[2]) for t in u['triples']))]
        if candidates:
            owner = min(candidates, key=lambda u: len(u['triples']))
            owner['text'] += '\n' + item['text']
            owner['triples'] += item['triples']
        else:
            units.append(item)
    for (index, u) in enumerate(units):
        u.update(id=index, variables=sorted({x for t in u['triples'] for x in t if x.startswith('?')}), cvt_variables=sorted(cvt_variables(u['triples'], schema)))
    positive = {v for u in units for v in u['variables']}
    for f in filters:
        f['correlated_variables'] = sorted(variables(f['text']).intersection(positive))
        f['after_units'] = [u['id'] for u in units if set(u['variables']).intersection(f['correlated_variables'])]
    if not units:
        raise ValueError('No positive relation blocks')
    return {'units': units, 'filters': filters, 'projection': projection, 'solution_modifier': tail, 'source_where_body': body, 'global_variables': sorted(positive), 'cvt_variables': sorted({v for u in units for v in u['cvt_variables']}), 'compiler': 'schema-grounded root BGP partition; nested groups and FILTER scopes retained', 'uses_test_gold': False}

def relation_name(predicate, schema):
    key = predicate[3:] if predicate.startswith('ns:') else predicate
    info = schema['relations'].get(key, {})
    names = info.get('names', [])
    english = [n['value'] for n in names if n.get('xml:lang') == 'en']
    return english[0] if english else names[0]['value'] if names else key.rsplit('.', 1)[-1].replace('_', ' ')

def label(value, labels):
    if value.startswith('?'):
        return value
    if value.startswith('ns:'):
        value = 'http://rdf.freebase.com/ns/' + value[3:]
    elif value.startswith('<'):
        value = value[1:-1]
    names = labels.get(value, [])
    return names[0] if names else value.replace('http://rdf.freebase.com/ns/', '')

def verbalize(units, prior_variables, filters, tail, schema, labels):
    items = [t for u in units for t in u['triples']]
    cvs = {v for u in units for v in u['cvt_variables']}
    prior = set(prior_variables)
    phrases = []
    if any((u['union'] for u in units)):
        phrases.append('哪些对象满足以下任一关系分支（取并集）？')
    if cvs:
        for cvt in sorted(cvs):
            incoming = [t for t in items if t[2] == cvt and t[0] not in cvs]
            fields = [t for t in items if t[0] == cvt]
            owner = incoming[0][0] if incoming else None
            constraints = [f'「{relation_name(p, schema)}」为 {label(o, labels)}' for (s, p, o) in fields if not o.startswith('?') or o in prior]
            targets = [f'「{relation_name(p, schema)}」' for (s, p, o) in fields if o.startswith('?') and o not in prior and (o not in cvs)]
            record_name = relation_name(incoming[0][1], schema) if incoming else '关系'
            if owner and (not owner.startswith('?')):
                phrase = f'{label(owner, labels)} 的「{record_name}」记录'
            elif owner in prior:
                phrase = f'上一步 {owner} 的「{record_name}」记录'
            else:
                phrase = f'哪些对象的「{record_name}」记录'
            if constraints:
                phrase += '满足' + '、'.join(constraints)
            if targets:
                phrase += '，对应的' + '、'.join(targets) + '有哪些'
            phrases.append(phrase + '？（这些字段属于同一条记录）')
    else:
        semantic = [t for t in items if t[1] not in ('ns:type.object.type', 'ns:common.topic.notable_types')]
        for (s, p, o) in semantic:
            rel = relation_name(p, schema)
            if not s.startswith('?'):
                phrase = f'{label(s, labels)} 的「{rel}」有哪些？'
            elif not o.startswith('?'):
                phrase = f'哪些对象的「{rel}」是 {label(o, labels)}？'
            elif s in prior and o not in prior:
                phrase = f'上一步 {s} 对应的「{rel}」有哪些？'
            elif o in prior and s not in prior:
                phrase = f'哪些对象的「{rel}」指向上一步 {o}？'
            else:
                phrase = f'上一步候选是否满足 {s} 的「{rel}」对应 {o}？'
            phrases.append(phrase)
    types = [f'「{relation_name(p, schema)}」为 {label(o, labels)}' for (s, p, o) in items if p in ('ns:type.object.type', 'ns:common.topic.notable_types')]
    if types:
        phrases.append('同时要求' + '、'.join(types) + '。')
    for f in filters:
        text = f['text']
        if 'EXISTS' in text.upper():
            phrases.append('保留指定时间区间约束及起止日期缺失时的原分支。')
        elif not re.search('lang|isLiteral|!=', text, re.I):
            phrases.append('并满足比较条件 ' + re.sub('^\\s*FILTER\\s*', '', text, flags=re.I) + '。')
    if tail:
        if re.search('\\bORDER\\s+BY\\b', tail, re.I):
            phrase = '在全部合格候选中，按指定属性选择最大/最晚的结果。' if re.search('\\bDESC\\b', tail, re.I) else '在全部合格候选中，按指定属性选择最小/最早的结果。'
            phrases.append(phrase)
        else:
            phrases.append('按原查询的最终结果范围输出。')
    return ' '.join(phrases) or '连接当前完整关系块并输出符合约束的候选。'
from collections import Counter
from src.api import LoggedOpenAI, context, digest, write
NS = 'http://rdf.freebase.com/ns/'
SCHEMA = json.loads(get_schema_path().read_text())

def row_key(row):
    return tuple(sorted(((key, json.dumps(value, sort_keys=True)) for (key, value) in row.items())))

def select_parts(query):
    visible = mask(query)
    operators = re.sub('\\?[A-Za-z_][A-Za-z_0-9]*|\\b[A-Za-z_][A-Za-z_0-9-]*:[A-Za-z_0-9.-]*', lambda m: ' ' * len(m.group()), visible)
    found = re.search('\\bSELECT\\b', operators, re.I)
    if not found:
        raise ValueError('SELECT missing')
    if re.search('\\b(SERVICE|INSERT|DELETE|LOAD|DROP|CLEAR|CREATE|WITH|FROM)\\b', operators, re.I):
        raise ValueError('Only local SELECT queries are allowed')
    return (query[:found.start()], query[found.start():])

def exact(engine, query, cap=5000):
    try:
        (prefix, body) = select_parts(query)
    except ValueError as exc:
        return {'query': query, 'query_sha256': digest(query), 'complete': False, 'rows': [], 'error': str(exc)}
    count_query = prefix + 'SELECT (COUNT(*) AS ?__count) WHERE { { ' + body + ' } }'
    (counted, error) = engine._query(count_query)
    result = {'query': query, 'query_sha256': digest(query), 'count_query': count_query, 'complete': False, 'rows': []}
    if error or len(counted) != 1 or '__count' not in counted[0]:
        result['error'] = error or 'COUNT response invalid'
        return result
    expected = int(counted[0]['__count']['value'])
    result['count'] = expected
    if expected > cap:
        result['error'] = f'Exact evidence exceeds {cap} rows; no truncated fetch is used as proof'
        return result
    (rows, error) = engine._query(query)
    result.update(rows=rows, fetched_count=len(rows), error=error)
    if not error and len(rows) == expected:
        result['complete'] = True
    elif not error:
        result['error'] = 'COUNT/fetch differ'
    return result

def preview(result, limit=3):
    return {k: v for (k, v) in result.items() if k != 'rows'} | {'bounded_preview': True, 'preview_rows': result.get('rows', [])[:limit]}

def build_evidence(engine, query):
    final = exact(engine, query)
    evidence = {'actual_sparql': query, 'final_execution': final, 'steps': [], 'program_proofs': {'final_count_fetch_complete': final.get('complete', False)}}
    try:
        plan = compile_query(query, SCHEMA)
        evidence['plan'] = plan
    except Exception as exc:
        evidence['compiler_note'] = str(exc)[:350]
        evidence['steps'] = [{'step_id': 1, 'subquestion': 'Execute the complete original query atomically; nested/operator scope is preserved.', 'atomic': True, **final}]
        evidence['program_proofs']['decomposition'] = 'atomic; no separate stepwise equivalence claimed'
        return evidence
    (prefix, _) = select_parts(query)
    remaining = list(plan['units'])
    bound = set()
    used = set()
    applied = set()
    clauses = []
    while remaining:
        unit = max(remaining, key=lambda u: (bool(set(u['variables']) & bound), any((not t[0].startswith('?') or not t[2].startswith('?') for t in u['triples'])), -u['id']))
        remaining.remove(unit)
        prior = set(bound)
        bound.update(unit['variables'])
        used.add(unit['id'])
        clauses.append(unit['text'])
        now_filters = []
        for condition in plan['filters']:
            if condition['id'] not in applied and set(condition['after_units']) <= used:
                clauses.append(condition['text'])
                applied.add(condition['id'])
                now_filters.append(condition)
        select = 'SELECT DISTINCT ' + ' '.join(sorted(bound)) if bound else 'SELECT *'
        step_query = prefix + select + ' WHERE {\n' + '\n'.join(clauses) + '\n}'
        execution = exact(engine, step_query)
        evidence['steps'].append({'step_id': len(evidence['steps']) + 1, 'component_ids': ['U' + str(unit['id'])] + ['F' + str(x['id']) for x in now_filters], 'subquestion': verbalize([unit], prior, now_filters, '', SCHEMA, {}), 'added_clause': unit['text'], 'input_variables': sorted(prior), 'output_variables': sorted(bound), 'cvt_variables': unit['cvt_variables'], 'tuple_policy': 'Cumulative SELECT joins every prior clause using the SAME variable names; no columnwise Cartesian reconstruction.', **execution})
    projection_head = query[:re.search('\\bWHERE\\s*\\{', mask(query), re.I).start()]
    reconstructed = projection_head + ' WHERE {\n' + '\n'.join(clauses) + '\n} ' + plan['solution_modifier']
    rebuilt = exact(engine, reconstructed)
    evidence['reconstructed_execution'] = rebuilt
    equivalent = None
    if final.get('complete') and rebuilt.get('complete'):
        equivalent = Counter(map(row_key, final['rows'])) == Counter(map(row_key, rebuilt['rows']))
    evidence['program_proofs'].update(stepwise_reconstructed_final_equals_original=equivalent, all_intermediate_count_fetch_complete=all((s['complete'] for s in evidence['steps'])), same_variable_join=True, cvt_grouping='Fields linked to a schema-identified mediator stay in one relation unit', preview_is_not_full_set=True)
    membership = []
    for variable in plan['projection']:
        name = variable[1:]
        values = {json.dumps(row[name], sort_keys=True) for row in final.get('rows', []) if name in row}
        for step in evidence['steps']:
            if not step['complete'] or variable not in step['output_variables']:
                continue
            candidates = {json.dumps(row[name], sort_keys=True) for row in step['rows'] if name in row}
            membership.append({'step_id': step['step_id'], 'variable': variable, 'final_distinct_values': len(values), 'complete_step_distinct_values': len(candidates), 'all_final_values_present': values <= candidates})
    evidence['program_proofs']['membership_from_all_rows'] = membership
    return evidence

def normalize_review(review, evidence):
    """Second's full-set membership reconciliation, scoped to the cited step.

    This changes no repair budget or route. Non-membership semantic issues stay.
    """
    result = dict(review)
    proofs = evidence['program_proofs'].get('membership_from_all_rows', [])
    (kept, contradicted) = ([], [])
    for issue in result.get('issues', []):
        matching = [p for p in proofs if p['step_id'] == issue.get('step_id') and (not issue.get('variable') or p['variable'] == issue['variable'])]
        if issue.get('evidence_kind') == 'membership' and matching and all((p['all_final_values_present'] for p in matching)):
            contradicted.append(issue)
        else:
            kept.append(issue)
    if contradicted:
        result.update(issues=kept, program_fact_conflicts=contradicted)
        if not kept and result.get('decision') in ('local_drift', 'global_drift'):
            result.update(decision='pass', final_focus_matches_question=True, global_reason='No remaining established drift after full-set membership proof')
    return result

class EvidenceJudge:

    def __init__(self, api_key, engine):
        self.llm = LoggedOpenAI(api_key)
        self.engine = engine

    def start(self, question, blueprint):
        self.question = question
        self.anchors = blueprint.get('topic_entities', {})
        self.train_examples = [{'question': c.get('question'), 'skeleton': c.get('skeleton'), 'sparql': c.get('sparql')} for c in blueprint.get('retrieved_cases', [])]
        self.reviews = []
        self.evidence_index = []
        self.evidence_cache = {}
        self.review_cache = {}

    def evidence(self, sparql):
        key = digest(sparql)
        if key not in self.evidence_cache:
            evidence = build_evidence(self.engine, sparql)
            compact = {k: v for (k, v) in evidence.items() if k not in ('steps', 'final_execution', 'reconstructed_execution')}
            compact['final_execution'] = preview(evidence['final_execution'], 12)
            compact['steps'] = [preview(s) for s in evidence['steps']]
            if 'reconstructed_execution' in evidence:
                compact['reconstructed_execution'] = preview(evidence['reconstructed_execution'], 0)
            compact['entity_evidence'] = self.metadata(sparql, evidence)
            self.evidence_cache[key] = compact
            self.evidence_index.append({'query_sha256': key, 'program_proofs': evidence['program_proofs']})
        return self.evidence_cache[key]

    def metadata(self, sparql, evidence):
        mids = set(re.findall('ns:([mg]\\.\\w+)', sparql)) | set(self.anchors)
        for step in [evidence['final_execution'], *evidence['steps']]:
            for row in step.get('rows', [])[:5]:
                for val in row.values():
                    if val.get('type') == 'uri' and val.get('value', '').startswith(NS):
                        mid = val['value'][len(NS):]
                        if re.fullmatch('[mg]\\.\\w+', mid):
                            mids.add(mid)
        mids = sorted(mids)[:48]
        metadata = {mid: {'label': self.anchors.get(mid, mid), 'types': []} for mid in mids}
        if mids:
            query = 'PREFIX ns: <' + NS + '> SELECT DISTINCT ?e ?p ?v WHERE { VALUES ?e { ' + ' '.join(('ns:' + m for m in mids)) + ' } VALUES ?p { ns:type.object.name ns:type.object.type } ?e ?p ?v . }'
            (rows, error) = self.engine._query(query)
            for row in rows:
                mid = row['e']['value'].removeprefix(NS)
                val = row['v']
                if mid not in metadata or val.get('xml:lang', '') not in ('', 'en'):
                    continue
                if row['p']['value'].endswith('type.object.name'):
                    metadata[mid]['label'] = val['value']
                else:
                    metadata[mid]['types'].append(val['value'].removeprefix(NS))
        return metadata

    def evaluate(self, question, predicted, sparql):
        key = digest(sparql)
        if key in self.review_cache:
            return self.review_cache[key]['accepted']
        evidence = self.evidence(sparql)
        payload = {'question': question, 'actual_sparql': sparql, 'anchor_mappings': self.anchors, 'execution_evidence': evidence, 'train_examples_for_representation_only': self.train_examples, 'repair_history': self.reviews[-3:]}
        response = self.llm.chat.completions.create(model='deepseek-chat', messages=[{'role': 'system', 'content': AUDIT + '\nOnly facts explicitly supplied as true are proved. Missing/unsupported intermediate proof is evidence uncertainty, not a semantic error. Cumulative joins preserve all variable columns; no assertion of VALUES materialization is made. Do not use TRAIN examples as required target restrictions.'}, {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}], response_format={'type': 'json_object'}, temperature=0, max_tokens=1800)
        try:
            review = json.loads(response.choices[0].message.content)
            if not isinstance(review, dict):
                raise ValueError('Expected review object')
        except (ValueError, TypeError):
            review = {'decision': 'unverified', 'final_focus_matches_question': False, 'uncertainties': ['Review JSON invalid or incomplete']}
        review = normalize_review(review, evidence)
        valid = review.get('decision') in ('pass', 'local_drift', 'global_drift', 'unverified')
        proof = evidence['program_proofs']
        executed = proof.get('final_count_fetch_complete') and proof.get('stepwise_reconstructed_final_equals_original') is not False
        accepted = bool(valid and executed and predicted and (review.get('decision') == 'pass') and (review.get('final_focus_matches_question') is True))
        review.update(query_sha256=key, accepted=accepted, program_execution_valid=bool(executed))
        self.reviews.append(review)
        self.review_cache[key] = review
        return accepted

    def evaluate_fallback(self, question, predicted, source):
        self.reviews.append({'decision': 'unverified', 'accepted': False, 'reason': 'Original fifth-stage fallback retained; text output has no new graph audit.', 'fallback_source': source})
        return False

    def failure_feedback(self, sparql):
        review = self.review_cache.get(digest(sparql), {})
        return 'Second semantic audit did not accept this query: ' + json.dumps(review, ensure_ascii=False)

    def repair_evidence(self, sparql):
        return '[SECOND STEPWISE EXECUTION EVIDENCE FOR ORIGINAL TRACE REPAIR]\n' + json.dumps({'audit': self.review_cache.get(digest(sparql)), 'evidence': self.evidence(sparql)}, ensure_ascii=False)
