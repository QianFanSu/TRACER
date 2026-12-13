from types import SimpleNamespace
from src.utils import is_grailqa, get_llm_base_url, get_schema_path
import json, re, os, logging, time, difflib
from datetime import datetime
from pathlib import Path
import torch
from src.api import LoggedOpenAI as OpenAI
from src.kg import FreebaseEngine
from src.agent2 import Agent2SparqlGenerator, semantic_auto_align
from src.utils import get_bge_model_path
from src.utils import TokenUsageTracker, merge_token_usage_dicts, normalize_token_usage, record_response_usage, summarize_token_usage, write_json
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('TRACER.Agent3')
_bge_model = None
_state = SimpleNamespace()

def _openai_compat_base_url() -> str:
    return get_llm_base_url()

def _tracer_llm_model(default: str='gpt-4o-mini') -> str:
    return os.environ.get('TRACER_LLM_MODEL') or os.environ.get('OPENAI_MODEL') or default

def _resolve_bge_device() -> str:
    requested = os.environ.get('TRACER_BGE_DEVICE', '').strip().lower()
    if requested:
        return requested
    return 'cuda' if torch.cuda.is_available() else 'cpu'

def _get_bge():
    from src.utils import get_model
    return get_model()

def _reload_bge_cpu():
    global _bge_model
    from sentence_transformers import SentenceTransformer
    mp = get_bge_model_path()
    model_name = mp if os.path.exists(mp) else 'BAAI/bge-small-en-v1.5'
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    _bge_model = SentenceTransformer(model_name, device='cpu')
    return _bge_model

def _bge_match(query_text: str, candidate_texts: list) -> list:
    if not candidate_texts:
        return []
    model = _get_bge()
    from sentence_transformers import util
    c_texts_clean = [str(c).replace('_', ' ') for c in candidate_texts]
    if is_grailqa():
        try:
            q_emb = model.encode(query_text, convert_to_tensor=True)
            c_embs = model.encode(c_texts_clean, convert_to_tensor=True)
        except torch.cuda.OutOfMemoryError:
            logger.warning('BGE encode hit CUDA OOM, retrying on CPU for stability.')
            model = _reload_bge_cpu()
            q_emb = model.encode(query_text, convert_to_tensor=True)
            c_embs = model.encode(c_texts_clean, convert_to_tensor=True)
        except RuntimeError as exc:
            if 'out of memory' not in str(exc).lower():
                raise
            logger.warning('BGE encode runtime OOM, retrying on CPU for stability.')
            model = _reload_bge_cpu()
            q_emb = model.encode(query_text, convert_to_tensor=True)
            c_embs = model.encode(c_texts_clean, convert_to_tensor=True)
    else:
        q_emb = model.encode(query_text, convert_to_tensor=True)
        c_embs = model.encode(c_texts_clean, convert_to_tensor=True)
    scores = util.cos_sim(q_emb, c_embs)[0]
    scored = sorted(zip(candidate_texts, scores.tolist()), key=lambda x: x[1], reverse=True)
    return [c for (c, s) in scored]

def _relation_statements(sparql: str) -> list:
    rels = re.findall('ns:([a-zA-Z_.]+)', sparql)
    rels = list(dict.fromkeys([r for r in rels if not r.startswith('m.') and (not r.startswith('g.'))]))
    statements = []
    for rel in rels[:6]:
        parts = []
        for piece in rel.split('.'):
            if piece not in parts:
                parts.append(piece)
        readable = ' '.join(parts).replace('_', ' ')
        statements.append(f'Relation `{rel}` means `{readable}`')
    return statements

class Agent3PhysicalProbe:

    def __init__(self, engine: FreebaseEngine):
        self.engine = engine

    def probe(self, entities: dict) -> dict:
        report = {'entities': {}}
        for mid in list(entities.keys())[:5]:
            fwd = self.engine.get_relations(mid, 'forward')
            bwd = self.engine.get_relations(mid, 'backward')
            label = self.engine.get_label(mid)
            report['entities'][mid] = {'label': label, 'relations': fwd + bwd}
        return report

    def deep_probe_ast(self, sparql: str, question: str='') -> str:
        lines = []
        mids_in_sparql = re.findall('ns:m\\.\\w+', sparql)
        for m in mids_in_sparql[:5]:
            mid = m.replace('ns:', '')
            real_fwd = self.engine.get_relations(mid, 'forward')
            real_bwd = self.engine.get_relations(mid, 'backward')
            all_rels = list(set(real_fwd + real_bwd))
            label = self.engine.get_label(mid)
            if question and all_rels:
                top_rels = _bge_match(question, all_rels)[:30]
            else:
                top_rels = all_rels[:30]
            lines.append(f'  {mid} ({label}): real relations={top_rels}')
        return '\n'.join(lines)

class Agent3LLMDiagnoser:

    def __init__(self, api_key: str):
        if is_grailqa():
            self.llm = OpenAI(api_key=api_key, base_url=_openai_compat_base_url())
        else:
            self.llm = OpenAI(api_key=api_key, base_url=get_llm_base_url())
    if is_grailqa():

        def diagnose(self, question: str, skeleton: str, current_sparql: str, error: str, probe_report: str, trace_log: list, token_tracker=None) -> str:
            history = '\n'.join([f"Attempt {t['attempt']}: Error={t.get('error', '')}" for t in trace_log[-3:]])
            sys_p = 'You are a Senior Freebase SPARQL Engineer. Fix the broken SPARQL.\nCRITICAL RULES:\n1. Use ONLY relations and constant MIDs explicitly verified in the [PROBE REPORT] below.\n2. If [EXECUTION TRACE FEEDBACK] identifies a specific triple as the breakpoint, keep the working prefix path unchanged and replace ONLY that broken triple or its direction.\n3. If [EXECUTION TRACE FEEDBACK] identifies a FILTER as the breakpoint, keep the graph path unchanged and relax ONLY the FILTER/datatype handling.\n4. If [SEMANTIC VALIDATION FEEDBACK] identifies a relation mismatch, replace ONLY the offending relation(s).\n5. Never invent `g.*` nodes or any unverified constant MID.\n6. If [FORMAT SNIFFER] feedback is present and shows a datatype mismatch (e.g., comparing string with integer or gYear with dateTime), you MUST relax the constraint by using `ORDER BY` with `LIMIT 1` instead of `FILTER`, or use `CONTAINS(STR(?var), "val")` to bypass strict typing.\n7. Keep the answer variable aligned with the question focus; do not repair into a query whose answer is the topic entity, constraint entity, relation name, class name, domain name, or measurement system unless explicitly asked.\n8. Do not reuse relations that were already reported as unknown, invalid, or semantically mismatched in the failure history.\nOutput JSON: {"sparql": "PREFIX ns: ..."}'
            usr_p = f'Question: {question}\nSkeleton: {skeleton}\n--- FAILED SPARQL ---\n{current_sparql[:300]}\n--- ERROR ---\n{error}\n--- FAILURE HISTORY ---\n{history}\n--- [PROBE REPORT & ADVANCED FEEDBACK] ---\n{probe_report}\n\nGenerate CORRECTED SPARQL JSON:'
            try:
                resp = self.llm.chat.completions.create(model=_tracer_llm_model(), messages=[{'role': 'system', 'content': sys_p}, {'role': 'user', 'content': usr_p}], response_format={'type': 'json_object'}, temperature=0.2, max_tokens=600)
                record_response_usage(token_tracker, resp)
                result = json.loads(resp.choices[0].message.content)
                return result.get('sparql', '')
            except:
                return ''
    else:

        def diagnose(self, question: str, skeleton: str, current_sparql: str, error: str, probe_report: str, trace_log: list) -> str:
            history = '\n'.join([f"Attempt {t['attempt']}: Error={t.get('error', '')}" for t in trace_log[-3:]])
            sys_p = 'You are a Senior Freebase SPARQL Engineer. Fix the broken SPARQL.\nCRITICAL RULES:\n1. Use ONLY relations and constant MIDs explicitly verified in the [PROBE REPORT] below.\n2. If [EXECUTION TRACE FEEDBACK] identifies a specific triple as the breakpoint, keep the working prefix path unchanged and replace ONLY that broken triple or its direction.\n3. If [EXECUTION TRACE FEEDBACK] identifies a FILTER as the breakpoint, keep the graph path unchanged and relax ONLY the FILTER/datatype handling.\n4. If [SEMANTIC VALIDATION FEEDBACK] identifies a relation mismatch, replace ONLY the offending relation(s).\n5. Never invent `g.*` nodes or any unverified constant MID.\n6. If [FORMAT SNIFFER] feedback is present and shows a datatype mismatch (e.g., comparing string with integer or gYear with dateTime), you MUST relax the constraint by using `ORDER BY` with `LIMIT 1` instead of `FILTER`, or use `CONTAINS(STR(?var), "val")` to bypass strict typing.\nOutput JSON: {"sparql": "PREFIX ns: ..."}'
            usr_p = f'Question: {question}\nSkeleton: {skeleton}\n--- FAILED SPARQL ---\n{current_sparql[:300]}\n--- ERROR ---\n{error}\n--- FAILURE HISTORY ---\n{history}\n--- [PROBE REPORT & ADVANCED FEEDBACK] ---\n{probe_report}\n\nGenerate CORRECTED SPARQL JSON:'
            try:
                resp = self.llm.chat.completions.create(model='deepseek-chat', messages=[{'role': 'system', 'content': sys_p}, {'role': 'user', 'content': usr_p}], response_format={'type': 'json_object'}, temperature=0.2, max_tokens=600)
                result = json.loads(resp.choices[0].message.content)
                return result.get('sparql', '')
            except:
                return ''
    if is_grailqa():

        def semantic_cross_check(self, question: str, current_sparql: str, answer: str='', token_tracker=None) -> dict:
            statements = _relation_statements(current_sparql)
            if not statements:
                return {'mismatch': False, 'feedback': '', 'suspect_relations': [], 'query_summary': []}
            sys_p = 'You are auditing whether a Freebase SPARQL query semantically matches a question.\nCompare the user\'s question with the natural-language meaning of the query relations.\nIf the query is semantically off, identify the exact wrong relation or direction.\nAlso check whether the returned answer fills the exact requested slot, not the topic entity, constraint entity, relation name, class name, domain name, or neighboring candidate list.\nFor measurement questions, distinguish unit vs measurement system vs dimension/type. For locus questions, distinguish locus vs chromosome/organism.\nOutput JSON: {"mismatch": true/false, "feedback": "...", "suspect_relations": ["relation.name"], "expected_focus": "..."}'
            usr_p = f'Question: {question}\nReturned Answer: {answer}\nSPARQL:\n{current_sparql[:500]}\nNatural-language relation summary:\n' + '\n'.join(statements)
            try:
                resp = self.llm.chat.completions.create(model=_tracer_llm_model(), messages=[{'role': 'system', 'content': sys_p}, {'role': 'user', 'content': usr_p}], response_format={'type': 'json_object'}, temperature=0, max_tokens=220)
                record_response_usage(token_tracker, resp)
                result = json.loads(resp.choices[0].message.content)
                return {'mismatch': bool(result.get('mismatch')), 'feedback': result.get('feedback', ''), 'suspect_relations': result.get('suspect_relations', []) or [], 'expected_focus': result.get('expected_focus', ''), 'query_summary': statements}
            except:
                pass
            fallback = _reverse_semantic_check(current_sparql, question)
            return {'mismatch': bool(fallback), 'feedback': fallback, 'suspect_relations': [], 'expected_focus': '', 'query_summary': statements}
    else:

        def semantic_cross_check(self, question: str, current_sparql: str, answer: str='') -> dict:
            statements = _relation_statements(current_sparql)
            if not statements:
                return {'mismatch': False, 'feedback': '', 'suspect_relations': [], 'query_summary': []}
            sys_p = 'You are auditing whether a Freebase SPARQL query semantically matches a question.\nCompare the user\'s question with the natural-language meaning of the query relations.\nIf the query is semantically off, identify the exact wrong relation or direction.\nOutput JSON: {"mismatch": true/false, "feedback": "...", "suspect_relations": ["relation.name"], "expected_focus": "..."}'
            usr_p = f'Question: {question}\nReturned Answer: {answer}\nSPARQL:\n{current_sparql[:500]}\nNatural-language relation summary:\n' + '\n'.join(statements)
            try:
                resp = self.llm.chat.completions.create(model='deepseek-chat', messages=[{'role': 'system', 'content': sys_p}, {'role': 'user', 'content': usr_p}], response_format={'type': 'json_object'}, temperature=0, max_tokens=220)
                result = json.loads(resp.choices[0].message.content)
                return {'mismatch': bool(result.get('mismatch')), 'feedback': result.get('feedback', ''), 'suspect_relations': result.get('suspect_relations', []) or [], 'expected_focus': result.get('expected_focus', ''), 'query_summary': statements}
            except:
                pass
            fallback = _reverse_semantic_check(current_sparql, question)
            return {'mismatch': bool(fallback), 'feedback': fallback, 'suspect_relations': [], 'expected_focus': '', 'query_summary': statements}

def _execute_sparql(engine, sparql: str) -> tuple:
    (bindings, sparql_error) = engine._query(sparql)
    answers_raw = []
    if bindings:
        for b in bindings:
            for (var, val) in b.items():
                v = val.get('value', '')
                mid = None
                if isinstance(v, str):
                    if '/ns/' in v:
                        mid = v.split('/ns/')[-1]
                    elif v.startswith('ns:m.'):
                        mid = v.replace('ns:', '')
                    elif v.startswith('m.'):
                        mid = v
                if mid and mid.startswith('m.'):
                    label = engine.get_label(mid)
                    answers_raw.append(label if label and label != mid else v)
                else:
                    answers_raw.append(v)
    ans = ', '.join(answers_raw[:15]) if answers_raw else ''
    return (ans, len(answers_raw), sparql_error)

def _parse_sparql_components(sparql: str) -> tuple:
    prefix_match = re.search('PREFIX\\s+ns:.*?\\n', sparql)
    prefix = prefix_match.group(0) if prefix_match else 'PREFIX ns: <http://rdf.freebase.com/ns/>\n'
    select_match = re.search('SELECT\\s+DISTINCT\\s+\\?\\w+', sparql, re.IGNORECASE)
    select = select_match.group(0) if select_match else 'SELECT DISTINCT ?x'
    where_start = sparql.find('{')
    where_end = sparql.rfind('}')
    if where_start < 0 or where_end < 0:
        return (prefix, select, [], [])
    where_body = sparql[where_start + 1:where_end]
    raw_lines = [line.strip() for line in where_body.split('\n') if line.strip()]
    filters = [line.rstrip(' .') for line in raw_lines if 'FILTER' in line.upper()]
    triple_patterns = []
    for line in raw_lines:
        if 'FILTER' in line.upper():
            continue
        clean = line.rstrip(' .')
        if re.search('(ns:\\S+|\\?\\w+)\\s+(ns:\\S+)\\s+(ns:\\S+|\\?\\w+|"[^"]+".*)', clean):
            triple_patterns.append(clean)
    return (prefix, select, triple_patterns, filters)

def _build_where_query(prefix: str, select: str, triple_patterns: list, filters: list=None) -> str:
    body_lines = [f'{triple} .' for triple in triple_patterns]
    if filters:
        body_lines.extend(filters)
    return f'{prefix}{select}\nWHERE {{\n' + '\n'.join(body_lines) + '\n}'

def _collect_verified_mid_labels(blueprint: dict) -> dict:
    labels = {}
    for (mid, label) in blueprint.get('topic_entities', {}).items():
        labels[mid] = label
    for (mid, info) in blueprint.get('probed_schema', {}).items():
        labels[mid] = info.get('label', labels.get(mid, mid))
        for match in info.get('triple_matches', []):
            tail_mid = match.get('tail_mid')
            if tail_mid and (tail_mid.startswith('m.') or tail_mid.startswith('g.')):
                labels[tail_mid] = match.get('tail_label', tail_mid)
    for conn in blueprint.get('connections', []):
        tail_mid = conn.get('tail_mid')
        if tail_mid and (tail_mid.startswith('m.') or tail_mid.startswith('g.')):
            labels[tail_mid] = conn.get('tail_label', tail_mid)
    return labels

def _grounding_feedback(sparql: str, verified_mid_labels: dict) -> str:
    mids = list(dict.fromkeys(re.findall('ns:([mg]\\.\\w+)', sparql)))
    unknown = [mid for mid in mids if mid not in verified_mid_labels]
    if not unknown:
        return ''
    lines = ['[MID GROUNDING CHECK]: The query contains constant MIDs not verified by Agent1.']
    lines.append('Unknown constants: ' + ', '.join((f'ns:{mid}' for mid in unknown[:8])))
    if any((mid.startswith('g.') for mid in unknown)):
        lines.append('Do not invent `g.*` nodes. Reuse only verified `m.*` topic or probed tail MIDs.')
    if verified_mid_labels:
        preview = ', '.join((f'{mid} ({label})' for (mid, label) in list(verified_mid_labels.items())[:10]))
        lines.append('Verified MID pool: ' + preview)
    return '\n'.join(lines)

def _sample_query_values(engine, query: str, target_key: str, limit: int=3) -> list:
    try:
        (bindings, _) = engine._query(f'{query} LIMIT {limit}')
    except Exception:
        return []
    samples = []
    for binding in bindings or []:
        val = binding.get(target_key, {})
        v_str = val.get('value', 'UNKNOWN')
        v_type = val.get('datatype', val.get('type', 'literal')).split('#')[-1]
        samples.append({'value': v_str, 'type': v_type})
    return samples

def _format_value_samples(samples: list) -> str:
    return ', '.join((f'''"{sample['value']}" (Type: {sample['type']})''' for sample in samples))

def _format_execution_feedback(diag: dict) -> str:
    if not diag:
        return ''
    lines = []
    for step in diag.get('steps', []):
        label = 'TRACE FILTER' if step['kind'] == 'filter' else 'TRACE STEP'
        lines.append(f"[{label} {step['index']}]: `{step['component']}` -> {step['count']} results.")
    breakpoint = diag.get('breakpoint')
    if breakpoint:
        if breakpoint['kind'] == 'filter':
            lines.append(f"[EXECUTION BREAKPOINT]: All graph triples still connect, but filter `{breakpoint['component']}` collapses the result set to 0.")
        else:
            lines.append(f"[EXECUTION BREAKPOINT]: The graph path breaks when triple `{breakpoint['component']}` is added.")
            if breakpoint.get('working_prefix'):
                lines.append(f"Locked working prefix size: {len(breakpoint['working_prefix'])} triple(s).")
        if breakpoint.get('samples'):
            lines.append(f"[FORMAT SNIFFER]: {breakpoint['sample_note']} {_format_value_samples(breakpoint['samples'])}")
        if breakpoint.get('hint'):
            lines.append(f"[DIAGNOSIS HINT]: {breakpoint['hint']}")
    return '\n'.join(lines)

def _format_semantic_feedback(diag: dict) -> str:
    if not diag or not diag.get('mismatch'):
        return ''
    lines = []
    if diag.get('feedback'):
        lines.append(diag['feedback'])
    if diag.get('suspect_relations'):
        lines.append('Suspect relations: ' + ', '.join(diag['suspect_relations'][:6]))
    if diag.get('expected_focus'):
        lines.append('Expected semantic focus: ' + diag['expected_focus'])
    return '\n'.join(lines)

def _diff_sparql(before: str, after: str) -> str:
    if not before or not after or before == after:
        return ''
    before_lines = [line.rstrip() for line in before.splitlines()]
    after_lines = [line.rstrip() for line in after.splitlines()]
    diff_lines = [line for line in difflib.ndiff(before_lines, after_lines) if line.startswith('- ') or line.startswith('+ ')]
    return '\n'.join(diff_lines[:20])

def _build_repair_context(base_sparql: str, execution_diag: dict=None, semantic_diag: dict=None, candidate_sparql: str='', localized_feedback: str='') -> dict:
    (_, _, triple_patterns, _) = _parse_sparql_components(base_sparql)
    context = {'mode': 'local_patch', 'base_sparql': candidate_sparql or base_sparql, 'working_prefix': [], 'broken_component': '', 'edit_scope': 'Keep the copied skeleton and patch only the localized relation/filter.', 'diagnostic_summary': localized_feedback}
    if execution_diag and execution_diag.get('breakpoint'):
        breakpoint = execution_diag['breakpoint']
        if breakpoint['kind'] == 'triple':
            context['working_prefix'] = breakpoint.get('working_prefix', [])
            context['broken_component'] = breakpoint['component']
            context['edit_scope'] = 'Keep the working prefix triples fixed; replace only the broken triple or its direction.'
        elif breakpoint['kind'] == 'filter':
            context['working_prefix'] = triple_patterns
            context['broken_component'] = breakpoint['component']
            context['edit_scope'] = 'Keep all graph triples fixed; rewrite only the filter/datatype/ranking constraint.'
    if semantic_diag and semantic_diag.get('mismatch'):
        suspects = semantic_diag.get('suspect_relations', [])
        if suspects:
            context['broken_component'] = ', '.join(suspects[:4])
        context['edit_scope'] = 'Keep the triple count and join variables fixed; replace only the offending relation or direction.'
    if candidate_sparql:
        context['candidate_sparql'] = candidate_sparql
    return context

def _collect_retrieval_candidates(trace_log: list) -> list:
    candidates = []
    seen = set()
    for entry in trace_log:
        if entry.get('is_fallback'):
            continue
        answer = str(entry.get('answer', '')).strip()
        if not answer:
            continue
        key = answer.lower()
        if key in seen:
            continue
        seen.add(key)
        semantic_diag = entry.get('diagnostics', {}).get('semantic', {})
        candidates.append({'attempt': entry.get('attempt'), 'answer': answer, 'sparql': entry.get('sparql', ''), 'semantic_mismatch': bool(semantic_diag.get('mismatch')), 'semantic_feedback': semantic_diag.get('feedback', '')})
    return candidates

def _looks_like_explanatory_answer(answer: str) -> bool:
    text = str(answer or '').strip()
    if not text:
        return False
    lower = f' {text.lower()} '
    explanation_markers = [' is commonly ', ' is used ', ' refers to ', ' specifically ', ' for example', ' can be ', ' would be ', ' known as ', ' the answer is ']
    return len(text.split()) > 9 or any((marker in lower for marker in explanation_markers))

def _canonicalize_fallback_answer(llm, question: str, answer: str, token_tracker=None) -> str:
    answer = str(answer or '').strip()
    if not _looks_like_explanatory_answer(answer):
        return answer
    prompt = f"Rewrite the draft answer into the shortest canonical KGQA answer string.\nRules:\n1. Output only entity names, dates, numbers, or literal values.\n2. Do not output a sentence, explanation, unit gloss, or parenthetical justification.\n3. If there are multiple answers, output comma-separated answer names only.\n4. Preserve the draft's intended answer; do not add new facts.\n\nQuestion: {question}\nDraft answer: {answer}\n\nCanonical answer:"
    try:
        resp = llm.chat.completions.create(model=_tracer_llm_model(), messages=[{'role': 'user', 'content': prompt}], max_tokens=80, temperature=0)
        record_response_usage(token_tracker, resp)
        canonical = resp.choices[0].message.content.strip().strip('"').strip("'")
        canonical = re.sub('^(?:canonical answer|answer)\\s*:\\s*', '', canonical, flags=re.I).strip()
        return canonical or answer
    except Exception:
        return answer
if is_grailqa():

    def _run_fallback_answerer(api_key: str, question: str, retrieval_candidates: list, blueprint: dict=None, token_tracker=None) -> tuple:
        llm = OpenAI(api_key=api_key, base_url=_openai_compat_base_url())
        candidate_block = '(No non-empty retrieval candidates from the first four rounds.)'
        if retrieval_candidates:
            lines = []
            for candidate in retrieval_candidates[:6]:
                mismatch_flag = 'yes' if candidate['semantic_mismatch'] else 'no'
                lines.append(f"Attempt {candidate['attempt']}: answer={candidate['answer']} | semantic_mismatch={mismatch_flag} | feedback={candidate['semantic_feedback'][:160]}")
            candidate_block = '\n'.join(lines)
        graph_hint_block = '(No Agent1 graph hints.)'
        if isinstance(blueprint, dict):
            hints = blueprint.get('tinc_graph_hints') or {}
            answer_classes = []
            for item in hints.get('answer_class_candidates', []) or []:
                if isinstance(item, dict) and item.get('class'):
                    answer_classes.append(f"{item.get('class')} ({item.get('label', item.get('class'))})")
            paths = []
            for path in hints.get('relation_path_candidates', []) or []:
                if not isinstance(path, dict):
                    continue
                rels = path.get('relations') or []
                ans = path.get('answer_classes') or []
                constraints = path.get('constraint_classes') or []
                pieces = [f"edge_count={path.get('edge_count', len(rels))}", 'relations=' + ' -> '.join(rels[:5])]
                if ans:
                    pieces.append('answer=' + ','.join(ans[:3]))
                if constraints:
                    pieces.append('constraints=' + ','.join(constraints[:3]))
                paths.append(' | '.join(pieces))
            lines = []
            if answer_classes:
                lines.append('Expected answer classes: ' + '; '.join(answer_classes[:6]))
            if paths:
                lines.append('TINC/probe path hints: ' + ' || '.join(paths[:5]))
            if lines:
                graph_hint_block = '\n'.join(lines)
        prompt = f'You are the fifth-round answerer for a CWQ pipeline.\nYour internal knowledge is strictly FROZEN at the end of 2015.\nDecision policy:\n1. First inspect the retrieval candidates from rounds 1-4.\n2. Use Agent1 graph hints to keep the answer type compatible with the KG path.\n3. If one retrieval candidate already answers the question and matches the expected answer class, output that candidate VERBATIM.\n4. Only if all retrieval candidates are unusable may you answer from frozen 2015 knowledge.\n5. The answer field must be a short canonical answer only: entity name, date, number, or comma-separated names.\n6. Do not put explanations, full sentences, or unit glosses inside the answer field.\n7. Before answering, classify each candidate as topic entity, constraint entity, relation/class/domain label, or requested answer entity/value.\n8. Return only the requested answer entity/value. Never return the topic entity, a constraint entity, a relation name, a class name, a domain name, or a source label unless the question explicitly asks for that exact type.\n9. If candidates contain both constraints and answers, discard constraints and output only answers.\n10. If the question asks for a unit, output a unit, not the measurement system. If it asks for a measurement system, output the system, not the unit. If it asks for a dimension/type, output the dimension/type.\n11. If the question asks where in a chromosome/genome/organism something is located, output the locus, not the chromosome or organism.\n12. Do not output a long unfiltered neighbor list unless the question explicitly asks for all members and those members are the requested answer slot.\n13. Output JSON: {{"answer": "...", "source": "retrieval_candidate|frozen_knowledge", "reason": "..."}}\n\nQuestion: {question}\nAgent1 graph hints:\n{graph_hint_block}\nRetrieval candidates:\n{candidate_block}'
        try:
            resp = llm.chat.completions.create(model=_tracer_llm_model(), messages=[{'role': 'user', 'content': prompt}], response_format={'type': 'json_object'}, max_tokens=220, temperature=0)
            record_response_usage(token_tracker, resp)
            result = json.loads(resp.choices[0].message.content)
            answer = _canonicalize_fallback_answer(llm, question, str(result.get('answer', '')).strip(), token_tracker=token_tracker)
            return (answer, str(result.get('source', '')).strip() or 'frozen_knowledge', str(result.get('reason', '')).strip())
        except Exception:
            legacy_prompt = f'You are a strict factual knowledge answering engine. Your internal knowledge base is strictly FROZEN at the end of the year 2015. You must answer the following question as if today is December 31, 2015. Do not mention any facts, events, or entities that occurred after 2015. Output ONLY the shortest canonical answer string: entity name, date, number, or comma-separated names. Do not output a sentence or explanation. Answer the exact requested slot only: never output the topic entity, constraint entity, relation name, class name, domain name, or source label unless explicitly asked. For measurement questions, distinguish unit vs measurement system vs dimension/type. For chromosome/genome/locus questions, output the locus rather than the chromosome or organism.\n\nQuestion: {question}'
            try:
                resp = llm.chat.completions.create(model=_tracer_llm_model(), messages=[{'role': 'user', 'content': legacy_prompt}], max_tokens=150, temperature=0)
                record_response_usage(token_tracker, resp)
                answer = _canonicalize_fallback_answer(llm, question, resp.choices[0].message.content.strip(), token_tracker=token_tracker)
                return (answer, 'frozen_knowledge', 'legacy_fallback_prompt')
            except Exception:
                return ('', 'frozen_knowledge', '')
else:

    def _run_fallback_answerer(api_key: str, question: str, retrieval_candidates: list) -> tuple:
        llm = OpenAI(api_key=api_key, base_url=get_llm_base_url())
        candidate_block = '(No non-empty retrieval candidates from the first four rounds.)'
        if retrieval_candidates:
            lines = []
            for candidate in retrieval_candidates[:6]:
                mismatch_flag = 'yes' if candidate['semantic_mismatch'] else 'no'
                lines.append(f"Attempt {candidate['attempt']}: answer={candidate['answer']} | semantic_mismatch={mismatch_flag} | feedback={candidate['semantic_feedback'][:160]}")
            candidate_block = '\n'.join(lines)
        prompt = f'You are the fifth-round answerer for a CWQ pipeline.\nYour internal knowledge is strictly FROZEN at the end of 2015.\nDecision policy:\n1. First inspect the retrieval candidates from rounds 1-4.\n2. If one candidate already answers the question, output that candidate VERBATIM.\n3. Only if all retrieval candidates are unusable may you answer from frozen 2015 knowledge.\n4. Output JSON: {{"answer": "...", "source": "retrieval_candidate|frozen_knowledge", "reason": "..."}}\n\nQuestion: {question}\nRetrieval candidates:\n{candidate_block}'
        try:
            resp = llm.chat.completions.create(model='deepseek-chat', messages=[{'role': 'user', 'content': prompt}], response_format={'type': 'json_object'}, max_tokens=220, temperature=0)
            result = json.loads(resp.choices[0].message.content)
            return (str(result.get('answer', '')).strip(), str(result.get('source', '')).strip() or 'frozen_knowledge', str(result.get('reason', '')).strip())
        except Exception:
            legacy_prompt = f'You are a strict factual knowledge answering engine. Your internal knowledge base is strictly FROZEN at the end of the year 2015. You must answer the following question as if today is December 31, 2015. Do not mention any facts, events, or entities that occurred after 2015. Output ONLY the answer string.\n\nQuestion: {question}'
            try:
                resp = llm.chat.completions.create(model='deepseek-chat', messages=[{'role': 'user', 'content': legacy_prompt}], max_tokens=150, temperature=0)
                return (resp.choices[0].message.content.strip(), 'frozen_knowledge', 'legacy_fallback_prompt')
            except Exception:
                return ('', 'frozen_knowledge', '')

def _sparql_slice_probe(engine, sparql: str) -> str:
    """逐步回退法 + 格式嗅探器：锁定断点并读取Freebase原生数据格式"""
    prefix_match = re.search('PREFIX\\s+ns:.*?\\n', sparql)
    prefix = prefix_match.group(0) if prefix_match else 'PREFIX ns: <http://rdf.freebase.com/ns/>\n'
    select_match = re.search('SELECT\\s+DISTINCT\\s+\\?\\w+', sparql)
    select = select_match.group(0) if select_match else 'SELECT DISTINCT ?x'
    where_start = sparql.find('{')
    where_end = sparql.rfind('}')
    if where_start < 0 or where_end < 0:
        return 'Cannot parse SPARQL structure for execution tracing.'
    where_body = sparql[where_start + 1:where_end]
    lines = [l.strip() for l in where_body.split('\n') if l.strip() and (not l.strip().startswith('FILTER'))]
    filters = [l.strip() for l in where_body.split('\n') if l.strip() and 'FILTER' in l]
    triple_patterns = []
    for line in lines:
        if re.search('(ns:\\S+|\\\\?\\w+)\\s+(ns:\\S+)\\s+(ns:\\S+|\\\\?\\w+|"[^"]+".*)', line):
            triple_patterns.append(line.rstrip(' .'))
    if not triple_patterns:
        return ''
    report = []
    for i in range(1, len(triple_patterns) + 1):
        body_previous = '\n'.join(triple_patterns[:i - 1])
        body = '\n'.join(triple_patterns[:i] + filters)
        test_sparql = f'{prefix}{select}\nWHERE {{\n{body}\n}}'
        (bindings, _) = engine._query(test_sparql)
        count = len(bindings) if bindings else 0
        if count == 0:
            broken_rel = triple_patterns[i - 1]
            report.append(f'[EXECUTION BREAKPOINT]: The triple `{broken_rel}` or its combination with filters returned 0 results.')
            sniff_match = re.search('(\\?\\w+)\\s+(ns:\\S+)\\s+("[^"]+"(?:.*?)?|\\d+(?:\\.\\d+)?)', broken_rel)
            if sniff_match:
                (subj, pred, _) = sniff_match.groups()
                peek_query = f'{prefix} SELECT ?peek_val WHERE {{\n{body_previous}\n{subj} {pred} ?peek_val .\n}} LIMIT 3'
                try:
                    (peek_bindings, _) = engine._query(peek_query)
                    if peek_bindings:
                        samples = []
                        for b in peek_bindings:
                            val = b.get('peek_val', {})
                            v_str = val.get('value', 'UNKNOWN')
                            v_type = val.get('datatype', val.get('type', 'literal')).split('#')[-1]
                            samples.append(f'"{v_str}" (Type: {v_type})')
                        report.append(f'🔍 [FORMAT SNIFFER]: I queried `{pred}` without the strict value constraint. The actual data formats in Freebase are:')
                        report.append(f"   -> {', '.join(samples)}")
                        report.append('💡 [DIAGNOSIS HINT]: The datatype or string format in your SPARQL does not match the exact Freebase format above. Please rewrite using exact types (e.g., xsd:gYear) or use STR() / CONTAINS() / ORDER BY to bypass strict typing.')
                except Exception as e:
                    pass
            return '\n'.join(report)
    if filters:
        body_no_filter = '\n'.join(triple_patterns)
        test_no_filter = f'{prefix}{select}\nWHERE {{\n{body_no_filter}\n}}'
        (bindings, _) = engine._query(test_no_filter)
        if bindings:
            report.append(f'[EXECUTION BREAKPOINT]: All graph paths are connected, but the FILTER constraint returned 0 results.')
            filter_str = '\n'.join(filters)
            vars_in_filter = list(set(re.findall('\\?\\w+', filter_str)))
            if vars_in_filter:
                target_var = vars_in_filter[0]
                target_key = target_var.replace('?', '')
                peek_query = f'{prefix} SELECT {target_var} WHERE {{\n{body_no_filter}\n}} LIMIT 3'
                try:
                    (peek_bindings, _) = engine._query(peek_query)
                    if peek_bindings:
                        samples = []
                        for b in peek_bindings:
                            val = b.get(target_key, {})
                            v_str = val.get('value', 'UNKNOWN')
                            v_type = val.get('datatype', val.get('type', 'literal')).split('#')[-1]
                            samples.append(f'"{v_str}" (Type: {v_type})')
                        report.append(f'🔍 [FORMAT SNIFFER]: I sampled the raw values of `{target_var}` before the FILTER was applied. Here is what Freebase actually stores:')
                        report.append(f"   -> {', '.join(samples)}")
                        report.append('💡 [DIAGNOSIS HINT]: Your FILTER operator (e.g., > or =) crashed because of type mismatch (e.g., comparing string with integer/dateTime). Either fix the casting (e.g., xsd:float, xsd:gYear) or use ORDER BY instead of hard FILTERing.')
                except Exception as e:
                    pass
    return '\n'.join(report)

def _sparql_slice_probe_v2(engine, sparql: str) -> dict:
    """Progressively execute graph-path prefixes first, then add filters one by one."""
    (prefix, select, triple_patterns, filters) = _parse_sparql_components(sparql)
    if not triple_patterns:
        return {'parse_error': 'Cannot parse SPARQL structure for execution tracing.', 'steps': [], 'breakpoint': None}
    report = {'steps': [], 'breakpoint': None}
    for (i, triple) in enumerate(triple_patterns, start=1):
        test_sparql = _build_where_query(prefix, select, triple_patterns[:i])
        (bindings, _) = engine._query(test_sparql)
        count = len(bindings) if bindings else 0
        report['steps'].append({'kind': 'triple', 'index': i, 'component': triple, 'count': count})
        if count == 0:
            breakpoint = {'kind': 'triple', 'index': i, 'component': triple, 'working_prefix': triple_patterns[:i - 1], 'hint': 'The wrong relation or relation direction is likely inside this triple.'}
            if re.search('ns:[mg]\\.\\w+', triple):
                breakpoint['hint'] += ' This breakpoint is tied to a fixed entity constraint, so check whether the anchored relation or relation direction is wrong.'
            sniff_match = re.search('(\\?\\w+|ns:\\S+)\\s+(ns:\\S+)\\s+("[^"]+"(?:.*?)?|\\d+(?:\\.\\d+)?)', triple)
            if sniff_match:
                (subj, pred, _) = sniff_match.groups()
                peek_query = _build_where_query(prefix, 'SELECT ?peek_val', triple_patterns[:i - 1] + [f'{subj} {pred} ?peek_val'])
                samples = _sample_query_values(engine, peek_query, 'peek_val')
                if samples:
                    breakpoint['samples'] = samples
                    breakpoint['sample_note'] = f'Raw values for `{pred}` look like:'
                    breakpoint['hint'] = 'The value format in the SPARQL is likely too strict. Consider STR() / CONTAINS() / ORDER BY instead of exact typed matching.'
            report['breakpoint'] = breakpoint
            return report
    if filters:
        for (i, current_filter) in enumerate(filters, start=1):
            test_sparql = _build_where_query(prefix, select, triple_patterns, filters[:i])
            (bindings, _) = engine._query(test_sparql)
            count = len(bindings) if bindings else 0
            report['steps'].append({'kind': 'filter', 'index': i, 'component': current_filter, 'count': count})
            if count == 0:
                breakpoint = {'kind': 'filter', 'index': i, 'component': current_filter, 'working_prefix': triple_patterns, 'hint': 'Keep the graph path unchanged and rewrite only the filter/datatype/ranking constraint.'}
                vars_in_filter = list(dict.fromkeys(re.findall('\\?\\w+', current_filter)))
                if vars_in_filter:
                    target_var = vars_in_filter[0]
                    target_key = target_var.replace('?', '')
                    peek_query = _build_where_query(prefix, f'SELECT {target_var}', triple_patterns)
                    samples = _sample_query_values(engine, peek_query, target_key)
                    if samples:
                        breakpoint['samples'] = samples
                        breakpoint['sample_note'] = f'Raw values of `{target_var}` before filtering:'
                        breakpoint['hint'] = 'The FILTER is too strict or uses the wrong datatype cast. Keep the graph path and rewrite only the constraint.'
                report['breakpoint'] = breakpoint
                return report
    return report

def _reverse_semantic_check(sparql: str, question: str) -> str:
    """反向语义映射：将SPARQL转为自然语言，协助LLM定位意图偏差"""
    rels = re.findall('ns:([a-zA-Z_.]+)', sparql)
    rels = list(dict.fromkeys([r for r in rels if not r.startswith('m.')]))
    if not rels:
        return ''
    statements = []
    for rel in rels[:6]:
        parts = rel.split('.')
        readable = ' '.join(parts).replace('_', ' ')
        statements.append(f'Relation `{rel}` searches for `{readable}`')
    return f"Semantic Mismatch Detected: The question '{question}' asks for a specific intent, but your SPARQL queries these relations:\n" + '\n'.join(statements) + '\nCheck the PROBE REPORT for a relation that better matches the exact intent of the question.'

def _pick_best_tinc(cases: list, question: str, skeleton: str) -> dict:
    """选取最相似的 TINC 示例"""
    if not cases:
        return {}
    if len(cases) == 1:
        return cases[0]
    stops = {'what', 'who', 'which', 'when', 'where', 'how', 'is', 'the', 'a', 'an', 'in', 'of', 'for', 'to', 'was', 'did', 'that', 'and', 'or', 'not', 'from', 'by', 'on', 'at', 'with', 'has', 'have', 'had', 'be', 'been', 'are', 'its', 'it', 'this', 'their', 'there'}
    cur_words = set(re.findall('\\b\\w+\\b', question.lower())) - stops
    cur_words |= set(re.findall('\\b\\w+\\b', skeleton.lower())) - stops
    best_score = -1
    best_tinc = cases[0]
    for c in cases:
        c_q = c.get('question', '')
        c_sk = c.get('skeleton', '')
        from difflib import SequenceMatcher
        skel_sim = SequenceMatcher(None, skeleton.lower(), c_sk.lower()).ratio()
        score = skel_sim
        if score > best_score:
            best_score = score
            best_tinc = c
    return best_tinc

def _tinc_structural_diff(gen_sparql: str, best_tinc: dict) -> str:
    """比较生成的 SPARQL 与最佳示例之间的 AST 结构差异"""
    if not best_tinc:
        return ''
    tinc_sp = best_tinc.get('sparql', '')
    gen_triples = re.findall('(ns:\\S+\\s+ns:\\S+\\s+\\?\\w+|\\?\\w+\\s+ns:\\S+\\s+ns:\\S+)', gen_sparql)
    tinc_triples = re.findall('(ns:\\S+\\s+ns:\\S+\\s+\\?\\w+|\\?\\w+\\s+ns:\\S+\\s+ns:\\S+)', tinc_sp)
    diffs = []
    if len(gen_triples) != len(tinc_triples):
        diffs.append(f'STRUCTURAL MISMATCH: TINC example has {len(tinc_triples)} triple patterns, your SPARQL has {len(gen_triples)}. You may be missing intermediate nodes (CVT) or extra hops.')
    gen_has_filter = 'FILTER' in gen_sparql.upper()
    tinc_has_filter = 'FILTER' in tinc_sp.upper()
    if tinc_has_filter and (not gen_has_filter):
        diffs.append("STRUCTURAL MISMATCH: TINC example uses a FILTER constraint but yours doesn't.")
    gen_has_order = 'ORDER' in gen_sparql.upper()
    tinc_has_order = 'ORDER' in tinc_sp.upper()
    if tinc_has_order and (not gen_has_order):
        diffs.append('STRUCTURAL MISMATCH: Missing ORDER BY.')
    gen_vars = set(re.findall('\\?\\w+', gen_sparql))
    tinc_vars = set(re.findall('\\?\\w+', tinc_sp))
    if len(gen_vars) < len(tinc_vars):
        diffs.append(f'STRUCTURAL MISMATCH: TINC uses {len(tinc_vars)} variables, yours uses {len(gen_vars)}. You are likely missing an intermediate joining variable (like ?c).')
    if diffs:
        return 'STRUCTURAL ALIGNMENT FAILED (vs logical example):\n' + '\n'.join(diffs)
    return ''
import argparse
import json
import logging
import os
import re
from src.evidence import EvidenceJudge
from src.api import context
from src.utils import TokenUsageTracker, merge_token_usage_dicts, normalize_token_usage, summarize_token_usage, write_json
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('TRACER.Agent3')
_state = SimpleNamespace()

def _get_bundle(api_key: str, model: str):
    bundle_key = (api_key, model)
    cached_key = getattr(_state, 'bundle_key', None)
    bundle = getattr(_state, 'bundle', None)
    if bundle is None or cached_key != bundle_key:
        engine = FreebaseEngine()
        bundle = {'engine': engine, 'gen': Agent2SparqlGenerator(api_key, engine, model), 'judge': EvidenceJudge(api_key, engine), 'probe': Agent3PhysicalProbe(engine), 'diagnoser': Agent3LLMDiagnoser(api_key)}
        _state.bundle = bundle
        _state.bundle_key = bundle_key
    return bundle

def answer_question(idx: int, total: int, sample: dict, api_key: str, model: str):
    bundle = _get_bundle(api_key, model)
    engine = bundle['engine']
    gen = bundle['gen']
    judge = bundle['judge']
    probe = bundle['probe']
    diagnoser = bundle['diagnoser']
    q = sample.get('question', '')
    if is_grailqa():
        agent1_token_usage = normalize_token_usage(sample.get('agent1_token_usage'))
        agent2_token_tracker = TokenUsageTracker()
        stage3_token_tracker = TokenUsageTracker()
    bp_str = sample.get('retrieval_blueprint', '{}')
    bp = json.loads(bp_str) if isinstance(bp_str, str) else bp_str
    judge.start(q, bp)
    skeleton = bp.get('question_skeleton', q)
    entities = bp.get('topic_entities', {})
    best_tinc = _pick_best_tinc(bp.get('retrieved_cases', []), q, skeleton)
    logger.info(f'[{idx + 1}/{total}] {q[:80]}')
    trace_log = []
    is_accepted = False
    verified_mid_labels = _collect_verified_mid_labels(bp)
    if is_grailqa():
        first_pass_rounds = 2
    carryover_guidance = ''
    next_repair_context = None
    if is_grailqa():
        deferred_guidance = ''
        deferred_repair_context = None
    probe_report_dict = probe.probe(entities)
    probe_report = json.dumps(probe_report_dict, ensure_ascii=False, indent=2)
    tinc_examples = ''
    for (i, case) in enumerate(bp.get('retrieved_cases', [])):
        sp = case.get('sparql', '')
        sp_masked = re.sub('ns:m\\.\\w+', 'ns:<MID>', sp)
        rels = re.findall('ns:([a-zA-Z_.]+)', sp)
        rels = [rel for rel in rels if not rel.startswith('m.')]
        tinc_examples += f"Ex{i + 1}: Q={case.get('skeleton', '')[:100]}\nPath: {rels[:6]}\nSPARQL:\n{sp_masked[:300]}\n\n"
    if is_grailqa():
        for attempt in range(5):
            is_fallback = attempt == 4
            round_mode = 'first_pass' if attempt < first_pass_rounds else 'repair'
            if is_fallback:
                retrieval_candidates = _collect_retrieval_candidates(trace_log)
                logger.info('  [FALLBACK] LLM answer with retrieval-aware candidate selection')
                (answer_str, fallback_source, fallback_reason) = _run_fallback_answerer(api_key, q, retrieval_candidates, blueprint=bp, token_tracker=stage3_token_tracker)
                is_accepted = judge.evaluate_fallback(q, answer_str, fallback_source)
                trace_log.append({'attempt': attempt, 'answer': answer_str, 'is_fallback': True, 'fallback_source': fallback_source, 'fallback_reason': fallback_reason, 'retrieval_candidates_seen': retrieval_candidates})
                logger.info(f"  Fallback: {answer_str[:80]} ({('OK' if is_accepted else 'WRONG')})")
                break
            if attempt < first_pass_rounds:
                feedback = ''
                repair_context_for_round = None
            else:
                feedback_parts = [f"Attempt {t['attempt']}: Error={t.get('error', '')}" for t in trace_log]
                if carryover_guidance:
                    feedback_parts.append(carryover_guidance)
                feedback = '\n'.join(feedback_parts)
                repair_context_for_round = next_repair_context
            result = gen.generate(q, bp, feedback, probe_entities=entities, repair_context=repair_context_for_round, round_mode=round_mode, token_tracker=agent2_token_tracker)
            sparql = result.get('sparql', '')
            generated_sparql = sparql
            if not sparql:
                trace_log.append({'attempt': attempt, 'error': result.get('error', 'No SPARQL generated'), 'repair_context_used': repair_context_for_round})
                next_repair_context = None
                continue
            (answer_str, num_results, sparql_error) = _execute_sparql(engine, sparql)
            logger.info(f'  Attempt {attempt + 1}: {num_results} results' + (f' [SPARQL error: {sparql_error[:80]}]' if sparql_error else ''))
            if not answer_str:
                (aligned, fix_count) = semantic_auto_align(engine, sparql)
                if fix_count > 0 and aligned != sparql:
                    (aligned_ans, aligned_num, aligned_error) = _execute_sparql(engine, aligned)
                    sparql = aligned
                    answer_str = aligned_ans
                    num_results = aligned_num
                    sparql_error = aligned_error or sparql_error
                    logger.info(f'  [AUTO-ALIGN] Retested corrected query: {aligned_num} results')
                    if aligned_ans:
                        is_accepted = judge.evaluate(q, aligned_ans, aligned)
                        if is_accepted:
                            trace_log.append({'attempt': attempt, 'sparql': aligned, 'generated_sparql': generated_sparql, 'answer': aligned_ans, 'accepted': True, 'note': 'auto-aligned', 'sparql_diff_from_generated': _diff_sparql(generated_sparql, aligned)})
                            logger.info(f'  AUTO-ALIGN OK! {aligned_ans[:80]}')
                            break
            if answer_str:
                is_accepted = judge.evaluate(q, answer_str, sparql)
                if is_accepted:
                    trace_log.append({'attempt': attempt, 'sparql': sparql, 'generated_sparql': generated_sparql, 'answer': answer_str, 'accepted': True, 'sparql_diff_from_generated': _diff_sparql(generated_sparql, sparql)})
                    logger.info('  OK!')
                    break
            if not answer_str:
                error = 'SPARQL returned empty results'
                if sparql_error:
                    error += f' | SPARQL ERROR: {sparql_error[:150]}'
            else:
                error = judge.failure_feedback(sparql)
            trace_entry = {'attempt': attempt, 'sparql': sparql, 'generated_sparql': generated_sparql, 'answer': answer_str, 'error': error, 'repair_context_used': repair_context_for_round, 'sparql_diff_from_generated': _diff_sparql(generated_sparql, sparql)}
            if sparql != generated_sparql:
                trace_entry['note'] = 'auto-align-applied'
            deep_info = probe.deep_probe_ast(sparql, question=q)
            advanced_feedback = [judge.repair_evidence(sparql)]
            diagnostics = {'grounding': '', 'execution': {}, 'semantic': {}, 'tinc_structural_diff': ''}
            grounding_report = _grounding_feedback(sparql, verified_mid_labels)
            if grounding_report:
                diagnostics['grounding'] = grounding_report
                advanced_feedback.append(f'[MID GROUNDING FEEDBACK]\n{grounding_report}')
            if attempt == 1 and best_tinc:
                tinc_diff = _tinc_structural_diff(sparql, best_tinc)
                if tinc_diff:
                    diagnostics['tinc_structural_diff'] = tinc_diff
                    advanced_feedback.append(tinc_diff)
            execution_diag = {}
            semantic_diag = {}
            if attempt <= 3:
                if not answer_str:
                    execution_diag = _sparql_slice_probe_v2(engine, sparql)
                    diagnostics['execution'] = execution_diag
                    slice_feedback = _format_execution_feedback(execution_diag)
                    if slice_feedback:
                        advanced_feedback.append(f'[EXECUTION TRACE FEEDBACK]\n{slice_feedback}')
                else:
                    semantic_diag = diagnoser.semantic_cross_check(q, sparql, answer_str, token_tracker=stage3_token_tracker)
                    diagnostics['semantic'] = semantic_diag
                    sem_feedback = _format_semantic_feedback(semantic_diag)
                    if sem_feedback:
                        advanced_feedback.append(f'[SEMANTIC VALIDATION FEEDBACK]\n{sem_feedback}')
            trace_entry['diagnostics'] = diagnostics
            trace_log.append(trace_entry)
            combined = f'[TINC TEMPLATES - follow these patterns]:\n{tinc_examples}\n---\n{probe_report}\n\n[POST-FAILURE PROBE]:\n{deep_info}'
            if advanced_feedback:
                combined += '\n\n' + '\n\n'.join(advanced_feedback)
            logger.info('  [DIAGNOSER] Attempting correction...')
            corrected = diagnoser.diagnose(q, skeleton, sparql, error, combined, trace_log, token_tracker=stage3_token_tracker)
            localized_feedback = '\n\n'.join(advanced_feedback) if advanced_feedback else ''
            current_guidance = ''
            current_repair_context = None
            if corrected and corrected != sparql:
                (c_ans, _, c_err) = _execute_sparql(engine, corrected)
                candidate_diff = _diff_sparql(sparql, corrected)
                if c_ans:
                    is_accepted = judge.evaluate(q, c_ans, corrected)
                    if is_accepted:
                        trace_log.append({'attempt': attempt, 'sparql': corrected, 'generated_sparql': generated_sparql, 'answer': c_ans, 'accepted': True, 'note': 'diagnoser-fixed', 'sparql_diff_from_generated': _diff_sparql(generated_sparql, corrected), 'diagnoser_candidate_diff': candidate_diff})
                        logger.info(f'  DIAGNOSER FIXED! {c_ans[:80]}')
                        break
                trace_log[-1]['diagnoser_candidate_sparql'] = corrected
                trace_log[-1]['diagnoser_candidate_answer'] = c_ans
                trace_log[-1]['diagnoser_candidate_error'] = c_err or ('Returned empty results after correction' if not c_ans else f'Still wrong answer: {c_ans[:80]}')
                trace_log[-1]['diagnoser_candidate_diff'] = candidate_diff
                current_guidance = '[MANDATORY NEXT-ATTEMPT GUIDANCE]\nReuse the corrected candidate below as the starting point. Keep the working prefix path unchanged and only replace the localized broken triple/filter.\n' + (f'Localized feedback:\n{localized_feedback}\n' if localized_feedback else '') + f'Corrected candidate SPARQL:\n{corrected}'
                current_repair_context = _build_repair_context(sparql, execution_diag=execution_diag, semantic_diag=semantic_diag, candidate_sparql=corrected, localized_feedback=localized_feedback)
            elif localized_feedback:
                current_guidance = f'[MANDATORY NEXT-ATTEMPT GUIDANCE]\nDo not repeat the previous failing SPARQL. Use the localized feedback below to change only the broken triple/filter.\nLocalized feedback:\n{localized_feedback}'
                current_repair_context = _build_repair_context(sparql, execution_diag=execution_diag, semantic_diag=semantic_diag, localized_feedback=localized_feedback)
            if attempt < first_pass_rounds - 1:
                deferred_guidance = current_guidance
                deferred_repair_context = current_repair_context
                carryover_guidance = ''
                next_repair_context = None
            elif attempt == first_pass_rounds - 1:
                carryover_guidance = '\n\n'.join(filter(None, [deferred_guidance, current_guidance]))
                next_repair_context = current_repair_context or deferred_repair_context
                deferred_guidance = ''
                deferred_repair_context = None
            else:
                carryover_guidance = current_guidance
                next_repair_context = current_repair_context
        judge_usage = {'input': 0, 'output': 0, 'total': 0, 'calls': 0}
        for call in context().calls:
            request = json.loads(Path(call['path']).read_text())['request']
            if request.get('messages', [{}])[0].get('role') == 'system' and 'anchor_mappings' in request['messages'][-1].get('content', ''):
                usage = call['usage']
                judge_usage['input'] += usage.get('prompt_tokens', 0)
                judge_usage['output'] += usage.get('completion_tokens', 0)
                judge_usage['total'] += usage.get('total_tokens', 0)
                judge_usage['calls'] += 1
        stage3_token_tracker.add_usage(judge_usage)
        stage3_token_usage = stage3_token_tracker.as_dict()
        agent2_token_usage = agent2_token_tracker.as_dict()
        total_token_usage = merge_token_usage_dicts([agent1_token_usage, agent2_token_usage, stage3_token_usage])
        return (idx, {'sample_id': sample.get('sample_id', str(idx)), 'question': q, 'accepted': is_accepted, 'status': 'accepted' if is_accepted else 'fallback', 'reviews': judge.reviews, 'execution_evidence': judge.evidence_index, 'process_trace': trace_log, 'agent1_token_usage': agent1_token_usage, 'agent2_token_usage': agent2_token_usage, 'agent3_token_usage': stage3_token_usage, 'token_usage_total': total_token_usage}, int(is_accepted))
    else:
        for attempt in range(5):
            is_fallback = attempt == 4
            if is_fallback:
                retrieval_candidates = _collect_retrieval_candidates(trace_log)
                logger.info('  [FALLBACK] LLM answer with retrieval-aware candidate selection')
                (answer_str, fallback_source, fallback_reason) = _run_fallback_answerer(api_key, q, retrieval_candidates)
                is_accepted = judge.evaluate_fallback(q, answer_str, fallback_source)
                trace_log.append({'attempt': attempt, 'answer': answer_str, 'is_fallback': True, 'fallback_source': fallback_source, 'fallback_reason': fallback_reason, 'retrieval_candidates_seen': retrieval_candidates})
                logger.info(f"  Fallback: {answer_str[:80]} ({('OK' if is_accepted else 'WRONG')})")
                break
            feedback_parts = [f"Attempt {t['attempt']}: Error={t.get('error', '')}" for t in trace_log]
            if carryover_guidance:
                feedback_parts.append(carryover_guidance)
            feedback = '\n'.join(feedback_parts)
            result = gen.generate(q, bp, feedback, probe_entities=entities, repair_context=next_repair_context)
            sparql = result.get('sparql', '')
            generated_sparql = sparql
            if not sparql:
                trace_log.append({'attempt': attempt, 'error': result.get('error', 'No SPARQL generated'), 'repair_context_used': next_repair_context})
                next_repair_context = None
                continue
            (answer_str, num_results, sparql_error) = _execute_sparql(engine, sparql)
            logger.info(f'  Attempt {attempt + 1}: {num_results} results' + (f' [SPARQL error: {sparql_error[:80]}]' if sparql_error else ''))
            if not answer_str:
                (aligned, fix_count) = semantic_auto_align(engine, sparql)
                if fix_count > 0 and aligned != sparql:
                    (aligned_ans, aligned_num, aligned_error) = _execute_sparql(engine, aligned)
                    sparql = aligned
                    answer_str = aligned_ans
                    num_results = aligned_num
                    sparql_error = aligned_error or sparql_error
                    logger.info(f'  [AUTO-ALIGN] Retested corrected query: {aligned_num} results')
                    if aligned_ans:
                        is_accepted = judge.evaluate(q, aligned_ans, aligned)
                        if is_accepted:
                            trace_log.append({'attempt': attempt, 'sparql': aligned, 'generated_sparql': generated_sparql, 'answer': aligned_ans, 'accepted': True, 'note': 'auto-aligned', 'sparql_diff_from_generated': _diff_sparql(generated_sparql, aligned)})
                            logger.info(f'  AUTO-ALIGN OK! {aligned_ans[:80]}')
                            break
            if answer_str:
                is_accepted = judge.evaluate(q, answer_str, sparql)
                if is_accepted:
                    trace_log.append({'attempt': attempt, 'sparql': sparql, 'generated_sparql': generated_sparql, 'answer': answer_str, 'accepted': True, 'sparql_diff_from_generated': _diff_sparql(generated_sparql, sparql)})
                    logger.info('  OK!')
                    break
            if not answer_str:
                error = 'SPARQL returned empty results'
                if sparql_error:
                    error += f' | SPARQL ERROR: {sparql_error[:150]}'
            else:
                error = judge.failure_feedback(sparql)
            trace_entry = {'attempt': attempt, 'sparql': sparql, 'generated_sparql': generated_sparql, 'answer': answer_str, 'error': error, 'repair_context_used': next_repair_context, 'sparql_diff_from_generated': _diff_sparql(generated_sparql, sparql)}
            if sparql != generated_sparql:
                trace_entry['note'] = 'auto-align-applied'
            deep_info = probe.deep_probe_ast(sparql, question=q)
            advanced_feedback = [judge.repair_evidence(sparql)]
            diagnostics = {'grounding': '', 'execution': {}, 'semantic': {}, 'tinc_structural_diff': ''}
            grounding_report = _grounding_feedback(sparql, verified_mid_labels)
            if grounding_report:
                diagnostics['grounding'] = grounding_report
                advanced_feedback.append(f'[MID GROUNDING FEEDBACK]\n{grounding_report}')
            if attempt == 1 and best_tinc:
                tinc_diff = _tinc_structural_diff(sparql, best_tinc)
                if tinc_diff:
                    diagnostics['tinc_structural_diff'] = tinc_diff
                    advanced_feedback.append(tinc_diff)
            execution_diag = {}
            semantic_diag = {}
            if attempt <= 3:
                if not answer_str:
                    execution_diag = _sparql_slice_probe_v2(engine, sparql)
                    diagnostics['execution'] = execution_diag
                    slice_feedback = _format_execution_feedback(execution_diag)
                    if slice_feedback:
                        advanced_feedback.append(f'[EXECUTION TRACE FEEDBACK]\n{slice_feedback}')
                else:
                    semantic_diag = diagnoser.semantic_cross_check(q, sparql, answer_str)
                    diagnostics['semantic'] = semantic_diag
                    sem_feedback = _format_semantic_feedback(semantic_diag)
                    if sem_feedback:
                        advanced_feedback.append(f'[SEMANTIC VALIDATION FEEDBACK]\n{sem_feedback}')
            trace_entry['diagnostics'] = diagnostics
            trace_log.append(trace_entry)
            combined = f'[TINC TEMPLATES - follow these patterns]:\n{tinc_examples}\n---\n{probe_report}\n\n[POST-FAILURE PROBE]:\n{deep_info}'
            if advanced_feedback:
                combined += '\n\n' + '\n\n'.join(advanced_feedback)
            logger.info('  [DIAGNOSER] Attempting correction...')
            corrected = diagnoser.diagnose(q, skeleton, sparql, error, combined, trace_log)
            localized_feedback = '\n\n'.join(advanced_feedback) if advanced_feedback else ''
            carryover_guidance = ''
            next_repair_context = None
            if corrected and corrected != sparql:
                (c_ans, _, c_err) = _execute_sparql(engine, corrected)
                candidate_diff = _diff_sparql(sparql, corrected)
                if c_ans:
                    is_accepted = judge.evaluate(q, c_ans, corrected)
                    if is_accepted:
                        trace_log.append({'attempt': attempt, 'sparql': corrected, 'generated_sparql': generated_sparql, 'answer': c_ans, 'accepted': True, 'note': 'diagnoser-fixed', 'sparql_diff_from_generated': _diff_sparql(generated_sparql, corrected), 'diagnoser_candidate_diff': candidate_diff})
                        logger.info(f'  DIAGNOSER FIXED! {c_ans[:80]}')
                        break
                trace_log[-1]['diagnoser_candidate_sparql'] = corrected
                trace_log[-1]['diagnoser_candidate_answer'] = c_ans
                trace_log[-1]['diagnoser_candidate_error'] = c_err or ('Returned empty results after correction' if not c_ans else f'Still wrong answer: {c_ans[:80]}')
                trace_log[-1]['diagnoser_candidate_diff'] = candidate_diff
                carryover_guidance = '[MANDATORY NEXT-ATTEMPT GUIDANCE]\nReuse the corrected candidate below as the starting point. Keep the working prefix path unchanged and only replace the localized broken triple/filter.\n' + (f'Localized feedback:\n{localized_feedback}\n' if localized_feedback else '') + f'Corrected candidate SPARQL:\n{corrected}'
                next_repair_context = _build_repair_context(sparql, execution_diag=execution_diag, semantic_diag=semantic_diag, candidate_sparql=corrected, localized_feedback=localized_feedback)
            elif localized_feedback:
                carryover_guidance = f'[MANDATORY NEXT-ATTEMPT GUIDANCE]\nDo not repeat the previous failing SPARQL. Use the localized feedback below to change only the broken triple/filter.\nLocalized feedback:\n{localized_feedback}'
                next_repair_context = _build_repair_context(sparql, execution_diag=execution_diag, semantic_diag=semantic_diag, localized_feedback=localized_feedback)
        output = {'sample_id': sample.get('sample_id', str(idx)), 'question': q, 'is_accepted': is_accepted, 'process_trace': trace_log}
        output['reviews'] = judge.reviews
        output['execution_evidence'] = judge.evidence_index
        output['status'] = 'accepted' if is_accepted else 'fallback'
        return (idx, output, int(is_accepted))
