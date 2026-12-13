from types import SimpleNamespace
from src.utils import is_grailqa, get_llm_base_url, get_schema_path
import json, re, time, logging, os
from src.api import LoggedOpenAI as OpenAI
from src.kg import FreebaseEngine
from src.utils import get_bge_model_path
from src.utils import record_response_usage
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('Agent2_CWQ')
_bge_model = None

def _openai_compat_base_url() -> str:
    return get_llm_base_url()

def _build_cpu_helper_model(model_name: str):
    from sentence_transformers import SentenceTransformer
    attempts = [{'device': 'cpu', 'backend': 'torch', 'model_kwargs': {'low_cpu_mem_usage': False, 'device_map': None}}, {'device': 'cpu', 'model_kwargs': {'low_cpu_mem_usage': False, 'device_map': None}}, {'device': 'cpu', 'model_kwargs': {'low_cpu_mem_usage': False}}, {'device': 'cpu'}]
    last_exc = None
    for (idx, kwargs) in enumerate(attempts, start=1):
        try:
            return SentenceTransformer(model_name, **kwargs)
        except TypeError as exc:
            last_exc = exc
            logger.warning('BGE CPU helper init attempt %s incompatible kwargs=%s', idx, kwargs)
            continue
        except Exception as exc:
            last_exc = exc
            logger.warning('BGE CPU helper init attempt %s failed, retry next config. kwargs=%s reason=%s', idx, kwargs, exc)
            continue
    if last_exc is not None:
        raise last_exc
    raise RuntimeError('BGE CPU helper init failed with unknown reason.')

def _get_model():
    from src.utils import get_model
    return get_model()
_GENERIC = {'http', 'type.object', 'common.topic', 'kg.object', 'dataworld', 'rdf-syntax', 'rdf-schema', 'w3.org', 'rdf.freebase.com/key'}
if is_grailqa():
    SPARQL_RECIPE = '[SPARQL GENERATION RECIPE]\nOutput a Freebase SPARQL query to answer the question.\nJSON: {"sparql": "PREFIX ns: <http://rdf.freebase.com/ns/> ...", "explanation": "..."}\n\n[Freebase SPARQL BASICS]\n- PREFIX: PREFIX ns: <http://rdf.freebase.com/ns/>\n- Entity: ns:m.XXXXX (Freebase MID)\n- Relation: ns:relation.name (/ to .)\n- FILTER(!isLiteral(?x) OR langMatches(lang(?x), "en")) for strings\n- DISTINCT for unique results\n\n[CRITICAL RULES - VIOLATING ANY OF THESE MEANS FAILURE]\n1. BEFORE writing SPARQL, find the SIMILAR EXAMPLE whose question structure best matches.\n2. COPY its triple pattern EXACTLY: same number of hops, same variable structure, same join order.\n3. ONLY replace relation names and entity MIDs. Do NOT skip hops or change variable names.\n4. If the example uses a variable (like ?c) to connect two triples, YOU MUST do the same.\n5. If your SPARQL has fewer triple patterns than the example, you broke rule 2 - start over.\n6. Ensure the selected relations share the same namespace/domain if they belong to the same logical entity.\n7. For year/date constraints, prefer binding a variable and filtering conservatively unless the exact typed literal format is graph-verified.\n8. For numeric constraints, do not assume xsd:integer unless the graph evidence proves it; bind the value first and compare conservatively.\n9. Avoid ontology helper relations like common.topic.notable_types unless they appear in Verified Relations or are required by the copied example.\n10. For superlatives like largest / most recent / earliest, preserve the copied structure and rank on the answer-side value/date variable with ORDER BY and LIMIT 1.\n11. Probe-derived relations/classes come from the current question\'s real entity neighborhood. If they conflict with TINC examples, keep TINC structure but prefer probe-derived schema names.\n12. FIRST choose one TINC relation path candidate whose edge_count, answer class, constraint classes, and operator match the question. Then instantiate that path with verified relations.\n13. For GrailQA-style constraints, do not drop the constraint class/type triple. If a path candidate contains constraint_classes, keep the corresponding join/filter unless graph execution proves it impossible.\n14. If the question asks for the thing that USES/CONTAINS a known unit/entity, answer the container/system class; if it asks for the unit/entity UNDER a known system, answer the unit/entity class. Use the answer class hints to decide direction.\n15. For multi-hop questions, a one-hop query is only acceptable when all TINC path candidates are one-hop or the question has no constraint phrase.\n16. Use ONLY relation names that appear in Verified Relations, Global Candidate Relations, TINC Candidate Relations, TINC Graph Hints, Entity Connections, or the copied example. Do not invent, abbreviate, rename, generalize, or guess relation names.\n17. A phrase from the question is not a valid Freebase relation unless it appears verbatim in the allowed relation evidence above.\n18. If the exact relation is not available, reuse and instantiate the closest complete TINC relation path instead of creating a new relation.\n19. Keep the answer variable aligned with the wh-word focus. Do not make the topic entity, constraint entity, relation name, class name, domain name, or measurement system the answer unless the question explicitly asks for that exact type.\n20. For measurement questions, distinguish the slot exactly: if the question asks for a unit, return the unit; if it asks for a measurement system, return the system; if it asks for a dimension/type, return that dimension/type.\n\n[TINC INSTANTIATION MODE]\nTreat this step as template instantiation, not open-ended semantic answering.\n1. Decide the requested answer slot from the wh-word before writing SPARQL.\n2. Select one similar TINC example or TINC graph hint by graph shape.\n3. Copy that path shape first, including intermediate joins and constraint triples.\n4. Replace only the topic MIDs and relation/class IDs supported by the allowed graph evidence.\n5. Use class/schema IDs as type constraints unless the question explicitly asks for a class, type, domain, or system.\n6. The SELECT variable must be the requested answer node, not the topic entity, relation name, class label, or schema label.\n\n[ANSWER-SLOT AND DIRECTION CONTRACT]\n{answer_slot_contract}\n\n[ROUND POLICY]\n{round_policy_block}\n\n[SIMILAR EXAMPLES - COPY THEIR STRUCTURE, REPLACE ONLY VALUES]\n{examles}\n\n[GRAPH TRUTH - YOUR ALLOWED VALUES]\nTopic Entities: {entities}\nVerified Constant MIDs: {verified_mids_block}\nVerified Relations per Entity: {relations_block}\nGlobal Candidate Relations: {candidate_relations_block}\nProbe-derived Answer Classes: {probe_answer_classes_block}\nTINC Candidate Relations: {tinc_relations_block}\nTINC Graph Hints: {tinc_graph_hints_block}\nEntity Connections (shared tail entities - USE THESE TO BUILD JOIN PATHS): {connections_block}\nQuestion Skeleton: {skeleton}\nQuery Hints: {query_hints_block}\nRepair Context: {repair_block}\n\nGenerate SPARQL:\n'
else:
    SPARQL_RECIPE = '[SPARQL GENERATION RECIPE]\nOutput a Freebase SPARQL query to answer the question.\nJSON: {"sparql": "PREFIX ns: <http://rdf.freebase.com/ns/> ...", "explanation": "..."}\n\n[Freebase SPARQL BASICS]\n- PREFIX: PREFIX ns: <http://rdf.freebase.com/ns/>\n- Entity: ns:m.XXXXX (Freebase MID)\n- Relation: ns:relation.name (/ to .)\n- FILTER(!isLiteral(?x) OR langMatches(lang(?x), "en")) for strings\n- DISTINCT for unique results\n\n[CRITICAL RULES - VIOLATING ANY OF THESE MEANS FAILURE]\n1. BEFORE writing SPARQL, find the SIMILAR EXAMPLE whose question structure best matches.\n2. COPY its triple pattern EXACTLY: same number of hops, same variable structure, same join order.\n3. ONLY replace relation names and entity MIDs. Do NOT skip hops or change variable names.\n4. If the example uses a variable (like ?c) to connect two triples, YOU MUST do the same.\n5. If your SPARQL has fewer triple patterns than the example, you broke rule 2 - start over.\n6. Ensure the selected relations share the same namespace/domain if they belong to the same logical entity.\n7. For year/date constraints, prefer binding a variable and filtering conservatively unless the exact typed literal format is graph-verified.\n8. For numeric constraints, do not assume xsd:integer unless the graph evidence proves it; bind the value first and compare conservatively.\n9. Avoid ontology helper relations like common.topic.notable_types unless they appear in Verified Relations or are required by the copied example.\n10. For superlatives like largest / most recent / earliest, preserve the copied structure and rank on the answer-side value/date variable with ORDER BY and LIMIT 1.\n\n[SIMILAR EXAMPLES - COPY THEIR STRUCTURE, REPLACE ONLY VALUES]\n{examles}\n\n[GRAPH TRUTH - YOUR ALLOWED VALUES]\nTopic Entities: {entities}\nVerified Constant MIDs: {verified_mids_block}\nVerified Relations per Entity: {relations_block}\nGlobal Candidate Relations: {candidate_relations_block}\nTINC Candidate Relations: {tinc_relations_block}\nEntity Connections (shared tail entities - USE THESE TO BUILD JOIN PATHS): {connections_block}\nQuestion Skeleton: {skeleton}\nQuery Hints: {query_hints_block}\nRepair Context: {repair_block}\n\nGenerate SPARQL:\n'
_HELPER_RELATIONS = {'type.object.name', 'common.topic.alias', 'type.object.type', 'common.topic.notable_types'}

def _rel_to_text(rel: str) -> str:
    parts = rel.split('.')
    seen = []
    for p in parts:
        if p not in seen:
            seen.append(p)
    return ' '.join(seen).replace('_', ' ')

def verify_or_fix_relation(engine: FreebaseEngine, mid: str, rel: str) -> tuple:
    """Verify whether a relation exists on an entity and find the nearest repair if needed."""
    real_fwd = engine.get_relations(mid, 'forward')
    real_bwd = engine.get_relations(mid, 'backward')
    all_real = [r for r in real_fwd + real_bwd if not any((r.startswith(g) for g in _GENERIC))]
    if rel in all_real:
        return (True, rel, 1.0)
    if not all_real:
        return (False, rel, 0.0)
    model = _get_model()
    from sentence_transformers import util
    target_domain = rel.split('.')[0] if '.' in rel else ''
    t_emb = model.encode(_rel_to_text(rel), convert_to_tensor=True)
    c_embs = model.encode([_rel_to_text(r) for r in all_real], convert_to_tensor=True)
    scores = util.cos_sim(t_emb, c_embs)[0]
    for (i, cand_rel) in enumerate(all_real):
        cand_domain = cand_rel.split('.')[0] if '.' in cand_rel else ''
        if target_domain and cand_domain and (target_domain != cand_domain):
            scores[i] = scores[i] - 0.3
    best_idx = scores.argmax().item()
    return (False, all_real[best_idx], scores[best_idx].item())

def semantic_auto_align(engine: FreebaseEngine, sparql: str) -> tuple:
    """When SPARQL returns empty, verify entity-relation pairs and repair high-confidence mismatches."""
    fixed = sparql
    fix_count = 0
    mids_used = set(re.findall('ns:(m\\.\\w+)', fixed))
    for mid_raw in mids_used:
        mid_clean = mid_raw.replace('ns:', '')
        pattern = f'ns:{re.escape(mid_clean)}\\s+ns:([a-zA-Z_.]+)'
        for rel in set(re.findall(pattern, fixed)):
            if rel.startswith('m.'):
                continue
            (exists, fixed_rel, score) = verify_or_fix_relation(engine, mid_clean, rel)
            if not exists and score > 0.65:
                old = f'ns:{mid_clean} ns:{rel}'
                new = f'ns:{mid_clean} ns:{fixed_rel}'
                if old in fixed:
                    fixed = fixed.replace(old, new)
                    fix_count += 1
                    logger.info(f'  [AUTO-ALIGN] {mid_clean}: {rel} -> {fixed_rel} (score={score:.3f})')
    return (fixed, fix_count)

def _collect_verified_grounding(blueprint: dict) -> tuple:
    allowed_mids = {}
    probed_schema = blueprint.get('probed_schema', {})
    topic_entities = blueprint.get('topic_entities', {})
    for (mid, label) in topic_entities.items():
        allowed_mids[mid] = label
    for (mid, info) in probed_schema.items():
        allowed_mids[mid] = info.get('label', allowed_mids.get(mid, mid))
        for match in info.get('triple_matches', []):
            tail_mid = match.get('tail_mid')
            if tail_mid and (tail_mid.startswith('m.') or tail_mid.startswith('g.')):
                allowed_mids[tail_mid] = match.get('tail_label', tail_mid)
    for conn in blueprint.get('connections', []):
        tail_mid = conn.get('tail_mid')
        if tail_mid and (tail_mid.startswith('m.') or tail_mid.startswith('g.')):
            allowed_mids[tail_mid] = conn.get('tail_label', tail_mid)
    allowed_relations = set(blueprint.get('relations', []))
    allowed_relations.update(blueprint.get('tinc_relations', []))
    if is_grailqa():
        for item in blueprint.get('probe_answer_class_candidates', []) or []:
            cls = item.get('class') if isinstance(item, dict) else item
            if cls:
                allowed_relations.add(cls)
    for info in probed_schema.values():
        allowed_relations.update(info.get('relations', []))
    for case in blueprint.get('retrieved_cases', []):
        allowed_relations.update((rel for rel in re.findall('ns:([a-zA-Z_.]+)', case.get('sparql', '')) if not rel.startswith('m.') and (not rel.startswith('g.'))))
    if is_grailqa():
        hints = blueprint.get('tinc_graph_hints') or {}
        for item in hints.get('answer_class_candidates', []) or []:
            cls = item.get('class') if isinstance(item, dict) else ''
            if cls:
                allowed_relations.add(cls)
        for item in hints.get('constraint_class_candidates', []) or []:
            cls = item.get('class') if isinstance(item, dict) else ''
            if cls:
                allowed_relations.add(cls)
        for path in hints.get('relation_path_candidates', []) or []:
            if not isinstance(path, dict):
                continue
            allowed_relations.update(path.get('relations') or [])
            allowed_relations.update(path.get('answer_classes') or [])
            allowed_relations.update(path.get('constraint_classes') or [])
    allowed_relations.update(_HELPER_RELATIONS)
    return (allowed_mids, allowed_relations)

def _validate_generated_grounding(sparql: str, allowed_mids: dict, allowed_relations: set) -> dict:
    mids = list(dict.fromkeys(re.findall('ns:([mg]\\.\\w+)', sparql)))
    rels = [rel for rel in dict.fromkeys(re.findall('ns:([a-zA-Z_.]+)', sparql)) if not rel.startswith('m.') and (not rel.startswith('g.'))]
    if is_grailqa():
        type_mid_nodes = list(dict.fromkeys(re.findall('ns:type\\.object\\.type\\s+ns:([mg]\\.\\w+)', sparql or '')))
    unknown_mids = [mid for mid in mids if mid not in allowed_mids]
    unknown_rels = [rel for rel in rels if rel not in allowed_relations]
    bad_group_nodes = [mid for mid in mids if mid.startswith('g.')]
    if is_grailqa():
        return {'unknown_mids': unknown_mids, 'unknown_relations': unknown_rels, 'bad_group_nodes': bad_group_nodes, 'type_mid_nodes': type_mid_nodes, 'is_valid': not unknown_mids and (not unknown_rels) and (not bad_group_nodes) and (not type_mid_nodes)}
    else:
        return {'unknown_mids': unknown_mids, 'unknown_relations': unknown_rels, 'bad_group_nodes': bad_group_nodes, 'is_valid': not unknown_mids and (not unknown_rels) and (not bad_group_nodes)}

def _core_relation_count(sparql: str) -> int:
    rels = re.findall('ns:([A-Za-z_][A-Za-z0-9_]*(?:\\.[A-Za-z0-9_]+)+)', sparql or '')
    core = []
    for rel in rels:
        if rel.startswith(('m.', 'g.')):
            continue
        if rel in _HELPER_RELATIONS:
            continue
        if rel.startswith(('common.', 'type.', 'freebase.')):
            continue
        core.append(rel)
    return len(set(core))

def _validate_schema_shape(sparql: str, blueprint: dict) -> list:
    issues = []
    query_features = blueprint.get('query_features') or {}
    hints = blueprint.get('tinc_graph_hints') or {}
    paths = [p for p in hints.get('relation_path_candidates') or [] if isinstance(p, dict)]
    candidate_edge_counts = [int(p.get('edge_count') or len(p.get('relations') or [])) for p in paths]
    expected_edges = max(candidate_edge_counts[:4] or [0])
    core_count = _core_relation_count(sparql)
    if query_features.get('multi_constraint') and expected_edges >= 2 and (core_count < 2):
        issues.append(f'Generated query collapsed a multi-constraint question to {core_count} core relation(s); use a TINC path with at least 2 joins.')
    if query_features.get('argmax') or query_features.get('argmin'):
        upper = (sparql or '').upper()
        if 'ORDER BY' not in upper or 'LIMIT 1' not in upper:
            issues.append('Superlative question requires ORDER BY on the ranking variable and LIMIT 1.')
    return issues

def _format_grounding_rejection(issues: dict, allowed_mids: dict) -> str:
    if is_grailqa():
        lines = ['[GROUNDING REJECTION]', 'The previous SPARQL used constants or relations outside the verified search space. Regenerate while preserving the copied structure.', 'Every unknown relation or unknown constant listed below is FORBIDDEN in the next query.', 'Do not retry a forbidden relation with a shorter name, broader name, natural-language phrase, or guessed namespace.', 'Replace invalid relations only with relations visible in Verified Relations / Global Candidate Relations / TINC Candidate Relations / TINC Graph Hints.', 'If no visible relation fits, copy and instantiate the closest retrieved TINC SPARQL pattern instead of inventing a relation.']
    else:
        lines = ['[GROUNDING REJECTION]', 'The previous SPARQL used constants or relations outside the verified search space. Regenerate while preserving the copied structure.']
    if issues['bad_group_nodes']:
        lines.append('Never use `g.*` constants: ' + ', '.join((f'ns:{mid}' for mid in issues['bad_group_nodes'][:6])))
    if is_grailqa():
        if issues.get('type_mid_nodes'):
            lines.append('A Freebase MID was used as a type/class after type.object.type: ' + ', '.join((f'ns:{mid}' for mid in issues['type_mid_nodes'][:6])))
            lines.append('Only schema IDs such as ns:measurement_unit.measurement_system or ns:cvg.computer_videogame may appear after type.object.type.')
    if issues['unknown_mids']:
        lines.append('Unknown constant MIDs: ' + ', '.join((f'ns:{mid}' for mid in issues['unknown_mids'][:6])))
    if issues['unknown_relations']:
        lines.append('Unknown relations: ' + ', '.join((f'ns:{rel}' for rel in issues['unknown_relations'][:8])))
    if allowed_mids:
        preview = ', '.join((f'ns:{mid} ({label})' for (mid, label) in list(allowed_mids.items())[:10]))
        lines.append('Verified constant MIDs you may use: ' + preview)
    return '\n'.join(lines)

def _format_shape_rejection(issues: list) -> str:
    if not issues:
        return ''
    return 'The previous SPARQL ignored the expected GrailQA path/constraint shape. Regenerate by copying the best TINC relation path candidate. Keep the intended answer variable fixed, preserve constraint joins/type filters, and do not collapse a constrained multi-hop question into a one-hop query.\n' + '\n'.join((f'- {issue}' for issue in issues))

def _format_repair_block(repair_context: dict=None) -> str:
    if not repair_context:
        return '(No repair context; generate from the best matching example.)'
    mode = repair_context.get('mode', 'local_patch')
    lines = [f'[REPAIR MODE: {mode}]', 'Patch the base SPARQL locally. Do NOT rewrite the full structure unless the diagnostics explicitly say the structure itself is broken.']
    base_sparql = repair_context.get('base_sparql', '')
    if base_sparql:
        lines.append('Base SPARQL:')
        lines.append(base_sparql[:700])
    working_prefix = repair_context.get('working_prefix') or []
    if working_prefix:
        lines.append('Locked working prefix triples:')
        lines.extend((f'- {triple}' for triple in working_prefix[:6]))
    broken_component = repair_context.get('broken_component')
    if broken_component:
        lines.append(f'Localized broken component: {broken_component}')
    if repair_context.get('edit_scope'):
        lines.append('Allowed edit scope: ' + repair_context['edit_scope'])
    if repair_context.get('diagnostic_summary'):
        lines.append('Diagnostic summary:')
        lines.append(repair_context['diagnostic_summary'][:900])
    if repair_context.get('candidate_sparql'):
        lines.append('Candidate patch to refine:')
        lines.append(repair_context['candidate_sparql'][:700])
    return '\n'.join(lines)

def _format_round_policy(round_mode: str) -> str:
    mode = (round_mode or 'repair').strip().lower()
    if mode in {'first_pass', 'first-pass', 'agent1_style', 'first_pass_locked'}:
        return '\n'.join(['[ROUND MODE: FIRST-PASS LOCKED]', 'Treat this as a fresh Agent1-style pass.', 'Do not use repair context, prior failure text, or fallback-style relaxation.', 'Follow the strongest TINC template and blueprint evidence directly.', 'Keep the copied structure as close as possible to the matched example; only replace supported entities and relations.'])
    return '\n'.join(['[ROUND MODE: REPAIR]', 'Keep the working prefix stable and patch only the localized broken triple/filter or direction issue.', 'Do not rewrite the whole query when a local fix is enough.'])

def _infer_answer_phrase(question: str, skeleton: str='') -> str:
    text = (skeleton or question or '').strip().strip('?. ')
    text = re.sub('\\s+', ' ', text)
    patterns = ['^(?:which|what)\\s+(.+?)\\s+(?:is|are|was|were|does|do|did|has|have|had|can|could|would|will|uses?|supports?|published|released|belongs?|appears?|fits?|comes?|contains?|includes?|shares?|speaks?|owns?|builds?|employs?|uses)\\b', '^(?:which|what)\\s+(.+?)\\s+(?:with|from|for|by|of|in|under|using|used as|associated with)\\b', '^(?:name|find|list)\\s+(?:the\\s+|all\\s+of\\s+the\\s+|all\\s+)?(.+?)\\s+(?:that|which|whose|with|from|for|by|of|in|under|using)\\b', '\\b(?:what|which)\\s+([a-z][a-z0-9 _-]+?)$', '^(?:in|under|within)\\s+.+?,?\\s+(?:what|which)\\s+(.+)$', '^(?:what|which)\\s+(.+)$']
    for pattern in patterns:
        m = re.search(pattern, text, flags=re.I)
        if not m:
            continue
        phrase = m.group(1).strip(' ,')
        phrase = re.sub('^(?:is|are|was|were|the|a|an)\\s+', '', phrase, flags=re.I)
        phrase = re.sub('\\s+', ' ', phrase).strip()
        if phrase:
            return phrase[:120]
    return ''

def _format_answer_slot_contract(question: str, skeleton: str, blueprint: dict) -> str:
    phrase = _infer_answer_phrase(question, skeleton)
    hints = blueprint.get('tinc_graph_hints') or {}
    probe_classes = blueprint.get('probe_answer_class_candidates') or []
    answer_classes = []
    for item in (hints.get('answer_class_candidates') or [])[:5]:
        if isinstance(item, dict) and item.get('class'):
            answer_classes.append(item.get('class'))
    for item in probe_classes[:5]:
        if isinstance(item, dict) and item.get('class'):
            answer_classes.append(item.get('class'))
    answer_classes = list(dict.fromkeys(answer_classes))
    lines = ['This is the first-pass contract for Agent2. Satisfy it before choosing a relation.']
    if phrase:
        lines.append(f'Answer phrase from the question: {phrase}.')
    if answer_classes:
        lines.append('Candidate answer classes from graph evidence: ' + ', '.join(answer_classes[:8]) + '.')
    lines.extend(['Topic entities are constraints/anchors. Do not SELECT a topic entity unless the question explicitly asks for that entity.', 'The SELECT variable must be the variable whose type/path matches the answer phrase, not the entity after by/with/of/in/under.', 'Subject/object direction is part of the copied TINC template. If the copied or verified executable shape is ?answer ns:R ?entity, keep ?answer ns:R ?entity; do not flip it to ?entity ns:R ?answer.', 'If both a forward relation and an inverse/neighbor relation are available, choose the one that leaves ?value on the answer side.', "For questions like 'what X is ... by ENTITY' or 'which X has/uses/supports ENTITY', ?value is X and the ENTITY is the non-answer side.", "For questions asking 'what measurement system has unit U', ?value is measurement_unit.measurement_system and U is a non-answer unit. For questions asking 'which unit uses system S', ?value is the unit.", "For questions asking 'A is a type of which organization', ?value is organization.organization; organization_type is a constraint, not the answer.", 'Never put ns:m.* or ns:g.* after ns:type.object.type; type.object.type only accepts schema/class IDs.'])
    return '\n'.join(lines)

def _format_tinc_graph_hints(hints: dict) -> str:
    if not hints:
        return '(No TINC graph hints)'
    lines = []
    answers = hints.get('answer_class_candidates') or []
    if answers:
        formatted = []
        for item in answers[:6]:
            if not isinstance(item, dict):
                continue
            formatted.append(f"{item.get('class', '')} ({item.get('label', '')}, score={item.get('score', 0)})")
        if formatted:
            lines.append('Likely answer classes: ' + '; '.join(formatted))
    constraints = hints.get('constraint_class_candidates') or []
    if constraints:
        formatted = []
        for item in constraints[:6]:
            if not isinstance(item, dict):
                continue
            formatted.append(f"{item.get('class', '')} ({item.get('label', '')}, score={item.get('score', 0)})")
        if formatted:
            lines.append('Likely constraint classes: ' + '; '.join(formatted))
    paths = hints.get('relation_path_candidates') or []
    if paths:
        lines.append('TINC relation paths:')
        for path in paths[:8]:
            if not isinstance(path, dict):
                continue
            rels = path.get('relations') or []
            answer_classes = path.get('answer_classes') or []
            constraint_classes = path.get('constraint_classes') or []
            op = path.get('operator') or {}
            op_terms = [str(path.get('function') or 'none')]
            op_terms.extend((k for k in ('count', 'argmax', 'argmin', 'comparative') if op.get(k) is True))
            parts = [f"edge_count={path.get('edge_count', len(rels))}", f"relations={' -> '.join(rels[:6])}"]
            if answer_classes:
                parts.append(f"answer={','.join(answer_classes[:4])}")
            if constraint_classes:
                parts.append(f"constraints={','.join(constraint_classes[:4])}")
            if op_terms:
                parts.append(f"operator={','.join(op_terms)}")
            signature = str(path.get('path_signature') or '').strip()
            if signature:
                parts.append(f'signature={signature[:260]}')
            lines.append('- ' + ' | '.join(parts))
    domains = hints.get('domains') or []
    if domains:
        lines.append('TINC domains: ' + ', '.join(domains[:8]))
    functions = [f for f in hints.get('functions') or [] if f and f != 'none']
    if functions:
        lines.append('TINC functions/operators: ' + ', '.join(functions[:5]))
    return '\n'.join(lines) if lines else '(No TINC graph hints)'

class Agent2SparqlGenerator:
    if is_grailqa():

        def __init__(self, api_key: str, engine: FreebaseEngine, model: str='gpt-4o-mini'):
            self.llm = OpenAI(api_key=api_key, base_url=_openai_compat_base_url())
            self.model = model
            self.engine = engine
    else:

        def __init__(self, api_key: str, engine: FreebaseEngine, model: str='deepseek-chat'):
            self.llm = OpenAI(api_key=api_key, base_url=get_llm_base_url())
            self.model = model
            self.engine = engine
    if is_grailqa():

        def generate(self, question: str, blueprint: dict, history: str='', probe_entities: dict=None, repair_context: dict=None, round_mode: str='repair', token_tracker=None) -> dict:
            probed_schema = blueprint.get('probed_schema', {})
            entities = blueprint.get('topic_entities', {})
            (allowed_mids, allowed_relations) = _collect_verified_grounding(blueprint)
            round_mode_normalized = (round_mode or 'repair').strip().lower()
            entity_parts = []
            for (mid, name) in entities.items():
                role = probed_schema.get(mid, {}).get('role')
                if role:
                    entity_parts.append(f'{mid} ({name}, role={role})')
                else:
                    entity_parts.append(f'{mid} ({name})')
            entity_str = ', '.join(entity_parts) if entity_parts else 'N/A'
            skeleton = blueprint.get('question_skeleton', question)
            answer_slot_contract = _format_answer_slot_contract(question, skeleton, blueprint)
            query_hints = []
            q_lower = question.lower()
            query_features = blueprint.get('query_features') or {}
            years = re.findall('\\b(?:1[89]\\d{2}|20\\d{2})\\b', question)
            numbers = re.findall('(?<![A-Za-z])\\d[\\d,]*(?:\\.\\d+)?(?![A-Za-z])', question)
            non_year_numbers = [n for n in numbers if n not in years]
            if any((token in q_lower for token in ('largest', 'biggest', 'highest', 'most recent', 'latest', 'earliest', 'oldest', 'smallest'))):
                query_hints.append('Superlative detected: keep the copied graph pattern, then rank on the relevant numeric/date variable with ORDER BY and LIMIT 1.')
            if years:
                query_hints.append(f'Year constraint detected ({years[0]}): avoid forcing a typed literal unless verified; prefer binding a value/date node and filtering via STR/year-compatible logic.')
            if non_year_numbers:
                query_hints.append(f'Numeric constraint detected ({non_year_numbers[0]}): bind the numeric value first; do not assume xsd:integer unless a verified relation pattern proves it.')
            if any((info.get('role') == 'object' for info in probed_schema.values())):
                query_hints.append('Some topic entities come from object positions during probing. Treat this only as supporting evidence; do not reverse the copied relation direction unless the verified relation itself requires it.')
            if query_features.get('multi_constraint'):
                query_hints.append('Multi-constraint wording detected. Prefer a TINC path candidate with edge_count >= 2 and preserve all joining variables instead of collapsing to one relation.')
            if round_mode_normalized in {'first_pass', 'first-pass', 'agent1_style', 'first_pass_locked'}:
                query_hints.insert(0, 'Locked first-pass round: emulate the best Agent1 blueprint directly. Do not use repair history or diagnostic rewrites; instantiate the strongest TINC structure as-is.')
            else:
                query_hints.insert(0, 'Repair round: keep the working prefix stable and only patch the broken triple/filter suggested by diagnostics.')
            if query_features.get('operators'):
                query_hints.append('Question feature operators: ' + ', '.join((str(x) for x in query_features.get('operators', []) if x)))
            query_hints.append('Never introduce a constant MID unless it appears in Verified Constant MIDs, Entity Connections, or Probed Schema tails.')
            query_hints.append('Prefer verified relations first. If a relation is not in Verified Relations / Global Candidates / TINC Candidates, do not use it in the first-pass query.')
            query_hints.append('When TINC and probe-derived schema disagree, use TINC as the structural template and replace relation/class names with probe-derived candidates.')
            query_hints.append('If TINC Graph Hints show a likely answer class and the copied example uses type.object.type, preserve that answer-class constraint instead of dropping it.')
            query_hints.append('First-pass direction lock: after choosing a TINC path, keep its subject/object order unless graph evidence proves that exact order impossible.')
            query_hints.append('Before finalizing, verify that the SELECT variable is the wh-word answer slot and not the topic MID, an intermediate constraint node, or an inverse helper node.')
            query_hints_block = ' '.join(query_hints) if query_hints else '(No extra hints)'
            relations_block = ''
            if probed_schema:
                lines = []
                for mid in list(probed_schema.keys())[:5]:
                    info = probed_schema[mid]
                    label = info.get('label', mid)
                    role = info.get('role', 'unknown')
                    rels = info.get('relations', [])
                    lines.append(f"  {mid} ({label}, role={role}): {', '.join(rels[:8])}")
                relations_block = '\n'.join(lines)
            connections = blueprint.get('connections', [])
            connections_block = ''
            if connections:
                clines = []
                for c in connections[:10]:
                    clines.append(f"  {c['label_a']} -> {c['rel_a']} -> {c['tail_label']} <- {c['rel_b']} <- {c['label_b']}")
                connections_block = '\n'.join(clines)
            else:
                connections_block = '(No shared connections found between entities)'
            all_rels = blueprint.get('relations', [])
            if not all_rels and probed_schema:
                all_rels = []
                for info in probed_schema.values():
                    all_rels.extend(info.get('relations', []))
            tinc_relations = blueprint.get('tinc_relations', [])
            tinc_graph_hints = blueprint.get('tinc_graph_hints') or {}
            probe_answer_class_candidates = blueprint.get('probe_answer_class_candidates', []) or []
            probe_answer_class_ids = []
            probe_answer_class_lines = []
            for item in probe_answer_class_candidates[:8]:
                if isinstance(item, dict):
                    cls = item.get('class', '')
                    if not cls:
                        continue
                    probe_answer_class_ids.append(cls)
                    supports = item.get('support_relations') or []
                    support_text = f" via {', '.join(supports[:3])}" if supports else ''
                    probe_answer_class_lines.append(f"{cls} ({item.get('label', cls)}, score={item.get('score', 0)}{support_text})")
                elif item:
                    probe_answer_class_ids.append(str(item))
                    probe_answer_class_lines.append(str(item))
            probe_answer_classes_block = '; '.join(probe_answer_class_lines) if probe_answer_class_lines else '(No probe-derived answer classes)'
            hint_relations = []
            for item in tinc_graph_hints.get('answer_class_candidates', []) or []:
                if isinstance(item, dict) and item.get('class'):
                    hint_relations.append(item['class'])
            for item in tinc_graph_hints.get('constraint_class_candidates', []) or []:
                if isinstance(item, dict) and item.get('class'):
                    hint_relations.append(item['class'])
            for path in tinc_graph_hints.get('relation_path_candidates', []) or []:
                if not isinstance(path, dict):
                    continue
                hint_relations.extend(path.get('relations') or [])
                hint_relations.extend(path.get('answer_classes') or [])
                hint_relations.extend(path.get('constraint_classes') or [])
            candidate_relations = []
            for rel in list(all_rels) + list(probe_answer_class_ids) + list(tinc_relations) + list(hint_relations):
                if rel and rel not in candidate_relations:
                    candidate_relations.append(rel)
            candidate_relations_block = ', '.join(candidate_relations[:30]) if candidate_relations else '(No explicit candidate relations)'
            tinc_relations_block = ', '.join(tinc_relations[:20]) if tinc_relations else '(No TINC candidate relations)'
            tinc_graph_hints_block = _format_tinc_graph_hints(tinc_graph_hints)
            verified_mids_block = ', '.join((f'ns:{mid} ({label})' for (mid, label) in list(allowed_mids.items())[:20])) if allowed_mids else '(No verified constant mids)'
            repair_block = _format_repair_block(repair_context)
            round_policy_block = _format_round_policy(round_mode_normalized)
            if not relations_block and candidate_relations:
                relations_block = f"  (global fallback): {', '.join(candidate_relations[:20])}"
            cases = blueprint.get('retrieved_cases', [])
            examples = ''
            if cases:
                for (i, c) in enumerate(cases):
                    sp = c.get('sparql', '')
                    sp_masked = re.sub('ns:m\\.\\w+', 'ns:<MID>', sp)
                    rels = re.findall('ns:([a-zA-Z_.]+)', sp)
                    rels = [r for r in rels if not r.startswith(('m.', 'g.'))]
                    pattern = ' -> '.join(rels[:6])
                    profile = c.get('graph_profile') or c.get('graph_signature') or {}
                    answer_classes = [cls.get('id', '') for cls in profile.get('answer_classes', []) if isinstance(cls, dict) and cls.get('id')]
                    constraint_classes = [cls.get('id', '') for cls in profile.get('constraint_classes', []) if isinstance(cls, dict) and cls.get('id')]
                    graph_relations = c.get('graph_relations') or profile.get('relations') or []
                    examples += f'Example {i + 1}:\n'
                    examples += f"  Q: {c.get('skeleton', c.get('question', ''))[:120]}\n"
                    examples += f"  Relation Path: [{', '.join(rels[:6])}]\n"
                    examples += f"  Edge Count: {profile.get('edge_count', len(rels))}\n"
                    if answer_classes:
                        examples += f"  Answer Class: [{', '.join(answer_classes[:4])}]\n"
                    if constraint_classes:
                        examples += f"  Constraint Classes: [{', '.join(constraint_classes[:4])}]\n"
                    if graph_relations:
                        examples += f"  Graph Relations: [{', '.join(graph_relations[:6])}]\n"
                    if profile.get('path_signature'):
                        examples += f"  Typed Path: {str(profile.get('path_signature'))[:260]}\n"
                    examples += f'  Pattern: {pattern}\n'
                    examples += f'  SPARQL:\n{sp_masked[:400]}\n\n'
            else:
                examples = '(No similar examples)'
            sys_p = SPARQL_RECIPE.replace('{examles}', examples).replace('{entities}', entity_str).replace('{verified_mids_block}', verified_mids_block).replace('{relations_block}', relations_block).replace('{candidate_relations_block}', candidate_relations_block).replace('{probe_answer_classes_block}', probe_answer_classes_block).replace('{tinc_relations_block}', tinc_relations_block).replace('{tinc_graph_hints_block}', tinc_graph_hints_block).replace('{connections_block}', connections_block).replace('{skeleton}', skeleton).replace('{answer_slot_contract}', answer_slot_contract).replace('{round_policy_block}', round_policy_block).replace('{query_hints_block}', query_hints_block).replace('{repair_block}', repair_block)
            runtime_history = history
            grounding_rejections = []
            for attempt_idx in range(3):
                try:
                    usr_p = f"Question: {question}\n{runtime_history}\nOutput JSON with key 'sparql':"
                    resp = self.llm.chat.completions.create(model=self.model, messages=[{'role': 'system', 'content': sys_p}, {'role': 'user', 'content': usr_p}], response_format={'type': 'json_object'}, temperature=0.2, max_tokens=600)
                    record_response_usage(token_tracker, resp)
                    result = json.loads(resp.choices[0].message.content)
                    sparql = result.get('sparql', '')
                    if sparql:
                        issues = _validate_generated_grounding(sparql, allowed_mids, allowed_relations)
                        if not issues['is_valid']:
                            grounding_rejections.append({'attempt': attempt_idx + 1, 'issues': issues, 'candidate_sparql': sparql[:1200]})
                            logger.warning('Grounding rejected attempt %s: unknown_mids=%s unknown_relations=%s bad_group_nodes=%s type_mid_nodes=%s', attempt_idx + 1, issues.get('unknown_mids', [])[:6], issues.get('unknown_relations', [])[:8], issues.get('bad_group_nodes', [])[:6], issues.get('type_mid_nodes', [])[:6])
                            runtime_history = '\n'.join(filter(None, [history, _format_grounding_rejection(issues, allowed_mids)]))
                            continue
                        shape_issues = _validate_schema_shape(sparql, blueprint)
                        if shape_issues and attempt_idx < 2:
                            grounding_rejections.append({'attempt': attempt_idx + 1, 'issues': {'schema_shape': shape_issues}, 'candidate_sparql': sparql[:1200]})
                            logger.warning('Schema-shape rejected attempt %s: %s', attempt_idx + 1, '; '.join(shape_issues[:3]))
                            runtime_history = '\n'.join(filter(None, [history, _format_shape_rejection(shape_issues)]))
                            continue
                        return {'sparql': sparql, 'raw_response': result, 'grounding_issues': issues}
                except Exception as e:
                    logger.warning(f'Gen error: {e}')
                    time.sleep(1)
            return {'sparql': '', 'raw_response': {}, 'error': 'LLM generation failed or grounding validation rejected all attempts', 'grounding_rejections': grounding_rejections}
    else:

        def generate(self, question: str, blueprint: dict, history: str='', probe_entities: dict=None, repair_context: dict=None) -> dict:
            probed_schema = blueprint.get('probed_schema', {})
            entities = blueprint.get('topic_entities', {})
            (allowed_mids, allowed_relations) = _collect_verified_grounding(blueprint)
            entity_parts = []
            for (mid, name) in entities.items():
                role = probed_schema.get(mid, {}).get('role')
                if role:
                    entity_parts.append(f'{mid} ({name}, role={role})')
                else:
                    entity_parts.append(f'{mid} ({name})')
            entity_str = ', '.join(entity_parts) if entity_parts else 'N/A'
            skeleton = blueprint.get('question_skeleton', question)
            query_hints = []
            q_lower = question.lower()
            years = re.findall('\\b(?:1[89]\\d{2}|20\\d{2})\\b', question)
            numbers = re.findall('(?<![A-Za-z])\\d[\\d,]*(?:\\.\\d+)?(?![A-Za-z])', question)
            non_year_numbers = [n for n in numbers if n not in years]
            if any((token in q_lower for token in ('largest', 'biggest', 'highest', 'most recent', 'latest', 'earliest', 'oldest', 'smallest'))):
                query_hints.append('Superlative detected: keep the copied graph pattern, then rank on the relevant numeric/date variable with ORDER BY and LIMIT 1.')
            if years:
                query_hints.append(f'Year constraint detected ({years[0]}): avoid forcing a typed literal unless verified; prefer binding a value/date node and filtering via STR/year-compatible logic.')
            if non_year_numbers:
                query_hints.append(f'Numeric constraint detected ({non_year_numbers[0]}): bind the numeric value first; do not assume xsd:integer unless a verified relation pattern proves it.')
            if any((info.get('role') == 'object' for info in probed_schema.values())):
                query_hints.append('Some topic entities come from object positions during probing. Treat this only as supporting evidence; do not reverse the copied relation direction unless the verified relation itself requires it.')
            query_hints.append('Never introduce a constant MID unless it appears in Verified Constant MIDs, Entity Connections, or Probed Schema tails.')
            query_hints.append('Prefer verified relations first. If a relation is not in Verified Relations / Global Candidates / TINC Candidates, do not use it in the first-pass query.')
            query_hints_block = ' '.join(query_hints) if query_hints else '(No extra hints)'
            relations_block = ''
            if probed_schema:
                lines = []
                for mid in list(probed_schema.keys())[:5]:
                    info = probed_schema[mid]
                    label = info.get('label', mid)
                    role = info.get('role', 'unknown')
                    rels = info.get('relations', [])
                    lines.append(f"  {mid} ({label}, role={role}): {', '.join(rels[:8])}")
                relations_block = '\n'.join(lines)
            connections = blueprint.get('connections', [])
            connections_block = ''
            if connections:
                clines = []
                for c in connections[:10]:
                    clines.append(f"  {c['label_a']} -> {c['rel_a']} -> {c['tail_label']} <- {c['rel_b']} <- {c['label_b']}")
                connections_block = '\n'.join(clines)
            else:
                connections_block = '(No shared connections found between entities)'
            all_rels = blueprint.get('relations', [])
            if not all_rels and probed_schema:
                all_rels = []
                for info in probed_schema.values():
                    all_rels.extend(info.get('relations', []))
            tinc_relations = blueprint.get('tinc_relations', [])
            candidate_relations = []
            for rel in list(all_rels) + list(tinc_relations):
                if rel and rel not in candidate_relations:
                    candidate_relations.append(rel)
            candidate_relations_block = ', '.join(candidate_relations[:30]) if candidate_relations else '(No explicit candidate relations)'
            tinc_relations_block = ', '.join(tinc_relations[:20]) if tinc_relations else '(No TINC candidate relations)'
            verified_mids_block = ', '.join((f'ns:{mid} ({label})' for (mid, label) in list(allowed_mids.items())[:20])) if allowed_mids else '(No verified constant mids)'
            repair_block = _format_repair_block(repair_context)
            if not relations_block and candidate_relations:
                relations_block = f"  (global fallback): {', '.join(candidate_relations[:20])}"
            cases = blueprint.get('retrieved_cases', [])
            examples = ''
            if cases:
                for (i, c) in enumerate(cases):
                    sp = c.get('sparql', '')
                    sp_masked = re.sub('ns:m\\.\\w+', 'ns:<MID>', sp)
                    rels = re.findall('ns:([a-zA-Z_.]+)', sp)
                    rels = [r for r in rels if not r.startswith('m.')]
                    pattern = ' -> '.join(rels[:6])
                    examples += f'Example {i + 1}:\n'
                    examples += f"  Q: {c.get('skeleton', c.get('question', ''))[:120]}\n"
                    examples += f"  Relation Path: [{', '.join(rels[:6])}]\n"
                    examples += f'  Pattern: {pattern}\n'
                    examples += f'  SPARQL:\n{sp_masked[:400]}\n\n'
            else:
                examples = '(No similar examples)'
            sys_p = SPARQL_RECIPE.replace('{examles}', examples).replace('{entities}', entity_str).replace('{verified_mids_block}', verified_mids_block).replace('{relations_block}', relations_block).replace('{candidate_relations_block}', candidate_relations_block).replace('{tinc_relations_block}', tinc_relations_block).replace('{connections_block}', connections_block).replace('{skeleton}', skeleton).replace('{query_hints_block}', query_hints_block).replace('{repair_block}', repair_block)
            runtime_history = history
            for _ in range(3):
                try:
                    usr_p = f"Question: {question}\n{runtime_history}\nOutput JSON with key 'sparql':"
                    resp = self.llm.chat.completions.create(model=self.model, messages=[{'role': 'system', 'content': sys_p}, {'role': 'user', 'content': usr_p}], response_format={'type': 'json_object'}, temperature=0.2, max_tokens=600)
                    result = json.loads(resp.choices[0].message.content)
                    sparql = result.get('sparql', '')
                    if sparql:
                        issues = _validate_generated_grounding(sparql, allowed_mids, allowed_relations)
                        if not issues['is_valid']:
                            runtime_history = '\n'.join(filter(None, [history, _format_grounding_rejection(issues, allowed_mids)]))
                            continue
                        return {'sparql': sparql, 'raw_response': result, 'grounding_issues': issues}
                except Exception as e:
                    logger.warning(f'Gen error: {e}')
                    time.sleep(1)
            return {'sparql': '', 'raw_response': {}, 'error': 'LLM generation failed or grounding validation rejected all attempts'}
