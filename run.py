"""Sequential TINC construction, Agent1, and Agent2/3 inference."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def inference_input(row, dataset):
    # Deliberately select inference fields; answer annotations are never passed on.
    if dataset == 'grailqa':
        return {'ID': str(row['ID']), 'question': row['question'],
            'allowed_entities': [{'mid': str(x['mid'])} for x in row['allowed_entities']],
            'test_sparql_usage_policy': 'entities_only_no_test_sparql_structure'}
    return {k: row[k] for k in ('ID', 'question', 'sparql', 'topic_entity', 'qid_topic_entity') if k in row}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, choices=['cwq', 'webqsp', 'grailqa'])
    parser.add_argument('--train', type=Path)
    parser.add_argument('--test', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--stage', choices=['all', 'tinc', 'agent1', 'agent3'], default='all')
    args = parser.parse_args()
    os.environ['TRACER_DATASET'] = args.dataset
    os.environ['TRACER_LLM_MODEL'] = 'deepseek-chat'
    os.environ['OPENAI_MODEL'] = 'deepseek-chat'
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    train = args.train or ROOT / 'data' / args.dataset / 'train.json'
    test = args.test or ROOT / 'data' / args.dataset / 'test.json'
    output = (args.output or ROOT / 'outputs' / args.dataset).resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ['TRACER_TINC_CASES_PATH'] = str(output / 'TINC.json')
    os.environ['TRACER_TINC_CACHE_DIR'] = str(output / '.cache')
    from src.api import context, set_context, write
    from src.utils import required_env, usage_summary

    if args.stage in ('all', 'tinc'):
        set_context()
        from src.tinc import build_cases
        build_cases(str(train), str(output / 'TINC.json'))
        if args.stage == 'tinc':
            return

    data = json.loads(test.read_text(encoding='utf-8'))
    if isinstance(data, dict):
        data = data.get('Questions', data.get('data', []))
    key = required_env('TRACER_API_KEY')
    agent1 = []
    if args.stage in ('all', 'agent1'):
        if not (output / 'TINC.json').is_file():
            raise ValueError('Build or supply TINC.json before Agent1')
        from src.agent1 import Agent1Parser
        from src.kg import FreebaseEngine
        agent = Agent1Parser(key, str(output / 'TINC.json'), FreebaseEngine(),
            'deepseek-chat', tinc_cache_dir=str(output / '.cache'))
        for i, row in enumerate(data):
            set_context()
            parsed = agent.parse(inference_input(row, args.dataset))
            blueprint, usage = parsed if args.dataset == 'grailqa' else (parsed, None)
            record = {'sample_id': str(row['ID']), 'question': row['question'],
                'retrieval_blueprint': json.dumps(blueprint, ensure_ascii=False),
                'runtime': {'llm_calls': context().calls}}
            if usage is not None:
                record['agent1_token_usage'] = usage
            agent1.append(record)
            print(f'Agent1 {i + 1}/{len(data)}', flush=True)
        write(output / 'Agent1.json', {'details': agent1})
        write(output / 'usage.json', usage_summary(agent1, []))
        if args.stage == 'agent1':
            return
    else:
        agent1 = json.loads((output / 'Agent1.json').read_text(encoding='utf-8'))['details']
        if [(str(x['sample_id']), x['question']) for x in agent1] != [(str(x['ID']), x['question']) for x in data]:
            raise ValueError('Agent1 records do not match the selected test set')

    from src.agent3 import answer_question
    agent3 = []
    for i, row in enumerate(agent1):
        set_context()
        _, record, _ = answer_question(i, len(agent1), row, key, 'deepseek-chat')
        record['runtime'] = {'llm_calls': context().calls}
        agent3.append(record)
        print(f'Agent3 {i + 1}/{len(agent1)}', flush=True)
    write(output / 'Agent3.json', {'details': agent3})
    write(output / 'usage.json', usage_summary(agent1, agent3))


if __name__ == '__main__':
    main()
