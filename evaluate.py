"""Unified offline Hits@1/F1 evaluation with empty-prediction handling."""
import argparse
import json
from pathlib import Path
import re


def load_rows(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if isinstance(data, dict):
        return data.get('details', data.get('Questions', data.get('data', [])))
    return data


def sample_id(row):
    return str(row.get('sample_id', row.get('ID', row.get('QuestionId', row.get('qid', '')))))


def exact_match(response, answers):
    clean = str(response or '').strip().replace(' ', '').lower()
    if not clean:
        return False
    for answer in answers:
        target = str(answer or '').strip().replace(' ', '').lower()
        if clean == target or clean in target or target in clean:
            return True
    return False


def calculate_f1(prediction, answers, dataset='cwq'):
    if not prediction.strip():
        return 0.0
    joined = ' '.join(prediction)
    matched = sum(exact_match(joined, [answer] if dataset == 'grailqa' else answer) for answer in answers)
    parts = [part.strip() for part in prediction.split(',') if part.strip()]
    if not parts:
        return 0.0
    precision = sum(exact_match(part, answers) for part in parts) / len(parts)
    recall = matched / len(answers) if answers else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def prediction_text(value, dataset):
    text = str(value or '')
    if dataset != 'webqsp' or '{' not in text:
        return text
    trimmed = text[text.find('{'):]
    try:
        obj = json.loads(trimmed)
        answer = obj['A']['Answer'] if 'A' in obj else obj['Answer']
        return ','.join(str(x) for x in answer) if isinstance(answer, list) else str(answer)
    except Exception:
        matches = list(re.finditer(r'"Answer":\s*["\']([^"\']+)["\']', trimmed))
        if matches:
            return matches[-1].group(1)
        found = re.search(r'"Answer":\s*(\[[^\]]+\])', trimmed, flags=re.S)
        if found:
            try:
                return ','.join(str(x) for x in json.loads(found.group(1)))
            except Exception:
                return ','.join(x.strip(' \'"') for x in found.group(1).strip('[]').split(',') if x.strip())
    return text


def reference_answers(row):
    if 'answer_aliases' in row:
        return row['answer_aliases']
    values = row.get('answers', row.get('answer', []))
    if isinstance(values, str):
        return [values]
    answers = []
    for value in values:
        if isinstance(value, dict):
            answer = value.get('entity_name') if 'entity_name' in value else value.get('answer', value.get('answer_argument', value.get('answer_id', '')))
            if answer:
                answers.append(str(answer))
            answers.extend(str(x) for x in value.get('aliases', []) if x)
        elif value:
            answers.append(str(value))
    if not answers:
        for parse in row.get('Parses', []):
            answers.extend(str(a.get('EntityName') or a.get('AnswerArgument') or '') for a in parse.get('Answers', []))
    return list(dict.fromkeys(x for x in answers if x))


def evaluate(dataset, test, predictions, mask_fallback=False):
    references = {sample_id(row): row for row in load_rows(test)}
    records = load_rows(predictions)
    seen = set()
    hits = 0
    f1 = 0.0
    for row in records:
        qid = sample_id(row)
        if qid in seen:
            raise ValueError('Duplicate sample ID: ' + qid)
        seen.add(qid)
        target = references[qid]
        if row['question'] != target.get('question', target.get('RawQuestion')):
            raise ValueError('Question mismatch: ' + qid)
        trace = row.get('process_trace') or []
        final = trace[-1] if trace else {}
        answer = '' if mask_fallback and final.get('is_fallback') else prediction_text(final.get('answer', ''), dataset)
        answers = reference_answers(target)
        hits += int(exact_match(answer, answers))
        f1 += calculate_f1(answer, answers, dataset)
    n = len(records)
    if not n:
        raise ValueError('No predictions')
    return {'N': n, 'hits_at_1': hits / n, 'f1': f1 / n}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, choices=['cwq', 'webqsp', 'grailqa'])
    parser.add_argument('--test', type=Path)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--mask-fallback', action='store_true')
    args = parser.parse_args()
    test = args.test or Path(__file__).parent / 'data' / args.dataset / 'test.json'
    print(json.dumps(evaluate(args.dataset, test, args.predictions, args.mask_fallback), indent=2))
