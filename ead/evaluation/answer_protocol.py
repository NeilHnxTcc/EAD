"""Task-typed, deterministic answer protocol shared by training and evaluation.

Routing never sees a model answer or ground truth. Prediction extraction never
sees ground truth. Unknown formats fail closed, with no semantic/LLM fallback.
"""
from functools import lru_cache
import hashlib
from pathlib import Path
import re

from . import mcq_answer_v2 as mcq

PROTOCOL_VERSION = 'answer-v2.2'
TASKS = ('mcq', 'count', 'yes_no')
MCQ_BENCHMARKS = {'vstar', 'hrbench-4k', 'hrbench-8k', 'mme-realworld',
                  'mme-realworld-cn', 'mme-realworld-lite', 'mmstar', 'cv-bench', 'mmvp'}
POPE_BENCHMARKS = {'pope', 'pope_adv', 'pope_pop', 'pope_random'}


@lru_cache(maxsize=1)
def protocol_sha256():
    digest = hashlib.sha256()
    for path in (Path(__file__), Path(mcq.__file__)):
        digest.update(path.name.encode()); digest.update(path.read_bytes())
    return digest.hexdigest()


def question_options(query):
    # Accept enumerated labels, not a list such as "(A, B, C, D)".
    query = mcq.normalize_format(query)
    pattern = r'(?<![A-Za-z0-9])(?:\(([A-Fa-f])\)|([A-F])[.):])\s*(?=\S)'
    labels = [(m.group(1) or m.group(2)).upper() for m in re.finditer(pattern, query)]
    unique = tuple(sorted(set(labels)))
    if len(unique) >= 2 and unique == tuple('ABCDEF'[:len(unique)]):
        return unique
    return ()


def resolve_task(record, benchmark=None):
    """Use explicit schema, choices, or a known benchmark's question contract."""
    query = str(record.get('query') or record.get('question') or '')
    options = question_options(query)
    explicit_options = record.get('valid_options')
    if explicit_options is not None:
        explicit_options = tuple(str(x).upper() for x in explicit_options)
        if len(explicit_options) < 2 or len(set(explicit_options)) != len(explicit_options) or any(x not in 'ABCDEF' or len(x)!=1 for x in explicit_options):
            raise ValueError('invalid valid_options schema')
        if options and options != explicit_options:
            raise ValueError('valid_options disagrees with enumerated question choices')
        options = explicit_options
    declared = record.get('answer_type') or record.get('task_type')
    question_type = record.get('question_type')
    if declared is None and question_type in TASKS:
        declared = question_type
    numeric_instruction = bool(re.search(r'answer\s+using\s+Arabic\s+numerals', query, re.I))
    inferred = 'mcq' if options else ('count' if numeric_instruction else None)
    bench = (benchmark or '').lower()
    if bench in POPE_BENCHMARKS:
        if inferred and inferred != 'yes_no':
            raise ValueError('POPE task contradicts question schema')
        inferred = 'yes_no'
    elif bench in MCQ_BENCHMARKS and inferred is None:
        inferred = 'mcq'
    if declared is not None:
        if declared not in TASKS:
            raise ValueError('unsupported answer_type')
        if inferred and inferred != declared:
            raise ValueError('answer_type contradicts question schema')
        inferred = declared
    if inferred is None:
        raise ValueError('missing or unsupported task metadata; no GT-based type inference')
    if inferred == 'mcq':
        options = options or (tuple('AB') if bench == 'mmvp' else tuple('ABCD'))
    elif options:
        raise ValueError('non-MCQ task has option labels')
    return inferred, options


def count_atom(span):
    """Arabic nonnegative integer, optionally in a narrow count declaration."""
    text = span.strip()
    pure = re.fullmatch(r'([0-9]+)[.!。]?', text)
    if pure:
        return int(pure.group(1))
    # These are answer-shaped clauses, not a search for arbitrary numerals.
    match = re.fullmatch(r'(?:there\s+(?:are|is)\s+(?:a\s+total\s+of\s+)?|a\s+total\s+of\s+)?'
                         r'([0-9]+)\s+([A-Za-z][A-Za-z\s-]*)[.!。]?', text, re.I)
    if not match:
        return None
    rest = match.group(2).lower()
    if re.search(r'\b(?:not|no|wrong|incorrect|maybe|perhaps|approximately|about|around|or|and|but|if|is|are|was|were|could|might|should|would|than|least|most)\b', rest):
        return None
    return int(match.group(1))


def yes_no_atom(span):
    text = span.strip()
    match = re.match(r'^(yes|no)(?=$|[\s,.!。])', text, re.I)
    if not match:
        return None
    remainder = text[match.end():]
    if remainder and not re.match(r'^\s*[,!.。]', remainder):
        return None
    if re.search(r'\b(?:yes\s+or\s+no|no\s+or\s+yes)\b', text, re.I):
        return None
    # Opposing standalone polarity in a continuation is a conflicting answer.
    opposite = 'no' if match.group(1).lower() == 'yes' else 'yes'
    if re.search(r'(?:^|[.!。]\s*)'+opposite+r'\s*(?:[,!.。]|$)', remainder, re.I):
        return None
    return match.group(1).lower()


def extract_scalar(response, task_type):
    text = mcq.normalize_format(response)
    atom = count_atom if task_type == 'count' else yes_no_atom
    def result(value=None, source=None, status='missing'):
        return dict(prediction=value, extraction_source=source, extraction_status=status)
    def declaration(span):
        lines = [x.strip() for x in span.splitlines() if x.strip()]
        if not lines:
            return None
        value = atom(lines[0])
        if value is None:
            return None
        repeats = [atom(x) for x in lines[1:]]
        return value if all(x is None or x == value for x in repeats) else None
    tags = list(re.finditer(r'<answer>(.*?)</answer>', text, re.I | re.S))
    markers = list(mcq.MARKER.finditer(text)) if not tags else []
    candidates = []
    if tags:
        candidates = [m.group(1).strip() for m in tags]
    elif markers:
        priority = 'final' if any(m.group('final') for m in markers) else 'ordinary'
        for i, marker in enumerate(markers):
            if marker.group(priority):
                end = markers[i+1].start() if i+1<len(markers) else len(text)
                candidates.append(mcq.CONNECTOR.sub('', text[marker.end():end], count=1).strip())
    if candidates:
        values = [declaration(x) for x in candidates]
        if all(x is not None for x in values) and len(set(values)) == 1:
            return result(values[0], 'explicit', 'resolved')
        return result(source='explicit', status='ambiguous' if len(set(values))>1 else 'unrecognized_declaration')
    if not text:
        return result()
    # Direct single-line answer or answer-first declaration: subsequent
    # answer-shaped lines may repeat, but cannot contradict it.
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    first = atom(lines[0])
    if first is not None:
        value = declaration(text)
        return result(value, 'whole' if len(lines)==1 else 'leading', 'resolved' if value is not None else 'ambiguous')
    # Terminal answer must occupy an independent paragraph. Never use the
    # last number occurring in an enumeration or unfinished reasoning.
    paragraphs = re.split(r'\n\s*\n', text)
    if len(paragraphs)>1 and '\n' not in paragraphs[-1].strip():
        value = atom(paragraphs[-1])
        if value is not None:
            previous = [atom(x) for x in lines[:-1]]
            if all(x is None or x == value for x in previous):
                return result(value, 'terminal', 'resolved')
            return result(source='terminal', status='ambiguous')
    return result()


def grade_answer(response, gold, valid_options=tuple('ABCD'), *, task_type='mcq'):
    if not isinstance(response, str):
        raise TypeError('response must be text')
    if task_type not in TASKS:
        raise ValueError('unsupported task type')
    if task_type == 'mcq':
        result = mcq.grade_answer(response, gold, valid_options)
    else:
        result = extract_scalar(response, task_type)
        gold_text = mcq.normalize_format(str(gold))
        if task_type == 'count':
            if not re.fullmatch(r'[0-9]+', gold_text):
                raise ValueError('count GT must be a nonnegative Arabic integer')
            target = int(gold_text)
        else:
            target = gold_text.lower()
            if target not in ('yes','no'):
                raise ValueError('yes_no GT must be yes or no')
        result.update(gold=target, correct=result['prediction'] is not None and result['prediction']==target,
                      parser_version=PROTOCOL_VERSION, parser_sha256=protocol_sha256())
    result.update(task_type=task_type, valid_options=list(valid_options) if task_type=='mcq' else [],
                  protocol_version=PROTOCOL_VERSION, protocol_sha256=protocol_sha256())
    return result
