"""Canonical MCQ v2 grammar shared by training and deterministic evaluation."""
import re
import unicodedata

MARKER = re.compile(
    r'(?:(?P<final>\bfinal\s+answer\b|最终答案|最终选项)'
    r'|(?P<ordinary>\b(?:correct\s+(?:answer|option)|answer)\b|正确答案|正确选项|答案))'
    r'(?=\s*(?:is\b|[:=]|是|为))',
    re.I,
)
CONNECTOR = re.compile(r'^\s*(?:(?:is\b|是|为)\s*)?[:=]?\s*', re.I)

def normalize_format(text):
    text = unicodedata.normalize('NFKC', text)
    text = text.replace('**', '').replace('`', '')
    return re.sub(r'\\boxed\s*\{([^{}]*)\}', r'\1', text).strip()

def atom(span, options, allow_description):
    span = span.strip()
    pure = re.fullmatch(r'[\(\[]?([A-Za-z])[\)\]]?[.!]?', span)
    if pure:
        option = pure.group(1).upper()
        return option if option in options else None
    if not allow_description:
        return None
    # Description must be separated from the option, never "Based" or "a blue car".
    start = re.match(r'^[\(\[]?([A-Za-z])(?:[\)\]](?:[.:\-])?\s+|[.:\-]\s+|[.)]\s*$)', span)
    if not start or start.group(1).upper() not in options:
        return None
    rest = span[start.end():]
    if re.search(r'\b(?:or|and)\s+[\(\[]?[A-F](?![A-Za-z])', rest, re.I):
        return None
    if re.search(r'(?:^|\n)\s*[A-F][.)]\s', rest):
        return None
    return start.group(1).upper()

def terminal_option(text, options):
    """An isolated final answer, not the last item of an option list."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    pure = atom(lines[-1], options, False)
    if pure:
        return pure
    paragraphs = re.split(r'\n\s*\n', text)
    if len(paragraphs) < 2 or '\n' in paragraphs[-1].strip():
        return None
    last = atom(paragraphs[-1], options, True)
    previous = atom(lines[-2], options, True)
    return last if last and (previous is None or previous == last) else None

def declaration_option(span, options):
    """Read the declaration line; repeated option lines must agree."""
    lines = [line.strip() for line in span.splitlines() if line.strip()]
    if not lines:
        return None
    value = atom(lines[0], options, True)
    if not value:
        return None
    if re.search(r'\b(?:or|and)\s+[\(\[]?[A-F](?![A-Za-z])', span, re.I):
        return None
    repeats = [atom(line, options, True) for line in lines[1:]]
    return value if all(r is None or r == value for r in repeats) else None

def extract_final_option(response, valid_options=('A', 'B', 'C', 'D')):
    options = set(valid_options)
    text = normalize_format(response)
    def result(option=None, source=None, status='missing', evidence=''):
        return dict(option=option, source=source, status=status, evidence=evidence)
    if not text:
        return result()
    tags = list(re.finditer(r'<answer>(.*?)</answer>', text, re.I | re.S))
    markers = list(MARKER.finditer(text)) if not tags else []
    if not tags and not markers and '\n' not in text:
        option = atom(text, options, True)
        if option:
            return result(option, 'whole', 'resolved', text)
    candidates = []
    if tags:
        candidates = [m.group(1).strip() for m in tags]
    elif markers:
        priority = 'final' if any(m.group('final') for m in markers) else 'ordinary'
        for i, m in enumerate(markers):
            if not m.group(priority):
                continue
            end = markers[i+1].start() if i+1 < len(markers) else len(text)
            candidates.append(CONNECTOR.sub('', text[m.end():end], count=1).strip())
    if candidates:
        values = [declaration_option(s, options) for s in candidates]
        if all(values) and len(set(values)) == 1:
            return result(values[0], 'explicit', 'resolved', ' | '.join(candidates))
        # A semantic declaration (e.g. "answer is 2") is not a conflicting
        # letter declaration. A later explicit terminal label may resolve it.
        starts_with_label = any(re.match(r'^[\(\[]?[A-F][\)\]]?(?![A-Za-z])', s, re.I) for s in candidates)
        terminal = terminal_option(text, options)
        if not any(values) and not starts_with_label and terminal:
            return result(terminal, 'terminal_after_text', 'resolved', text.splitlines()[-1])
        return result(source='explicit', status='ambiguous' if len(set(values)) > 1 else 'unrecognized_declaration', evidence=' | '.join(candidates))
    option = terminal_option(text, options)
    if option:
        return result(option, 'terminal', 'resolved', text.splitlines()[-1])
    return result()


PARSER_VERSION = 'mcq-answer-v2.2'

from functools import lru_cache

@lru_cache(maxsize=1)
def parser_sha256():
    import hashlib
    from pathlib import Path
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def grade_answer(response, gold, valid_options=('A', 'B', 'C', 'D')):
    """Extract without GT; compare afterwards. Clipping is deliberately external."""
    if not isinstance(response, str):
        raise TypeError('response must be text')
    extracted = extract_final_option(response, valid_options)
    gold_option = extract_final_option(str(gold), valid_options)['option']
    if gold_option is None:
        raise ValueError('ground truth must contain a valid option label')
    return dict(prediction=extracted['option'], gold=gold_option,
                correct=extracted['option'] is not None and extracted['option']==gold_option,
                extraction_status=extracted['status'], extraction_source=extracted['source'],
                parser_version=PARSER_VERSION, parser_sha256=parser_sha256())
