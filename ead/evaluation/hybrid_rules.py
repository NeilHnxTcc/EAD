"""Frozen historical hybrid rules/prompts. No transport, credentials, or CLI."""
import re

MCQ_BENCHMARKS = [
    "hrbench-4k",
    "hrbench-8k",
    "vstar",
    "mme-realworld",
    "mme-realworld-cn",
    "mme-realworld-lite",
    "mmstar",
    "cv-bench",
    "zoombench",
]

POPE_BENCHMARKS = [
    "pope",
    "pope_adv",
    "pope_pop",
    "pope_random",
]

MMVP_BENCHMARKS = [
    "mmvp",
]

PROMPT_TEMPLATE = (
    "Your task is to judge whether the response expresses the same meaning "
    "as the answer of a question.\n"
    "The question is: {question}\n"
    "The answer is: {gt}\n"
    "The response is: {response}\n"
    "Please check and compare them and then judge. "
    "If the response is correct, your output should be Yes. "
    "Otherwise, your output should be No. Directly give me your output."
)

MCQ_PROMPT_TEMPLATE = (
    "You are judging a multiple-choice visual question.\n"
    "Question and options:\n{question}\n\n"
    "Correct option: {gt_label}\n"
    "Correct option text: {gt_text}\n\n"
    "Model response:\n{response}\n\n"
    "Judge whether the model response ultimately selects the correct option. "
    "Treat a response as correct if its final choice is option {gt_label} or "
    "if it clearly states the same option text. Ignore earlier analysis if a "
    "later final answer is clear. If the response clearly selects a different "
    "option, output No. Output only Yes or No."
)


def normalize_text(text):
    text = str(text or "").lower()
    text = re.sub(r"[\*_`\"'“”‘’\(\)\[\]\{\}:;,.!?/\\|-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_mcq_options(question):
    if not isinstance(question, str) or not question:
        return {}
    q = question.replace("<image>", " ")
    q = re.sub(r"\s+", " ", q).strip()
    marker_pattern = re.compile(
        r"(?<![A-Za-z0-9])(?:\(([A-F])\)|([A-F])\s*[:\).])\s*",
        flags=re.IGNORECASE,
    )
    markers = list(marker_pattern.finditer(q))
    options = {}
    for idx, marker in enumerate(markers):
        label = (marker.group(1) or marker.group(2)).upper()
        start = marker.end()
        end = markers[idx + 1].start() if idx + 1 < len(markers) else len(q)
        value = q[start:end].strip()
        value = re.split(
            r"\s+(?:Select the best answer|Respond with only|The best answer is|"
            r"根据图像|只需回答|最佳答案为|最佳答案是)",
            value,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        value = value.strip()
        value = value.strip(" ,;，；")
        value = re.sub(r"\s+", " ", value)
        if value and value.lower() != "nan":
            options[label] = value
    return options


def extract_first_option(text):
    if not text:
        return ""
    text = text.strip()
    if not re.search(r"(?i)\banswer\b|<answer>", text):
        option_labels = re.findall(r"(?:^|\s)([A-Fa-f])\s*:", text)
        if len(set(label.upper() for label in option_labels)) >= 2:
            return ""
    patterns = [
        r"<answer>\s*(?:\*\*)?\(?\s*([A-F])\s*\)?",
        r"(?:^|\b)(?:correct\s+)?(?:final\s+)?answer\s*(?:is|seems\s+to\s+be)?\s*[:：]?\s*(?:\*\*)?[\(\[]?\s*([A-F])\s*[\)\]]?(?:\s*[:：\.\)。）]|\s*\*\*|\s*$)",
        r"(?:^|\b)(?:therefore|thus|so),?\s+(?:the\s+)?(?:correct\s+)?(?:best\s+)?answer\s*(?:is)?\s*[:：]?\s*(?:\*\*)?[\(\[]?\s*([A-F])\s*[\)\]]?(?:\s*[:：\.\)。）]|\s*\*\*|\s*$)",
        r"(?:^|\b)(?:correct\s+)?(?:final\s+)?answer\s*(?:is|seems\s+to\s+be|:)?\s*(?:\*\*)?\(?\s*([A-F])\s*\)?(?:\s*[:\.\)]|\s*\*\*|\s*$)",
        r"(?:^|\b)(?:therefore|thus),?\s+(?:the\s+)?(?:best\s+)?answer\s*(?:is|:)?\s*(?:\*\*)?\(?\s*([A-F])\s*\)?(?:\s*[:\.\)]|\s*\*\*|\s*$)",
        r"(?:答案|正确答案|最佳答案|最佳选项|正确选项|最佳选择|最终选项)\s*(?:是|为)?\s*[:：]?\s*(?:\*\*)?[\(\[（]?\s*([A-F])\s*[\)\]）]?(?:\s*[:：\.\)。）]|\s*\*\*|\s*$)",
        r"(?:best\s+match|best\s+option|best\s+choice|correct\s+option|final\s+choice)\s*(?:is|:)?\s*(?:\*\*)?[\(（]?\s*([A-F])\s*[\)）]?(?:\s*[:\.\)]|\s*\*\*|\s*$)",
        r"(?:^|\b)(?:option|choice)\s*[\(\[]?\s*([A-F])\s*[\)\]]?\b",
        r"\*\*\s*[\(\[]?\s*([A-F])\s*[\)\]]?\s*[:\.\)。）]",
        r"\*\*\s*[\(\[]?\s*([A-F])\s*[\)\]]?\s*\*\*\s*$",
        r"(?:^|\n)\s*(?:\*\*)?[\(\[]?\s*([A-F])\s*[\)\]]?\s*[:\.\)。）]\s*[^\n]{1,160}\s*$",
        r"[\(\[（]\s*([A-F])\s*[\)\]）]\s*(?:[A-Z][^()\n]{2,}|[\u4e00-\u9fff][^()\n]{1,})",
        r"^\s*(?:\*\*)?[\(（]?\s*([A-F])\s*[\)）]?(?:\s*[:\.\)]|\s*\*\*|\s*$)",
    ]
    for pattern in patterns:
        matches = list(re.finditer(pattern, text, flags=re.IGNORECASE | re.DOTALL))
        if matches:
            return matches[-1].group(1).upper()

    parenthesized_options = re.findall(r"\(([A-Fa-f])\)", text)
    unique_parenthesized = {option.upper() for option in parenthesized_options}
    if len(unique_parenthesized) == 1:
        return parenthesized_options[-1].upper()
    return ""


def extract_option_by_text(answer, options):
    if not answer or not options:
        return ""
    answer_norm = normalize_text(answer)
    if not answer_norm:
        return ""

    cue_patterns = [
        r"(?:correct\s+)?(?:final\s+)?answer\s*(?:is|:)",
        r"(?:best\s+match|best\s+option|best\s+choice|correct\s+option)\s*(?:is|:)",
        r"\b(?:therefore|thus|so)\b,?",
        r"among\s+the\s+given\s+options",
    ]
    cue_positions = []
    for pattern in cue_patterns:
        cue_positions.extend(m.start() for m in re.finditer(pattern, answer, flags=re.IGNORECASE))
    has_final_cue = bool(cue_positions)
    final_region = answer[max(cue_positions) :] if has_final_cue else answer[-500:]
    final_norm = normalize_text(final_region)

    def option_hits(text_norm, allow_short=False):
        hits = []
        for label, option_text in options.items():
            opt = normalize_text(option_text)
            if len(opt) < 2:
                continue
            if not allow_short and len(opt) < 8 and len(opt.split()) < 2:
                continue
            if re.search(rf"(?<!\w){re.escape(opt)}(?!\w)", text_norm):
                hits.append(label)
        return hits

    final_hits = option_hits(final_norm, allow_short=has_final_cue)
    if len(set(final_hits)) == 1:
        return final_hits[0]

    all_hits = option_hits(answer_norm, allow_short=False)
    if len(set(all_hits)) == 1:
        return all_hits[0]

    return ""


def extract_mcq_prediction(question, answer):
    letter = extract_first_option(answer)
    if letter:
        return letter, "letter"
    options = parse_mcq_options(question)
    text_label = extract_option_by_text(answer, options)
    if text_label:
        return text_label, "option_text"
    return "", ""


def extract_mcq_option(answer):
    if not isinstance(answer, str) or not answer:
        return ""
    text = answer.strip()
    pattern = r"^[ (\[]*([A-F])(?:(?=$)|[\.\)\]]|(?:[\:\-]\s+))"
    match = re.match(pattern, text)
    if match:
        return match.group(1)
    return ""


def pope_extract(text):
    if not isinstance(text, str) or not text:
        return ""
    t = text.lstrip("*").strip()
    if t.lower().startswith("answer"):
        t = t[len("answer") :].lstrip(":").lstrip("*").strip()
    t_lower = t.lower()
    if t_lower.startswith("yes"):
        return "yes"
    if t_lower.startswith("no"):
        return "no"
    negative_patterns = [
        r"\b(?:does|do|did)\s+not\s+(?:show|contain|feature|include|have)\b",
        r"\bthere\s+(?:is|are|was|were)\s+no\b",
        r"\bno\s+[^.!?]{0,120}\b(?:visible|present)\b",
        r",\s*not\s+(?:a|an|the)\b",
    ]
    if any(re.search(pattern, t_lower) for pattern in negative_patterns):
        return "no"
    last = t.rstrip(".").rstrip("*").strip().split()[-1] if t.strip() else ""
    last = last.lstrip("*").rstrip("*").lower()
    if last in ("yes", "no"):
        return last
    return text.strip()


def mmvp_extract(text):
    if not isinstance(text, str) or not text:
        return ""
    t = text.strip().lower()
    match = re.search(r"\(([ab])\)", t)
    if match:
        return f"({match.group(1)})"
    match = re.search(r"\b([ab])\b", t)
    if match:
        return f"({match.group(1)})"
    return ""


def normalize_mmvp_option(text):
    pred = mmvp_extract(text)
    if not pred:
        return ""
    return pred.strip().lower().strip("()")


def first_letter_match(gt, answer):
    gt_val = extract_mcq_option(gt)
    pred_val = extract_first_option(answer)
    return bool(gt_val and pred_val and gt_val == pred_val)


def extract_answer(model_answer_raw):
    if "<answer>" in model_answer_raw:
        start = model_answer_raw.find("<answer>")
        end = model_answer_raw.find("</answer>")
        if start != -1 and end != -1:
            return model_answer_raw[start + len("<answer>") : end].strip()
    if "Answer:" in model_answer_raw:
        return model_answer_raw[model_answer_raw.find("Answer:") :].strip()
    return model_answer_raw.strip()


def normalize_judge_response(response_text):
    text = str(response_text or "").strip()
    match = re.match(r"^(yes|no)\b", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).capitalize()
    return text


def build_judge_prompt(question, gt, response, is_mcq=False):
    if is_mcq:
        gt_label = extract_mcq_option(gt)
        options = parse_mcq_options(question)
        gt_text = options.get(gt_label, "")
        if gt_label and gt_text:
            return MCQ_PROMPT_TEMPLATE.format(
                question=question,
                gt_label=gt_label,
                gt_text=gt_text,
                response=response,
            )
    return PROMPT_TEMPLATE.format(gt=gt, response=response, question=question)
