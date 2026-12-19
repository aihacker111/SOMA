"""Programmatic tasks with structured planning traces and exact answers: math, word problems, tracking, logic & recall."""

from __future__ import annotations

import random
import re
import zlib
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .tokenizer import SingleDigitBPETokenizer

REASONING_CATEGORIES = ("var_track", "arithmetic", "word_math", "logic", "grounded_ctx")
TRAIN_CATEGORIES = ("elementary", *REASONING_CATEGORIES)
_NUMERIC = {"elementary", "arithmetic", "word_math", "var_track", "gsm8k"}

_PEOPLE = ["Alex", "Maya", "Liam", "Nora", "Owen", "Zara", "Eli", "Tessa", "Kai", "Luna"]
_ITEMS = ["apples", "books", "marbles", "stickers", "pencils", "coins", "shells", "cards", "cookies", "stones"]
_DISTRACTORS = ["red pens", "blue hats", "toy cars", "paper clips", "green cups", "wooden blocks"]
_PROPERTIES = [
    "tall", "fast", "kind", "calm", "bright", "brave", "wise", "quick", "bold", "keen", "agile", "sharp",
]
_STAFF = ["Dr. Chen", "Prof. Patel", "Dr. Rossi", "Ms. Novak", "Mr. Sato", "Dr. Park"]
_PLACES = [
    "Team-A", "Team-B", "Team-C", "Oslo", "Kyoto", "Lima", "Bern", "Cairo", "Prague",
    "Lab-1", "Lab-2", "Lab-3", "Vault-X", "Vault-Y", "Vault-Z", "Node-7", "Node-8", "Node-9",
]


_ELEMENTARY_REPLY_TEMPLATES: Tuple[str, ...] = (
    "That comes out to {answer}!",
    "Easy enough - it works out to {answer}.",
    "Quick math: that gives {answer}!",
    "Working that out, you get {answer}.",
    "Nice and simple, that lands on {answer}!",
    "Putting those numbers together gives {answer}.",
    "Running through that, we get {answer}!",
    "So that equals {answer}.",
)
_MATH_REPLY_TEMPLATES: Tuple[str, ...] = (
    "Working through it step by step, that comes out to {answer}.",
    "Putting all the steps together, we get {answer}!",
    "That works out cleanly to {answer}.",
    "Following the math through, the result is {answer}.",
    "Once you work it out, you get {answer}!",
    "So after running the numbers, it lands on {answer}.",
    "Nice and clean: that gives {answer}!",
    "In the end, that brings us to {answer}.",
    "Walking through each part, you end up with {answer}.",
    "All worked out, the value is {answer}!",
    "Taking it one step at a time, we arrive at {answer}.",
    "Looks like it comes out to {answer}!",
)
# Logic / Yes-No templates MUST keep strictly one polarity word (`yes` xor `no`) for exact verification.
_YES_REPLY_TEMPLATES: Tuple[str, ...] = (
    "Yes, that follows directly from the facts!",
    "Yes, everything lines up to support it.",
    "Yes, based on what we have here, that holds true.",
    "Yes! Tracing the clues leads right there.",
    "Yes, it checks out step by step.",
    "Yes, putting the pieces together confirms it.",
)
_NO_REPLY_TEMPLATES: Tuple[str, ...] = (
    "No, the facts point the other way.",
    "No, that doesn't follow from what we're given.",
    "No, tracing it through shows it doesn't hold.",
    "No, looking closely at the clues rules that out.",
    "No, it doesn't line up with the facts here.",
    "No, the evidence just isn't there to support it.",
)
_CODE_REPLY_TEMPLATES: Tuple[str, ...] = (
    "Tracing the links through, the project code is {answer}.",
    "Following the chain all the way, it points to {answer}!",
    "That trail leads straight to project code {answer}.",
    "Checking each connection in order, we land on {answer}.",
    "Walking down the links, the matching code is {answer}!",
    "Everything in the chain connects up to {answer}.",
)
_QA_REPLY_TEMPLATES: Tuple[str, ...] = (
    "Looking at the options, it comes down to {answer}.",
    "That points right to {answer}!",
    "Based on the reasoning, the best fit is {answer}.",
    "Putting the clues together, we get {answer}.",
    "Out of the choices here, {answer} makes the most sense!",
    "So the right pick here is {answer}.",
    "Following that logic, it has to be {answer}.",
    "Clearly, {answer} is the one that fits best!",
)
_BOILERPLATE_ANSWER_RE = re.compile(
    r"^(?:(?:so|therefore|thus|hence|finally)[,:\s]+)?(?:the\s+)?(?:final\s+)?answer\s*(?:is|:)",
    flags=re.IGNORECASE,
)


def _pick_variant(seed_key: str, templates: Sequence[str]) -> str:
    return templates[zlib.crc32(seed_key.encode("utf-8")) % len(templates)]


def _extract_math_conclusion(thought: str, answer: str) -> Optional[str]:
    ans_nums = _NUMBER_RE.findall(re.sub(r"(?<=\d),(?=\d{3})", "", answer))
    if len(ans_nums) != 1:
        return None
    target = _normalize_number(ans_nums[0])
    stripped = thought.strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", stripped) if s.strip()]
    if len(sentences) < 2:
        return None
    last = sentences[-1]
    if not (15 <= len(last) <= 220) or len(last) >= 0.70 * len(stripped):
        return None
    if any(bad in last for bad in ("####", "<<", ">>", "\\", "=", "->")):
        return None
    low = last.lower()
    if low.startswith(("plan:", "step ", "check:", "start")) or _BOILERPLATE_ANSWER_RE.match(last):
        return None
    if re.search(r"\banswer\s*:", low):
        return None
    nums = [_normalize_number(n) for n in _NUMBER_RE.findall(re.sub(r"(?<=\d),(?=\d{3})", "", last))]
    if not nums or nums[-1] != target:
        return None
    return last if last[-1] in ".!?" else f"{last}."


def format_natural_math_reply(question: str, thought: str, answer: str, category: str = "gsm8k") -> str:
    ans_clean = answer.strip().rstrip(".") or answer.strip()
    extracted = _extract_math_conclusion(thought, ans_clean)
    if extracted is not None:
        return extracted
    templates = _ELEMENTARY_REPLY_TEMPLATES if category == "elementary" else _MATH_REPLY_TEMPLATES
    return _pick_variant(f"{category}|{question}|{ans_clean}", templates).format(answer=ans_clean)


def format_natural_yesno_reply(question: str, is_yes: bool) -> str:
    templates = _YES_REPLY_TEMPLATES if is_yes else _NO_REPLY_TEMPLATES
    return _pick_variant(f"logic|{question}|{int(is_yes)}", templates)


def format_natural_code_reply(question: str, code: str) -> str:
    clean_code = code.strip().rstrip(".") or code.strip()
    return _pick_variant(f"code|{question}|{clean_code}", _CODE_REPLY_TEMPLATES).format(answer=clean_code)


def format_natural_qa_reply(question: str, answer: str) -> str:
    ans_clean = answer.strip().rstrip(".") or answer.strip()
    return _pick_variant(f"qa|{question}|{ans_clean}", _QA_REPLY_TEMPLATES).format(answer=ans_clean)


def format_task_reply(category: str, question: str, trace: str, answer: str) -> str:
    if category in _NUMERIC:
        return format_natural_math_reply(question, trace, answer, category=category)
    if category == "logic":
        return format_natural_yesno_reply(question, answer.strip().lower() == "yes")
    return format_natural_code_reply(question, answer)


@dataclass
class VerifiableTask:
    category: str
    question: str
    answer: str
    context: str = ""
    steps_depth: int = 1
    reference_trace: str = ""

    @property
    def messages(self) -> List[Dict[str, str]]:
        return [{"role": "user", "content": self.question}]

    @property
    def reference_reply(self) -> str:
        reply = format_task_reply(self.category, self.question, self.reference_trace, self.answer)
        return f"<THINK>{self.reference_trace}</THINK>{reply}"


def _elementary(rng: random.Random, depth: int) -> VerifiableTask:
    op, word = rng.choice([("+", "plus"), ("+", "plus"), ("-", "minus"), ("*", "times")])
    top = 10 if op == "*" or rng.random() < 0.7 else 50
    a, b = rng.randint(0, top), rng.randint(0, top)
    if op == "-" and b > a:
        a, b = b, a
    result = {"+": a + b, "-": a - b, "*": a * b}[op]
    expr = rng.choice([f"{a} {op} {b}", f"{a} {op} {b}", f"{a}{op}{b}", f"{a} {word} {b}"])
    template = rng.choice(
        ["What's {}?", "What is {}?", "{} = ?", "{}", "Calculate {}.", "Compute {}", "How much is {}?", "Can you work out {}?"]
    )
    question = template.format(expr)
    if rng.random() < 0.35:
        question = question.lower().rstrip("?. ")
    return VerifiableTask(
        "elementary", question, str(result), reference_trace=f"Plan: compute {a} {op} {b}. {a} {op} {b} = {result}."
    )


def _arithmetic(rng: random.Random, depth: int) -> VerifiableTask:
    total = rng.randint(2, 25)
    expr, trace = str(total), [f"start={total}"]
    for step_idx in range(1, depth + 1):
        op, value = rng.choice("+-"), rng.randint(1, 19)
        prev = total
        total = total + value if op == "+" else total - value
        expr += f" {op} {value}"
        trace.append(f"step {step_idx}: {prev} {op} {value} = {total}")
    plan = f"Plan: evaluate {depth} operations left to right. " + "; ".join(trace) + f". Result = {total}."
    return VerifiableTask("arithmetic", f"Compute the exact result step by step: {expr}", str(total), "", depth, plan)


def _word_math(rng: random.Random, depth: int) -> VerifiableTask:
    person, friend = rng.sample(_PEOPLE, k=2)
    item = rng.choice(_ITEMS)
    distractor = rng.choice(_DISTRACTORS)
    dist_n = rng.randint(3, 18)
    total = rng.randint(10, 40)

    clauses = [f"{person} starts with {total} {item} and {dist_n} {distractor}."]
    steps = [f"start={total}"]
    for step_idx in range(1, depth + 1):
        kind = rng.choice(["packs", "add", "sub", "double" if total <= 45 else "sub"])
        if kind == "packs":
            packs, per_pack = rng.randint(2, 5), rng.randint(2, 9)
            gain = packs * per_pack
            clauses.append(f"Then {person} buys {packs} boxes with {per_pack} {item} in each box.")
            steps.append(f"step {step_idx}: +{packs}*{per_pack} = +{gain} -> {total + gain}")
            total += gain
        elif kind == "add":
            k = rng.randint(3, 20)
            clauses.append(f"Next {friend} gives {person} {k} more {item}.")
            steps.append(f"step {step_idx}: {total} + {k} = {total + k}")
            total += k
        elif kind == "double":
            clauses.append(f"After that, {person} doubles the number of {item}.")
            steps.append(f"step {step_idx}: {total} * 2 = {total * 2}")
            total *= 2
        else:
            k = rng.randint(1, max(1, min(18, total - 1)))
            clauses.append(f"Later {person} gives {k} {item} away.")
            steps.append(f"step {step_idx}: {total} - {k} = {total - k}")
            total -= k
    clauses.append(f"How many {item} does {person} have now?")
    trace = (
        f"Plan: track {person}'s {item} over {depth} steps (ignore {distractor}). "
        + "; ".join(steps)
        + f". Check: final count = {total}."
    )
    return VerifiableTask("word_math", " ".join(clauses), str(total), "", depth, trace)


def _var_track(rng: random.Random, depth: int) -> VerifiableTask:
    names = "abcdefghpqrs"[: depth + 1]
    value = rng.randint(1, 9)
    statements, trace = [f"{names[0]} = {value}"], [f"{names[0]}={value}"]
    for prev, cur in zip(names, names[1:]):
        op = rng.choice("+-*") if abs(value) <= 15 else rng.choice("+-")
        k = rng.randint(1, 5 if op == "*" else 9)
        result = {"+": value + k, "-": value - k, "*": value * k}[op]
        statements.append(f"{cur} = {prev} {op} {k}")
        trace.append(f"{cur}={value}{op}{k}={result}")
        value = result
    question = f"Track these steps carefully: {'; '.join(statements)}. What is {names[-1]}?"
    plan = f"Plan: track variables from {names[0]} to {names[-1]}. " + " -> ".join(trace) + "."
    return VerifiableTask("var_track", question, str(value), "", len(names) - 1, plan)


def _logic(rng: random.Random, depth: int) -> VerifiableTask:
    subject, other = rng.sample(_PEOPLE, k=2)
    props = rng.sample(_PROPERTIES, k=min(depth + 4, len(_PROPERTIES)))
    n_rules = min(depth, len(props) - 3)
    chain, distractor = props[: n_rules + 1], props[n_rules + 1 :]
    rules = [f"Everyone who is {a} is also {b}." for c in (chain, distractor) for a, b in zip(c, c[1:])]
    rng.shuffle(rules)
    if rng.random() < 0.5:
        target, answer = chain[-1], "Yes"
        trace = f"Plan: follow rules from {subject} ({chain[0]}). " + " -> ".join(chain) + " => Yes."
    else:
        target, answer = distractor[-1], "No"
        trace = (
            f"Plan: follow rules from {subject} ({chain[0]}). "
            f"{subject}: {' -> '.join(chain)}; {target} belongs to {other} => No."
        )
    return VerifiableTask(
        "logic",
        f"Based strictly on the rules, is {subject} {target}? Answer Yes or No.",
        answer,
        " ".join([f"{subject} is {chain[0]}.", f"{other} is {distractor[0]}.", *rules]),
        n_rules,
        trace,
    )


def _grounded_ctx(rng: random.Random, depth: int) -> VerifiableTask:
    hops = max(2, min(depth, 6))
    people = rng.sample(_STAFF, k=3)
    nodes = iter(rng.sample(_PLACES, k=3 * (hops - 1)))
    numbers = rng.sample(range(10, 100), k=3)
    sentences, chains = [], []
    for person, number in zip(people, numbers):
        code = f"{rng.choice(['AX', 'BR', 'KT', 'MZ', 'VL'])}-{number}"
        chain = [person, *(next(nodes) for _ in range(hops - 1)), code]
        chains.append(chain)
        sentences.append(f"{chain[0]} is assigned to {chain[1]}.")
        sentences += [f"{a} links to {b}." for a, b in zip(chain[1:-2], chain[2:-1])]
        sentences.append(f"{chain[-2]} uses project code {code}.")
    rng.shuffle(sentences)
    chain = rng.choice(chains)
    trace = f"Plan: trace links starting from {chain[0]}. " + " -> ".join(chain) + "."
    return VerifiableTask(
        "grounded_ctx",
        f"Follow the chain in the context: what is {chain[0]}'s project code?",
        chain[-1],
        " ".join(sentences),
        hops,
        trace,
    )


_GENERATORS: Dict[str, Callable[[random.Random, int], VerifiableTask]] = {
    "elementary": _elementary,
    "arithmetic": _arithmetic,
    "word_math": _word_math,
    "var_track": _var_track,
    "logic": _logic,
    "grounded_ctx": _grounded_ctx,
}


def generate_verifiable_task(
    rng: random.Random,
    category: Optional[str] = None,
    min_depth: int = 2,
    max_depth: int = 4,
    categories: Sequence[str] = REASONING_CATEGORIES,
) -> VerifiableTask:
    return _GENERATORS[category or rng.choice(categories)](rng, rng.randint(min_depth, max_depth))


# ---------------------------------------------------------------------- Multi-Fact, Contrastive & Abstention Memory Recall

_FACTS: Dict[str, Tuple[List[str], List[str], List[str], List[str]]] = {
    "name": (
        ["My name is {}.", "I'm {}.", "You can call me {}."],
        ["What's my name?", "Do you remember my name?", "What is my name?"],
        ["Your name is {}!", "Of course, you're {}.", "You told me your name is {}."],
        ["Minh", "Lan", "Anna", "Ben", "Sara", "David", "Linh", "Omar", "Yuki", "Elena", "Tom", "Huy", "Mai", "Noah"],
    ),
    "pet": (
        ["I have a {}.", "I live with my {}."],
        ["What pet do I have?", "Do you remember my pet?", "Which pet do I have?"],
        ["You have a {}!", "I remember, you live with a {}.", "You mentioned having a {}."],
        ["cat", "dog", "rabbit", "parrot", "turtle", "hamster", "goldfish", "pony"],
    ),
    "color": (
        ["My favorite color is {}.", "I really love the color {}."],
        ["What's my favorite color?", "Which color do I like most?", "What is my favorite color?"],
        ["Your favorite color is {}!", "You told me you really like {}.", "I remember it's {}."],
        ["red", "blue", "green", "yellow", "purple", "orange", "pink", "black"],
    ),
    "city": (
        ["I live in {}.", "I just moved to {}."],
        ["Where do I live?", "Which city do I live in?", "Do you remember where I live?"],
        ["You live in {}!", "I remember, you're in {}.", "You told me you live in {}."],
        ["Hanoi", "Paris", "Tokyo", "Lima", "Cairo", "Oslo", "Rome", "Delhi", "Seoul", "Vienna"],
    ),
    "number": (
        ["My lucky number is {}.", "Please remember the number {}."],
        ["What's my lucky number?", "Which number did I tell you?", "What is my lucky number?"],
        ["Your lucky number is {}!", "I've got it remembered: {}.", "You asked me to remember {}."],
        [str(n) for n in range(10, 100)],
    ),
}

_FACT_STMT_CLAUSE: Dict[str, str] = {
    "name": "my name is {}",
    "pet": "I have a {}",
    "color": "my favorite color is {}",
    "city": "I live in {}",
    "number": "my lucky number is {}",
}
_FACT_Q_CLAUSE: Dict[str, str] = {
    "name": "what is my name",
    "pet": "what pet do I have",
    "color": "what is my favorite color",
    "city": "where do I live",
    "number": "what is my lucky number",
}
_FACT_A_CLAUSE: Dict[str, str] = {
    "name": "your name is {}",
    "pet": "you have a {}",
    "color": "your favorite color is {}",
    "city": "you live in {}",
    "number": "your lucky number is {}",
}
_FACT_ABSTAIN_REPLIES: Dict[str, Tuple[str, ...]] = {
    "name": (
        "You haven't told me your name yet!",
        "I don't think you mentioned your name yet—what should I call you?",
        "You haven't shared your name with me so far.",
    ),
    "pet": (
        "You haven't told me if you have a pet yet!",
        "I don't recall you mentioning any pet so far.",
        "You haven't shared anything about a pet yet.",
    ),
    "color": (
        "You haven't told me your favorite color yet!",
        "I don't think you mentioned your favorite color so far.",
        "You haven't shared your favorite color with me yet.",
    ),
    "city": (
        "You haven't told me where you live yet!",
        "I don't think you mentioned which city you live in so far.",
        "You haven't shared your city with me yet.",
    ),
    "number": (
        "You haven't told me your lucky number yet!",
        "I don't think you mentioned a lucky number so far.",
        "You haven't shared a number for me to remember yet.",
    ),
}
_ACKS = ("Got it!", "Nice, I will remember that.", "Okay, I'll keep that in mind.", "Noted!")

_FILLER = [
    ("It is a nice day today.", "It really is! Do you have any plans?"),
    ("I had soup for lunch.", "That sounds warm and tasty."),
    ("I am a bit tired.", "Maybe a short rest would help."),
    ("I like walking in the park.", "Walking is a lovely way to relax."),
    ("I was reading a book.", "Nice! Was it a good story?"),
    ("The bus was late again.", "That is annoying. I hope you were not late."),
    ("I want to learn to cook.", "Great idea. You could start with something simple."),
]


def _maybe_casual_q(text: str, rng: random.Random) -> str:
    """~35% of questions use natural lowercase / no-question-mark chat style (`what is my name`)."""
    if rng.random() < 0.35:
        return text.lower().rstrip("? ")
    return text


def _combine_statement(k1: str, v1: str, k2: str, v2: str) -> str:
    s1 = _FACT_STMT_CLAUSE[k1].format(v1)
    s2 = _FACT_STMT_CLAUSE[k2].format(v2)
    return f"{s1[0].upper()}{s1[1:]} and {s2}."


def _combine_question(k1: str, k2: str, rng: random.Random) -> str:
    q1, q2 = _FACT_Q_CLAUSE[k1], _FACT_Q_CLAUSE[k2]
    q = f"{q1[0].upper()}{q1[1:]} and {q2}?"
    return _maybe_casual_q(q, rng)


def _combine_reply(k1: str, v1: str, k2: str, v2: str, rng: random.Random) -> str:
    a1 = _FACT_A_CLAUSE[k1].format(v1)
    a2 = _FACT_A_CLAUSE[k2].format(v2)
    lead = rng.choice(["", "I remember: ", "You shared that "])
    if lead:
        return f"{lead}{a1}, and {a2}."
    return f"{a1[0].upper()}{a1[1:]} and {a2}!"


@dataclass
class RecallDialogue:
    past: List[Dict[str, str]]
    question: Dict[str, str]
    answer: str
    reply: str
    answers: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.answers and self.answer:
            self.answers = (self.answer,)


def generate_recall_dialogue(
    rng: random.Random,
    n_facts: int = 3,
    n_filler: int = 2,
    multi_fact_prob: float = 0.40,
    abstain_prob: float = 0.0,
) -> RecallDialogue:
    """Conversation that states facts, moves on, and asks for 1-2 of them (or an unmentioned fact when abstain_prob>0)."""
    all_kinds = list(_FACTS)
    max_n = len(all_kinds) - 1 if abstain_prob > 0.0 else len(all_kinds)
    kinds = rng.sample(all_kinds, k=min(max(1, n_facts), max_n))
    values = {kind: rng.choice(_FACTS[kind][3]) for kind in kinds}

    turns: List[Tuple[str, str]] = []
    idx = 0
    if len(kinds) >= 2 and rng.random() < 0.45:
        k1, k2 = kinds[0], kinds[1]
        turns.append((_combine_statement(k1, values[k1], k2, values[k2]), rng.choice(_ACKS)))
        idx = 2
    for kind in kinds[idx:]:
        turns.append((rng.choice(_FACTS[kind][0]).format(values[kind]), rng.choice(_ACKS)))

    turns += rng.sample(_FILLER, k=min(n_filler, len(_FILLER)))
    first, rest = turns[0], turns[1:]
    rng.shuffle(rest)
    past = [
        {"role": role, "content": text}
        for turn in (first, *rest)
        for role, text in zip(("user", "assistant"), turn)
    ]

    missing = [k for k in all_kinds if k not in kinds]
    if abstain_prob > 0.0 and missing and rng.random() < abstain_prob:
        miss_k = rng.choice(missing)
        q_text = _maybe_casual_q(rng.choice(_FACTS[miss_k][1]), rng)
        r_text = rng.choice(_FACT_ABSTAIN_REPLIES[miss_k])
        return RecallDialogue(
            past=past,
            question={"role": "user", "content": q_text},
            answer="",
            reply=r_text,
            answers=(),
        )

    if len(kinds) >= 2 and rng.random() < multi_fact_prob:
        k1, k2 = rng.sample(kinds, k=2)
        v1, v2 = values[k1], values[k2]
        q_text = _combine_question(k1, k2, rng)
        r_text = _combine_reply(k1, v1, k2, v2, rng)
        return RecallDialogue(
            past=past,
            question={"role": "user", "content": q_text},
            answer=f"{v1} {v2}",
            reply=r_text,
            answers=(v1, v2),
        )

    kind = rng.choice(kinds)
    q_text = _maybe_casual_q(rng.choice(_FACTS[kind][1]), rng)
    val = values[kind]
    return RecallDialogue(
        past=past,
        question={"role": "user", "content": q_text},
        answer=val,
        reply=rng.choice(_FACTS[kind][2]).format(val),
        answers=(val,),
    )


# ---------------------------------------------------------------------- casual conversational dialogues

_CASUAL_GREETINGS = [
    ("hi", "Hey! How is your day going?"),
    ("hi!", "Hi there! What's on your mind today?"),
    ("hello", "Hello! Nice to chat with you. How are things?"),
    ("hello!", "Hello! Good to see you. How's everything going?"),
    ("hey", "Hey! What have you been up to today?"),
    ("hey there", "Hey there! Hope you're having a great day."),
    ("good morning", "Good morning! Hope your day is off to a good start."),
    ("good evening!", "Good evening! Winding down for the night, or still busy?"),
    ("yo", "Hey! What's new with you?"),
    ("hi there", "Hi! Glad you stopped by. What would you like to talk about?"),
    ("hello there", "Hello! How is everything going on your end?"),
]
_CASUAL_CHECKINS = [
    ("how are you", "I'm doing well, thanks for asking! How about you?"),
    ("how are you?", "Doing great over here! How is your day going so far?"),
    ("how are you doing today?", "I'm doing really well! What have you been up to?"),
    ("I'm good, how about you", "Glad to hear you're doing well! I'm doing great too. Anything fun planned today?"),
    ("I'm fine, how about you", "Good to hear! I'm doing well too. What would you like to chat about?"),
    ("what's up", "Not much, just ready to chat or help out! What's new with you?"),
    ("how's it going?", "Going smoothly! How is your day treating you so far?"),
]
_CASUAL_GRATITUDE = [
    ("thanks!", "You're very welcome! Glad that helped."),
    ("thank you so much", "Anytime! Let me know if anything else comes up."),
    ("appreciate it", "Happy to help!"),
    ("thx", "No problem at all!"),
]
_CASUAL_FAREWELLS = [
    ("bye", "See you later! Take care."),
    ("see you later!", "Catch you later, have a wonderful rest of your day!"),
    ("good night", "Good night! Get some good rest."),
    ("talk later", "Sounds good! Catch up with you next time."),
]
_CASUAL_MOODS = [
    ("I am a bit tired today.", "Long day? It sounds like you could really use a breather and some rest."),
    ("I'm feeling really happy today!", "That's awesome to hear! What made today such a good one?"),
    ("I'm bored.", "Want to chat about a topic you like, brainstorm something fun, or try a quick puzzle?"),
    ("Work has been stressful lately.", "That wears you down fast. Make sure you carve out a little quiet time too."),
    ("It's raining outside.", "Cozy weather, at least! Great excuse for a warm drink and staying indoors."),
    ("I want to have a short conversation.", "I'd love to! What's on your mind right now?"),
    ("Let's just chat for a bit.", "Sure thing! Tell me what you've been up to lately."),
]
_CASUAL_FOLLOWUPS = [
    ("Pretty good, just relaxing.", "Nice! Are you reading, watching, or listening to anything good?"),
    ("A bit busy with work.", "Hang in there! Hopefully things lighten up soon so you can catch a break."),
    ("Just wanted to say hi.", "Always nice to hear a quick hello! Hope your day goes smoothly."),
    ("I'm thinking about grabbing some food.", "Good call, anything specific you're craving right now?"),
    ("Not much, just hanging out.", "Sounds peaceful. Any fun plans for the rest of the day?"),
    ("I'm learning something new today.", "That sounds exciting! What are you diving into?"),
]
_CASUAL_THOUGHTS = {
    "greet": [
        "The user is saying hello. Respond warmly and naturally.",
        "Friendly greeting: match their tone and invite conversation.",
    ],
    "checkin": [
        "The user is asking how I'm doing. Answer warmly and ask about their day.",
        "Casual check-in: give a friendly reply and keep the chat flowing.",
    ],
    "thanks": ["The user is thanking me. Acknowledge warmly."],
    "bye": ["The user is saying goodbye. Wish them well."],
    "mood": ["The user is sharing how they feel or what they want to do. Respond empathetically and naturally."],
    "followup": ["Respond directly and naturally to what they just shared."],
}


def generate_casual_think_dialogue(rng: random.Random) -> List[Dict[str, str]]:
    """Short everyday conversations (mostly direct natural replies, occasionally with concise `<THINK>`)."""
    kind = rng.choice(["greet", "checkin", "checkin", "thanks", "bye", "mood", "mood"])
    pools = {
        "greet": _CASUAL_GREETINGS,
        "checkin": _CASUAL_CHECKINS,
        "thanks": _CASUAL_GRATITUDE,
        "bye": _CASUAL_FAREWELLS,
        "mood": _CASUAL_MOODS,
    }
    user_msg, reply = rng.choice(pools[kind])
    use_think = rng.random() < 0.20
    if kind == "greet" and rng.random() < 0.45:
        u2, r2 = rng.choice(_CASUAL_CHECKINS)
        a2 = f"<THINK>{rng.choice(_CASUAL_THOUGHTS['checkin'])}</THINK>{r2}" if use_think else r2
        return [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": reply},
            {"role": "user", "content": u2},
            {"role": "assistant", "content": a2},
        ]
    if kind in ("greet", "checkin") and rng.random() < 0.40:
        u2, r2 = rng.choice(_CASUAL_FOLLOWUPS)
        a2 = f"<THINK>{rng.choice(_CASUAL_THOUGHTS['followup'])}</THINK>{r2}" if use_think else r2
        return [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": reply},
            {"role": "user", "content": u2},
            {"role": "assistant", "content": a2},
        ]
    a1 = f"<THINK>{rng.choice(_CASUAL_THOUGHTS[kind])}</THINK>{reply}" if use_think else reply
    return [{"role": "user", "content": user_msg}, {"role": "assistant", "content": a1}]


def generate_casual_warmup(rng: random.Random, max_turns: int = 2) -> List[Dict[str, str]]:
    u1, r1 = rng.choice(_CASUAL_GREETINGS if rng.random() < 0.65 else _CASUAL_CHECKINS)
    msgs = [{"role": "user", "content": u1}, {"role": "assistant", "content": r1}]
    if max_turns >= 2 and rng.random() < 0.45:
        u2, r2 = rng.choice(_CASUAL_CHECKINS if rng.random() < 0.60 else _CASUAL_FOLLOWUPS)
        msgs += [{"role": "user", "content": u2}, {"role": "assistant", "content": r2}]
    return msgs


def generate_in_window_memory_switch(rng: random.Random) -> Tuple[List[Dict[str, str]], List[int]]:
    """Multi-turn in-window memory training + number-bleed inoculation + abstention:
      - 35% Contrastive Sequential Recall (ask Fact #1 -> switch cleanly to Fact #2)
      - 30% Multi-Fact Combined Recall (ask BOTH facts together)
      - 20% Single-Fact Recall
      - 15% In-Window Abstention (ask an unmentioned fact -> admit not told yet!)
    """
    all_kinds = list(_FACTS)
    if rng.random() < 0.35:
        other = rng.choice([k for k in all_kinds if k != "number"])
        kinds = ["number", other]
        rng.shuffle(kinds)
    else:
        kinds = rng.sample(all_kinds, k=2)
    k1, k2 = kinds[0], kinds[1]
    v1, v2 = rng.choice(_FACTS[k1][3]), rng.choice(_FACTS[k2][3])

    if rng.random() < 0.65:
        msgs: List[Dict[str, str]] = [
            {"role": "user", "content": _combine_statement(k1, v1, k2, v2)},
            {"role": "assistant", "content": rng.choice(_ACKS)},
        ]
        niches: List[int] = [0, 0]
    else:
        msgs = [
            {"role": "user", "content": rng.choice(_FACTS[k1][0]).format(v1)},
            {"role": "assistant", "content": rng.choice(_ACKS)},
            {"role": "user", "content": rng.choice(_FACTS[k2][0]).format(v2)},
            {"role": "assistant", "content": rng.choice(_ACKS)},
        ]
        niches = [0, 0, 0, 0]

    # Interleave distraction turn (elementary math after numbers cures cross-turn number bleeding!)
    if rng.random() < 0.65:
        cats = ("elementary",) if rng.random() < 0.55 else ("arithmetic", "var_track")
        task = generate_verifiable_task(rng, categories=cats, max_depth=2)
        ans_clean = re.sub(r"<THINK>.*?</THINK>", "", task.reference_reply, flags=re.DOTALL).strip()
        msgs += [*task.messages, {"role": "assistant", "content": ans_clean or task.answer}]
        niches += [1] * (len(task.messages) + 1)
    else:
        u_mid, r_mid = rng.choice(_CASUAL_CHECKINS + _CASUAL_MOODS)
        msgs += [{"role": "user", "content": u_mid}, {"role": "assistant", "content": r_mid}]
        niches += [0, 0]

    mode = rng.random()
    if mode < 0.35:
        q1 = _maybe_casual_q(rng.choice(_FACTS[k1][1]), rng)
        r1 = rng.choice(_FACTS[k1][2]).format(v1)
        q2 = _maybe_casual_q(rng.choice(_FACTS[k2][1]), rng)
        r2 = rng.choice(_FACTS[k2][2]).format(v2)
        think2 = (
            f"<THINK>Earlier I answered {k1} ({v1}); now the question asks for {k2}, which is {v2}.</THINK>{r2}"
        )
        msgs += [
            {"role": "user", "content": q1},
            {"role": "assistant", "content": r1},
            {"role": "user", "content": q2},
            {"role": "assistant", "content": think2 if rng.random() < 0.35 else r2},
        ]
        niches += [3, 3, 3, 3]
    elif mode < 0.65:
        q_both = _combine_question(k1, k2, rng)
        r_both = _combine_reply(k1, v1, k2, v2, rng)
        think_both = f"<THINK>Checking both shared details: {k1} is {v1} and {k2} is {v2}.</THINK>{r_both}"
        msgs += [
            {"role": "user", "content": q_both},
            {"role": "assistant", "content": think_both if rng.random() < 0.35 else r_both},
        ]
        niches += [3, 3]
    elif mode < 0.85:
        pick_k, pick_v = (k1, v1) if rng.random() < 0.5 else (k2, v2)
        q_one = _maybe_casual_q(rng.choice(_FACTS[pick_k][1]), rng)
        r_one = rng.choice(_FACTS[pick_k][2]).format(pick_v)
        msgs += [
            {"role": "user", "content": q_one},
            {"role": "assistant", "content": r_one},
        ]
        niches += [3, 3]
    else:
        miss_k = rng.choice([k for k in all_kinds if k not in (k1, k2)])
        q_miss = _maybe_casual_q(rng.choice(_FACTS[miss_k][1]), rng)
        r_miss = rng.choice(_FACT_ABSTAIN_REPLIES[miss_k])
        msgs += [
            {"role": "user", "content": q_miss},
            {"role": "assistant", "content": r_miss},
        ]
        niches += [3, 3]
    return msgs, niches


# ---------------------------------------------------------------------- verification

_NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def _normalize_number(text: str) -> str:
    text = text.replace(",", "").strip()
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def verify_reasoning_answer(pred_text: str, task: VerifiableTask) -> Tuple[bool, float]:
    """Return `(correct, score)`, judging the final answer only and ignoring `<THINK>` text."""
    pred = SingleDigitBPETokenizer.strip_think_tags(pred_text)
    gold = task.answer.strip()
    if not pred or not gold:
        return False, 0.0

    if task.category in _NUMERIC:
        target = _normalize_number(gold)
        numbers = [_normalize_number(n) for n in _NUMBER_RE.findall(re.sub(r"(?<=\d),(?=\d{3})", "", pred))]
        if numbers and numbers[-1] == target:
            return True, 1.0
        return False, 0.25 if target in numbers else 0.0

    if task.category == "logic":
        said = set(re.findall(r"\b(yes|no)\b", pred.lower()))
        correct = said == {gold.lower()}
    else:
        codes = {c.upper() for c in re.findall(r"\b[A-Za-z]{2}-\d{2}\b", pred)}
        correct = codes == {gold.upper()}
    return correct, float(correct)