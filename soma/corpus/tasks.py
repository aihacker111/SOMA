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
    "Easy enough — it works out to {answer}.",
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
    "Pretty neat — once you work it out, you get {answer}!",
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
    "Yes — everything lines up to support it.",
    "Yes, based on what we have here, that holds true.",
    "Yes! Tracing the clues leads right there.",
    "Yes, it checks out step by step.",
    "Yes, putting the pieces together confirms it.",
)
_NO_REPLY_TEMPLATES: Tuple[str, ...] = (
    "No, the facts point the other way.",
    "No — that doesn't follow from what we're given.",
    "No, tracing it through shows it doesn't hold.",
    "No, looking closely at the clues rules that out.",
    "No, it doesn't line up with the facts here.",
    "No — the evidence just isn't there to support it.",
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
    """Reuse an authentic contextual closing sentence from a worked solution when it ends cleanly with `answer`."""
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
    """Build a varied, human-sounding numeric reply whose final number always matches `answer`."""
    ans_clean = answer.strip().rstrip(".") or answer.strip()
    extracted = _extract_math_conclusion(thought, ans_clean)
    if extracted is not None:
        return extracted
    templates = _ELEMENTARY_REPLY_TEMPLATES if category == "elementary" else _MATH_REPLY_TEMPLATES
    return _pick_variant(f"{category}|{question}|{ans_clean}", templates).format(answer=ans_clean)


def format_natural_yesno_reply(question: str, is_yes: bool) -> str:
    """Build a varied natural Yes/No conclusion while keeping strictly one polarity word for exact verification."""
    templates = _YES_REPLY_TEMPLATES if is_yes else _NO_REPLY_TEMPLATES
    return _pick_variant(f"logic|{question}|{int(is_yes)}", templates)


def format_natural_code_reply(question: str, code: str) -> str:
    """Build a varied natural reply naming a single project code."""
    clean_code = code.strip().rstrip(".") or code.strip()
    return _pick_variant(f"code|{question}|{clean_code}", _CODE_REPLY_TEMPLATES).format(answer=clean_code)


def format_natural_qa_reply(question: str, answer: str) -> str:
    """Build a varied, conversational QA reply clearly naming the chosen answer."""
    ans_clean = answer.strip().rstrip(".") or answer.strip()
    return _pick_variant(f"qa|{question}|{ans_clean}", _QA_REPLY_TEMPLATES).format(answer=ans_clean)


def format_task_reply(category: str, question: str, trace: str, answer: str) -> str:
    """Category-aware natural reply guaranteed to pass `verify_reasoning_answer`."""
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
    """One everyday sum, asked the way people ask it."""
    op, word = rng.choice([("+", "plus"), ("+", "plus"), ("-", "minus"), ("*", "times")])
    top = 10 if op == "*" or rng.random() < 0.7 else 50
    a, b = rng.randint(0, top), rng.randint(0, top)
    if op == "-" and b > a:
        a, b = b, a
    result = {"+": a + b, "-": a - b, "*": a * b}[op]
    expr = rng.choice([f"{a} {op} {b}", f"{a} {op} {b}", f"{a}{op}{b}", f"{a} {word} {b}"])
    template = rng.choice(
        ["What's {}?", "What is {}?", "{} = ?", "{}", "Calculate {}.", "How much is {}?", "Can you work out {}?"]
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
    """Multi-step word problem with an irrelevant distractor and explicit planning trace."""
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
    """Two implication chains; the question ends one of them, so no single word gives the answer away."""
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
    """Sample a task. Training uses depth 2..4; depth 5..7 is reserved for out-of-distribution tests."""
    return _GENERATORS[category or rng.choice(categories)](rng, rng.randint(min_depth, max_depth))


# ---------------------------------------------------------------------- memory recall

_FACTS: Dict[str, Tuple[List[str], List[str], List[str], List[str]]] = {
    # fact -> (how the user states it, how they ask later, varied natural replies, possible values)
    "name": (
        ["My name is {}.", "I'm {}.", "You can call me {}."],
        ["What's my name?", "Do you remember my name?", "What is my name?"],
        ["Your name is {}!", "Of course — you're {}.", "You told me your name is {}."],
        ["Minh", "Lan", "Anna", "Ben", "Tikael", "Sara", "David", "Linh", "Omar", "Yuki", "Elena", "Tom"],
    ),
    "pet": (
        ["I have a {}.", "I live with my {}."],
        ["What pet do I have?", "Do you remember my pet?"],
        ["You have a {}!", "I remember — you live with a {}.", "You mentioned having a {}."],
        ["cat", "dog", "rabbit", "parrot", "turtle", "hamster", "goldfish", "pony"],
    ),
    "color": (
        ["My favorite color is {}.", "I really love the color {}."],
        ["What's my favorite color?", "Which color do I like most?"],
        ["Your favorite color is {}!", "You told me you really like {}.", "I remember it's {}."],
        ["red", "blue", "green", "yellow", "purple", "orange", "pink", "black"],
    ),
    "city": (
        ["I live in {}.", "I just moved to {}."],
        ["Where do I live?", "Which city do I live in?"],
        ["You live in {}!", "I remember — you're in {}.", "You told me you live in {}."],
        ["Hanoi", "Paris", "Tokyo", "Lima", "Cairo", "Oslo", "Rome", "Delhi"],
    ),
    "number": (
        ["My lucky number is {}.", "Please remember the number {}."],
        ["What's my lucky number?", "Which number did I tell you?"],
        ["It's {}!", "I've got it remembered — your number is {}.", "You asked me to remember {}."],
        [str(n) for n in range(10, 100)],
    ),
}
_FILLER = [
    ("It is a nice day today.", "It really is! Do you have any plans?"),
    ("I had soup for lunch.", "That sounds warm and tasty."),
    ("I am a bit tired.", "Maybe a short rest would help."),
    ("I like walking in the park.", "Walking is a lovely way to relax."),
    ("I was reading a book.", "Nice! Was it a good story?"),
    ("The bus was late again.", "That is annoying. I hope you were not late."),
    ("I want to learn to cook.", "Great idea. You could start with something simple."),
]


@dataclass
class RecallDialogue:
    past: List[Dict[str, str]]     # only available through memory
    question: Dict[str, str]
    answer: str
    reply: str


def generate_recall_dialogue(rng: random.Random, n_facts: int = 3, n_filler: int = 2) -> RecallDialogue:
    """A conversation that states facts, moves on, and later asks for one of them."""
    values = {kind: rng.choice(_FACTS[kind][3]) for kind in rng.sample(list(_FACTS), k=min(n_facts, len(_FACTS)))}
    turns = [
        (rng.choice(_FACTS[kind][0]).format(value), rng.choice(["Got it!", "Nice!", "Okay, I will remember that."]))
        for kind, value in values.items()
    ]
    turns += rng.sample(_FILLER, k=min(n_filler, len(_FILLER)))
    first, rest = turns[0], turns[1:]
    rng.shuffle(rest)
    past = [
        {"role": role, "content": text}
        for turn in (first, *rest)
        for role, text in zip(("user", "assistant"), turn)
    ]
    kind = rng.choice(list(values))
    return RecallDialogue(
        past=past,
        question={"role": "user", "content": rng.choice(_FACTS[kind][1])},
        answer=values[kind],
        reply=rng.choice(_FACTS[kind][2]).format(values[kind]),
    )


# ---------------------------------------------------------------------- casual conversational <THINK> dialogues

_CASUAL_GREETINGS = [
    ("hi", "Hey there! Good to hear from you — how's your day going?"),
    ("hi!", "Hi! Great to see you. What's on your mind today?"),
    ("hello", "Hello! Nice to see you. What's on your mind today?"),
    ("hello!", "Hello! Glad you're here — how can I help or what should we chat about?"),
    ("hey", "Hey! How's everything going on your end?"),
    ("hey there", "Hey there! Hope you're having a good one."),
    ("good morning", "Good morning! Hope your day is off to a great start."),
    ("good evening!", "Good evening! Winding down for the night, or still busy?"),
    ("yo", "Hey! What's up?"),
    ("hi there", "Hi! Glad you stopped by — what would you like to chat about?"),
    ("hello there", "Hello! Lovely to chat with you today. How are things?"),
]
_CASUAL_CHECKINS = [
    ("how are you", "I'm doing great, thanks for asking! How are you feeling today?"),
    ("how are you?", "I'm doing really well! How's your day going so far?"),
    ("how are you doing today?", "Doing well and feeling sharp! What have you been up to?"),
    ("what's up", "Not much, just ready to chat or solve something together! What's new with you?"),
    ("what's up?", "Not much, just ready to chat or work through something together. What's new with you?"),
    ("how's it going?", "Going smoothly! How's your day treating you so far?"),
    ("you good?", "All good over here! How about you?"),
]
_CASUAL_GRATITUDE = [
    ("thanks!", "You're very welcome! Glad that helped."),
    ("thank you so much", "Anytime! Let me know if anything else comes up."),
    ("appreciate it", "Happy to help — always glad to jump in!"),
    ("thx", "No problem at all!"),
]
_CASUAL_FAREWELLS = [
    ("bye", "See you later! Take care."),
    ("see you later!", "Catch you later — have a wonderful rest of your day!"),
    ("good night", "Good night! Get some good rest."),
    ("talk later", "Sounds good! Catch up with you next time."),
]
_CASUAL_MOODS = [
    ("I am a bit tired today.", "Long day? It sounds like you could really use a breather and some rest."),
    ("I'm feeling really happy today!", "That's awesome to hear! What made today such a good one?"),
    ("I'm bored.", "Happens to the best of us — want to brainstorm something fun, chat, or try a quick puzzle?"),
    ("Work has been stressful lately.", "That wears you down fast. Make sure you carve out a little quiet time for yourself too."),
    ("It's raining outside.", "Cozy weather, at least! Great excuse for a warm drink and staying indoors."),
]
_CASUAL_FOLLOWUPS = [
    ("Pretty good, just relaxing.", "Nice, nothing beats some solid downtime. Reading or watching anything good?"),
    ("A bit busy with work.", "Hang in there! Hopefully things lighten up soon so you can catch a break."),
    ("Just wanted to say hi.", "Always nice to hear a quick hello! Hope the rest of your day goes smoothly."),
    ("I'm thinking about grabbing some food.", "Good call — anything specific you're craving right now?"),
]
_CASUAL_THOUGHTS = {
    "greet": [
        "The user is giving a short, friendly greeting. Respond warmly and invite natural conversation.",
        "They are just saying hello. Keep it casual, warm, and human without overthinking it.",
        "Friendly greeting — mirror their warmth and ask a light, natural question back.",
    ],
    "checkin": [
        "The user is checking in on how I'm doing. Answer warmly and turn the conversation back to them.",
        "Casual check-in. Give an upbeat, natural reply and ask how their day is going.",
    ],
    "thanks": [
        "The user is thanking me. Acknowledge warmly and naturally.",
        "They appreciated the help — keep the reply friendly and brief.",
    ],
    "bye": [
        "The user is saying goodbye. Wrap up warmly and wish them well.",
        "Short farewell — send them off on a friendly note.",
    ],
    "mood": [
        "The user is sharing how they feel. Show genuine empathy and respond naturally like a good listener.",
        "Understand their mood first, validate it warmly, and keep the tone conversational.",
    ],
    "followup": [
        "Follow up naturally on what they just shared without sounding stiff or repetitive.",
        "Keep the chat flowing smoothly by responding directly to their update.",
    ],
}


def generate_casual_think_dialogue(rng: random.Random) -> List[Dict[str, str]]:
    """Short natural everyday conversations WITH brief `<THINK>` traces (teaches C0 warm short-prompt thinking)."""
    kind = rng.choice(["greet", "greet", "checkin", "checkin", "thanks", "bye", "mood"])
    pools = {
        "greet": _CASUAL_GREETINGS,
        "checkin": _CASUAL_CHECKINS,
        "thanks": _CASUAL_GRATITUDE,
        "bye": _CASUAL_FAREWELLS,
        "mood": _CASUAL_MOODS,
    }
    user_msg, reply = rng.choice(pools[kind])
    thought = rng.choice(_CASUAL_THOUGHTS[kind])
    if kind == "greet" and rng.random() < 0.45:
        u2, r2 = rng.choice(_CASUAL_CHECKINS)
        t2 = rng.choice(_CASUAL_THOUGHTS["checkin"])
        return [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": reply},
            {"role": "user", "content": u2},
            {"role": "assistant", "content": f"<THINK>{t2}</THINK>{r2}"},
        ]
    if kind in ("greet", "checkin") and rng.random() < 0.40:
        u2, r2 = rng.choice(_CASUAL_FOLLOWUPS)
        t2 = rng.choice(_CASUAL_THOUGHTS["followup"])
        return [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": reply},
            {"role": "user", "content": u2},
            {"role": "assistant", "content": f"<THINK>{t2}</THINK>{r2}"},
        ]
    return [
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": f"<THINK>{thought}</THINK>{reply}"},
    ]


def generate_casual_warmup(rng: random.Random, max_turns: int = 2) -> List[Dict[str, str]]:
    """1-2 short natural opening turns (`hi` -> `how are you`) used as realistic prefix for cross-niche stitching."""
    u1, r1 = rng.choice(_CASUAL_GREETINGS if rng.random() < 0.65 else _CASUAL_CHECKINS)
    msgs = [{"role": "user", "content": u1}, {"role": "assistant", "content": r1}]
    if max_turns >= 2 and rng.random() < 0.55:
        u2, r2 = rng.choice(_CASUAL_CHECKINS if rng.random() < 0.60 else _CASUAL_FOLLOWUPS)
        msgs += [{"role": "user", "content": u2}, {"role": "assistant", "content": r2}]
    return msgs


def generate_in_window_memory_switch(rng: random.Random) -> Tuple[List[Dict[str, str]], List[int]]:
    """Multi-turn in-window conversation: share personal fact (C0) -> topic switch (C1 math / C0 chat) -> recall (C3)."""
    dlg = generate_recall_dialogue(rng, n_facts=rng.randint(1, 2), n_filler=0)
    msgs: List[Dict[str, str]] = list(dlg.past)
    niches: List[int] = [0] * len(msgs)
    if rng.random() < 0.65:
        # Interleave a quick math distraction turn (C1) before recalling the earlier fact (C3)
        task = generate_verifiable_task(rng, categories=("elementary", "arithmetic", "var_track"), max_depth=2)
        ans_clean = re.sub(r"<THINK>.*?</THINK>", "", task.reference_reply, flags=re.DOTALL).strip()
        msgs += [*task.messages, {"role": "assistant", "content": ans_clean or task.answer}]
        niches += [1] * (len(task.messages) + 1)
    else:
        u_mid, r_mid = rng.choice(_CASUAL_CHECKINS + _CASUAL_MOODS)
        msgs += [{"role": "user", "content": u_mid}, {"role": "assistant", "content": r_mid}]
        niches += [0, 0]
    recall_think = (
        f"<THINK>Plan: look back at what the user shared earlier in this chat. "
        f"They mentioned {dlg.answer}.</THINK>{dlg.reply}"
    )
    msgs += [dlg.question, {"role": "assistant", "content": recall_think}]
    niches += [3, 3]
    return msgs, niches


# ---------------------------------------------------------------------- verification

# A minus sign belongs to the number only when it does not follow another number ("5-3=2" -> 5, 3, 2)
_NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def _normalize_number(text: str) -> str:
    text = text.replace(",", "").strip()
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def verify_reasoning_answer(pred_text: str, task: VerifiableTask) -> Tuple[bool, float]:
    """Return `(correct, score)`, judging the final answer only and ignoring `<THINK>` text.

    Numeric tasks give 0.25 when the right number is present but is not the conclusion.
    """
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
    else:  # a project code: quoting several codes is not an answer
        codes = {c.upper() for c in re.findall(r"\b[A-Za-z]{2}-\d{2}\b", pred)}
        correct = codes == {gold.upper()}
    return correct, float(correct)
