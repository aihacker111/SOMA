"""Tokenizer, planning tasks, SOMA v6 reasoning extractors, verifiable RL pool, packing and loaders."""

import sys
import types

import numpy as np
import pytest
import torch

from soma.corpus import sources as src
from soma.corpus.loaders import (
    ChatLoader, HomeostaticDomainBalancer, PretrainLoader, ReasoningTaskPool, read_jsonl,
)
from soma.corpus.prepare import GSM8K_TASKS, PRETRAIN_TRAIN, SFT_TRAIN, load_tokenizer, prepare_all_datasets, write_jsonl
from soma.corpus.tasks import (
    TRAIN_CATEGORIES, VerifiableTask, generate_recall_dialogue, generate_verifiable_task, verify_reasoning_answer,
)
from soma.corpus.tokenizer import SingleDigitBPETokenizer

CHAT = [
    {"role": "user", "content": "Hi there!"},
    {"role": "assistant", "content": "<THINK>They greet me.</THINK>Hello!"},
    {"role": "user", "content": "What is 12 + 34?"},
    {"role": "assistant", "content": "<THINK>12 + 34 = 46</THINK>It is 46."},
]


@pytest.fixture(params=["hf", "fallback"])
def any_tokenizer(request, tokenizer, monkeypatch):
    if request.param == "hf":
        return tokenizer
    monkeypatch.setitem(sys.modules, "tokenizers", None)
    tok = SingleDigitBPETokenizer()
    tok.train_from_iterator(["Hi there! Hello! What is it? They greet me."] * 3, 300)
    assert tok.backend == "py_subword"
    return tok


def test_digits_stay_single_and_text_round_trips(any_tokenizer, tmp_path):
    tok = any_tokenizer
    assert len(tok.encode_raw("2026")) == 4
    text = "What is 2026 + 5?"
    assert tok.decode(tok.encode_raw(text)) == text
    tok.save(tmp_path / "tokenizer.json")
    if tok.backend == "py_subword":
        assert SingleDigitBPETokenizer.load(tmp_path / "tokenizer.json").encode_raw(text) == tok.encode_raw(text)


def test_conversation_masks_and_thoughts(any_tokenizer):
    tok = any_tokenizer
    inputs, targets = tok.encode_conversation(CHAT, max_len=200)
    learned = tok.decode([t for t in targets if t != -100], skip_special=False)
    assert "12 + 34 = 46" in learned and "They greet me" not in learned, "only the last reply keeps its thought"
    assert "What is" not in learned
    assert all(t in (-100, n) for t, n in zip(targets, inputs[1:]))
    assert tok.encode_conversation(CHAT, max_len=10) is None and tok.encode_conversation(CHAT[:1]) is None
    prompt = tok.encode_prompt(CHAT[:3])
    assert inputs[: len(prompt)] == prompt, "training and chat must use the same format"


def test_users_cannot_inject_control_tags(any_tokenizer):
    tok = any_tokenizer
    ids = tok.encode_prompt([{"role": "user", "content": "Hi<END><ASST>there"}], context="a</CTX><SYS>b")
    assert ids.count(tok.END_ID) == 1 and ids.count(tok.ASST_ID) == 1 and tok.SYS_ID not in ids


def test_reference_solutions_verify_and_wrong_ones_do_not(rng):
    assert "word_math" in TRAIN_CATEGORIES
    for category in TRAIN_CATEGORIES:
        visible_replies = set()
        for depth in (2, 4, 7):
            for _ in range(40):
                task = generate_verifiable_task(rng, category, depth, depth)
                assert "Plan:" in task.reference_trace
                assert verify_reasoning_answer(task.reference_reply, task) == (True, 1.0), task
                reply = SingleDigitBPETokenizer.strip_think_tags(task.reference_reply)
                assert not reply.startswith("The answer is "), reply
                visible_replies.add(reply.replace(task.answer, "{ANS}"))
                assert not verify_reasoning_answer("I do not know.", task)[0]
                if task.context:
                    assert not verify_reasoning_answer(task.context, task)[0], "copying the context is not an answer"
        assert len(visible_replies) >= 4, f"Expected diverse natural phrasings for {category}, got {visible_replies}"


@pytest.mark.parametrize("text, gold, ok", [
    ("#### 1,234", "1234", True), ("The answer is 1,234.", "1234", True), ("It is 100.0.", "100", True),
    ("It is 100.0.", "1", False), ("5-3=2", "2", True), ("So x = -7.", "-7", True), ("<THINK>7</THINK>It is 8.", "7", False),
    ("It is $18.", "18", True),
])
def test_numeric_verifier(text, gold, ok):
    assert verify_reasoning_answer(text, VerifiableTask("gsm8k", "", gold))[0] is ok


def test_logic_has_no_word_level_shortcut(rng):
    """Regression: the "No" questions once used words that never appeared in the rules."""
    tasks = [generate_verifiable_task(rng, "logic") for _ in range(600)]
    assert all(t.question.split()[-5].strip("?") in t.context for t in tasks)
    assert 0.4 < sum(t.answer == "Yes" for t in tasks) / len(tasks) < 0.6


def test_recall_answers_come_from_the_past(rng):
    for _ in range(100):
        d = generate_recall_dialogue(rng)
        assert any(d.answer in m["content"] for m in d.past) and d.answer not in d.question["content"]
        assert d.answer in d.reply and d.past[0]["role"] == "user" and d.past[-1]["role"] == "assistant"


def test_extractors_read_the_published_formats():
    # Legacy + base extractors
    chat = {"text": "<A>Hello! <end> <B>Hi! <end> <A>How are you? <end> <B>I'm fine. <end> <A>Good. <end>"}
    assert [m["content"] for m in src.tiny_chat_messages(chat)] == ["Hello!", "Hi!", "How are you?", "I'm fine."]
    dialogue = {"text": '**Child**: "Paint!"\\n\\n**Mom**: *smiles* Yes, "red" paint.'}
    assert src.tiny_dialogues_text(dialogue) == 'Child: Paint!\nMom: (smiles) Yes, "red" paint.'
    soda = {"narrative": "Two friends meet.", "dialogue": ["Hi Al", "Hi Bo"], "speakers": ["Bo", "Al"]}
    assert src.soda_text(soda) == "Two friends meet.\nBo: Hi Al\nAl: Hi Bo"
    assert src.soda_messages(soda)[1] == {"role": "assistant", "content": "Hi Bo"}
    assert src.soda_messages({**soda, "speakers": ["Bo", "Bo"]}) is None
    gsm = src.math_messages({"question": "2+3?", "answer": "He has 2+3=<<2+3=5>>5.\n#### 5"})
    assert gsm[1]["content"].startswith("<THINK>He has 2+3=5.</THINK>")
    assert verify_reasoning_answer(gsm[1]["content"], VerifiableTask("gsm8k", "2+3?", "5")) == (True, 1.0)
    assert not SingleDigitBPETokenizer.strip_think_tags(gsm[1]["content"]).startswith("The answer is ")
    # Multi-sentence GSM8K keeps its authentic contextual concluding sentence when it ends cleanly on the gold number
    gsm_ctx = src.math_messages({
        "question": "How much does Janet earn daily?",
        "answer": "She has 16 - 3 - 4 = <<16-3-4=9>>9 eggs left. At $2 each, 9 * 2 = <<9*2=18>>18. So Janet earns $18 every day at the market.\n#### 18",
    })
    assert gsm_ctx[1]["content"].endswith("</THINK>So Janet earns $18 every day at the market.")
    assert verify_reasoning_answer(gsm_ctx[1]["content"], VerifiableTask("gsm8k", "", "18")) == (True, 1.0)
    assert src.is_robotic([{"role": "assistant", "content": "Hello! How can I help you today?"}])

    # New SOMA v6 reasoning extractors
    smol_think = {
        "messages": [
            {"role": "user", "content": "I am stressed about my test."},
            {"role": "assistant", "content": "<think>Old thought to strip.</think>Take a deep breath, what subject is it?"},
            {"role": "user", "content": "It is algebra."},
            {"role": "assistant", "content": "<think>Offer a calm study plan.</think>Let us review one rule at a time."},
        ]
    }
    st = src.smoltalk_think_messages(smol_think)
    assert st is not None and len(st) == 4
    assert "<think>" not in st[1]["content"] and "<THINK>" not in st[1]["content"]
    assert st[3]["content"] == "<THINK>Offer a calm study plan.</THINK>Let us review one rule at a time."

    sqa_row = {
        "image": None, "question": "Which tense?", "choices": ["past", "future"], "answer": 1,
        "hint": "", "lecture": "Will marks future.", "solution": "Uses will -> future tense.",
    }
    assert "Concept: Will marks future." in src.scienceqa_text(sqa_row)
    assert src.scienceqa_text({**sqa_row, "image": {"bytes": b"123"}}) is None
    sqa_m = src.scienceqa_messages(sqa_row)
    sqa_reply = SingleDigitBPETokenizer.strip_think_tags(sqa_m[1]["content"])
    assert "<THINK>" in sqa_m[1]["content"] and "future" in sqa_reply and not sqa_reply.startswith("The answer is ")

    ecqa_row = {
        "q_text": "Where do fish live?", "q_op1": "water", "q_op2": "desert", "q_ans": "water",
        "taskA_pos": "Fish breathe in water.", "taskA_neg": "Deserts have no water.",
    }
    ec = src.ecqa_messages(ecqa_row)
    ec_reply = SingleDigitBPETokenizer.strip_think_tags(ec[1]["content"])
    assert "<THINK>" in ec[1]["content"] and "water" in ec_reply and not ec_reply.startswith("The answer is ")

    strat = src.strategyqa_messages({"question": "Can fish fly?", "facts": "Fish lack wings.", "answer": False})
    assert "<THINK>" in strat[1]["content"]
    assert verify_reasoning_answer(strat[1]["content"], VerifiableTask("logic", "", "No")) == (True, 1.0)
    strat_yes = src.strategyqa_messages({"question": "Do fish swim?", "facts": "Fish live in water.", "answer": True})
    assert verify_reasoning_answer(strat_yes[1]["content"], VerifiableTask("logic", "", "Yes")) == (True, 1.0)

    mm = src.metamath_messages({
        "type": "GSM_Rephrased", "query": "2+3?", "response": "Add 2 and 3 to get 5.\nThe answer is: 5"
    })
    assert mm[1]["content"].startswith("<THINK>Add 2 and 3 to get 5.</THINK>")
    assert verify_reasoning_answer(mm[1]["content"], VerifiableTask("gsm8k", "2+3?", "5")) == (True, 1.0)
    assert src.metamath_messages({"type": "MATH_AnsAug", "query": "x", "response": "y"}) is None

    om = src.openmath2_messages({
        "problem_source": "augmented_gsm8k", "problem": "Compute $2 \\times 3$.",
        "generated_solution": "We compute $2 \\times 3 = 6$.", "expected_answer": "6",
    })
    assert om is not None and "2 * 3 = 6" in om[1]["content"]
    assert verify_reasoning_answer(om[1]["content"], VerifiableTask("gsm8k", "", "6")) == (True, 1.0)
    assert src.openmath2_messages({
        "problem_source": "augmented_math", "problem": "x", "generated_solution": "y", "expected_answer": "6"
    }) is None

    sv = src.svamp_messages({"Body": "Al has 5 pears.", "Question": "Buys 3 more?", "Equation": "(5 + 3)", "Answer": "8"})
    assert "<THINK>" in sv[1]["content"]
    assert verify_reasoning_answer(sv[1]["content"], VerifiableTask("gsm8k", "", "8")) == (True, 1.0)

    so = src.slimorca_messages({
        "conversations": [
            {"from": "system", "value": "You are an AI assistant."},
            {"from": "human", "value": "Explain gravity briefly."},
            {"from": "gpt", "value": "Gravity pulls objects with mass toward each other."},
        ]
    })
    assert so == [
        {"role": "user", "content": "Explain gravity briefly."},
        {"role": "assistant", "content": "Gravity pulls objects with mass toward each other."},
    ]

    # Conversational `<THINK>` extractors accept up to 1,850-char thoughts and Dolphin-R1 separate/inline traces
    long_thought = "First understand the user's mood and respond warmly. " * 25  # ~1,325 chars (> old 950 limit)
    st = src.smoltalk_think_messages({
        "messages": [
            {"role": "user", "content": "Hey, how are you?"},
            {"role": "assistant", "content": f"<think>{long_thought}</think>I'm doing great! How's your day?"},
        ]
    })
    assert st is not None and st[1]["content"].startswith("<THINK>") and "I'm doing great!" in st[1]["content"]

    dl_live = src.dolphin_think_messages({
        "messages": [
            {"role": "system", "content": "You are Dolphin."},
            {"role": "user", "content": "Why do cats purr?"},
        ],
        "reasoning": "The user asks a friendly biology question. Give a clear, warm answer.",
        "answer": "Cats purr to communicate comfort and sometimes to self-soothe.",
        "model": "gemini-2.0-flash-thinking",
    })
    assert dl_live == [
        {"role": "user", "content": "Why do cats purr?"},
        {"role": "assistant", "content": "<THINK>The user asks a friendly biology question. Give a clear, warm answer.</THINK>Cats purr to communicate comfort and sometimes to self-soothe."},
    ]
    dl_inline = src.dolphin_think_messages({
        "messages": [
            {"role": "user", "content": "Hi there!"},
            {"role": "assistant", "content": "<|begin_of_thought|>Greet them warmly.<|end_of_thought|>Hey! Great to hear from you."},
        ]
    })
    assert dl_inline is not None and dl_inline[1]["content"] == "<THINK>Greet them warmly.</THINK>Hey! Great to hear from you."


# ---------------------------------------------------------------------- packing with a fake hub

def _fake_hub(monkeypatch, broken=()):
    """Serve rows in the live-verified schema of every registered SOMA v6 dataset."""
    story = "Tom and Lily went to the park. They saw a big red kite and laughed. "
    rows = {
        "noanabeshima/TinyStoriesV2": {"text": story * 3},
        "roneneldan/TinyStories": {"text": story * 3},
        "styfeng/TinyDialogues": {"text": "**Child**: Look, a dog!\\n\\n**Mom**: Yes, it is a big dog."},
        "allenai/soda": {
            "narrative": "Al helps Bo find keys.", "tail": "to feel relieved",
            "dialogue": ["I lost my keys.", "Let me help you look."] * 2,
            "speakers": ["Bo", "Al"] * 2,
        },
        "HuggingFaceTB/smollm-corpus": {"text": "The water cycle describes how water moves on Earth. " * 12},
        "HuggingFaceFW/fineweb-edu": {"text": "Plants turn light into food. " * 12},
        "HuggingFaceTB/finemath": {"text": "To add fractions with the same denominator, add the numerators and keep the denominator. " * 4},
        "derek-thomas/ScienceQA": {
            "image": None, "question": "Which change is physical?", "choices": ["melting ice", "burning wood"],
            "answer": 0, "hint": "", "lecture": "Melting changes state but not matter.",
            "solution": "Ice melting stays water, so it is a physical change.",
        },
        "meta-math/MetaMathQA": {
            "type": "GSM_Rephrased", "query": "Sara has 4 apples and buys 5 more. How many?",
            "response": "She starts with 4 and adds 5, so 4 + 5 = 9.\nThe answer is: 9",
        },
        "HuggingFaceTB/smoltalk2": {
            "SFT": {
                "messages": [
                    {"role": "user", "content": "Can you give me a quick study tip?"},
                    {"role": "assistant", "content": "<think>Give one practical, concise tip.</think>Practice active recall by testing yourself without notes."},
                ]
            },
            "Preference": {
                "chosen": [
                    {"role": "user", "content": "Explain photosynthesis."},
                    {"role": "assistant", "content": "<think>Keep it clear.</think>Plants convert sunlight, water, and CO2 into glucose and oxygen."},
                ],
                "rejected": [
                    {"role": "user", "content": "Explain photosynthesis."},
                    {"role": "assistant", "content": "<think>Say nothing useful.</think>It is a plant thing."},
                ],
            },
        },
        "HuggingFaceTB/smol-smoltalk": {
            "messages": [
                {"role": "user", "content": "Why is the sky blue?"},
                {"role": "assistant", "content": "Sunlight scatters in the atmosphere, and blue light scatters more than red."},
            ]
        },
        "cognitivecomputations/dolphin-r1": {
            "messages": [
                {"role": "system", "content": "You are Dolphin."},
                {"role": "user", "content": "How can I sleep better tonight?"},
            ],
            "reasoning": "Give two simple, practical sleep hygiene tips in a warm tone.",
            "answer": "Try dimming screens an hour before bed and keeping the room cool.",
            "model": "gemini-2.0-flash-thinking",
        },
        "tasksource/ecqa": {
            "q_text": "What keeps rain off your head?", "q_op1": "umbrella", "q_op2": "shoe",
            "q_ans": "umbrella", "taskA_pos": "An umbrella shields you from rain.", "taskA_neg": "A shoe goes on your foot.",
        },
        "ChilleD/StrategyQA": {
            "question": "Does water boil at a lower temperature on Mount Everest than at sea level?",
            "facts": "Air pressure is much lower on Mount Everest, which lowers the boiling point of water.",
            "answer": True,
        },
        "Open-Orca/SlimOrca-Dedup": {
            "conversations": [
                {"from": "system", "value": "You are an AI assistant."},
                {"from": "human", "value": "What is the opposite of hot?"},
                {"from": "gpt", "value": "The opposite of hot is cold."},
            ]
        },
        "openai/gsm8k": {"question": "Tom has 2 apples and gets 3 more.", "answer": "2+3=<<2+3=5>>5\n#### 5"},
        "nvidia/OpenMathInstruct-2": {
            "problem_source": "augmented_gsm8k", "problem": "Emma has 12 candies and eats 4. How many remain?",
            "generated_solution": "Subtract 4 from 12: 12 - 4 = 8.", "expected_answer": "8",
        },
        "microsoft/orca-math-word-problems-200k": {"question": "What is 4 + 4?", "answer": "We add 4 and 4. The sum is 8."},
        "ChilleD/SVAMP": {
            "Body": "A box holds 6 pencils and 2 erasers.", "Question": "How many pencils are in 3 boxes?",
            "Equation": "(6 * 3)", "Answer": "18",
        },
        "HuggingFaceH4/ultrafeedback_binarized": {
            "chosen": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hey, nice to see you! What is on your mind?"}],
            "rejected": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "No."}],
        },
    }

    class Stream:
        def __init__(self, row, n):
            self.row, self.n = row, n

        def skip(self, k):
            return Stream(self.row, self.n)

        def __iter__(self):
            return iter([self.row] * self.n)

    def load_dataset(repo, config=None, split=None, data_files=None, streaming=False):
        if repo in broken:
            raise ConnectionError("offline")
        row = rows[repo][config] if repo == "HuggingFaceTB/smoltalk2" else rows[repo]
        n = 80 if repo == "derek-thomas/ScienceQA" else 4_000
        return Stream(row, n)

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))


def test_preparation_hits_token_shares_and_reports_exhaustion(tmp_path, monkeypatch, capsys):
    _fake_hub(monkeypatch)
    manifest = prepare_all_datasets(
        tmp_path, 400, pretrain_tokens=300_000, max_sft_convs=600, max_dpo_pairs=20, max_seq_len=256
    )
    shares = manifest["pretrain"]["token_shares"]
    assert shares["tinystories"] == pytest.approx(0.17, abs=0.06)
    assert shares["finemath"] == pytest.approx(0.13, abs=0.05)
    assert shares["synthetic"] == pytest.approx(0.08, abs=0.05)
    assert "scienceqa-text is exhausted" in capsys.readouterr().out
    assert manifest["pretrain"]["val_tokens"] > 0 and manifest["dpo_pairs"] == 20
    # Verifiable RL pool combines GSM8K + OpenMathInstruct-2 + SVAMP + StrategyQA (both numeric & logic)
    assert set(manifest["verifiable_tasks"]) == {"gsm8k", "openmath2_gsm", "svamp", "strategyqa"}
    pool = ReasoningTaskPool(tmp_path / GSM8K_TASKS)
    assert {t.category for t in pool.gsm8k} == {"gsm8k", "logic"}
    tok = load_tokenizer(tmp_path)
    tokens = np.fromfile(tmp_path / PRETRAIN_TRAIN, dtype=np.uint16)
    assert tokens.max() < tok.vocab_size and tokens[0] == tok.BOS_ID
    sft_sources = {r["source"] for r in read_jsonl(tmp_path / SFT_TRAIN)}
    assert sft_sources >= {
        "smoltalk2-everyday-think", "smoltalk2-system-think", "dolphin-r1-flash",
        "smol-smoltalk", "soda-social", "ecqa", "strategyqa", "metamath-gsm", "openmath2-gsm", "svamp",
    }
    # `--chat-only` refreshes sft_train/sft_val while leaving pretrain_train.bin and tokenizer untouched
    from soma.corpus.prepare import refresh_chat_dataset
    pre_before = (tmp_path / PRETRAIN_TRAIN).read_bytes()
    refreshed = refresh_chat_dataset(tmp_path, max_sft_convs=200, max_seq_len=256, allow_missing=False, seed=7)
    assert (tmp_path / PRETRAIN_TRAIN).read_bytes() == pre_before
    assert refreshed["chat"]["train"] > 0 and "dolphin-r1-flash" in refreshed["chat"]["per_source"]


def test_a_missing_source_is_loud(tmp_path, monkeypatch, capsys):
    _fake_hub(monkeypatch, broken={"allenai/soda", "noanabeshima/TinyStoriesV2"})
    with pytest.raises(RuntimeError, match="soda"):
        prepare_all_datasets(tmp_path, 400, 100_000, 100, 5, max_seq_len=256)
    output = capsys.readouterr().out
    assert "[FAILED] soda" in output and "roneneldan/TinyStories" in output, "a fallback is used and shown"
    assert not (tmp_path / PRETRAIN_TRAIN).exists()
    manifest = prepare_all_datasets(tmp_path, 400, 100_000, 100, 5, max_seq_len=256, allow_missing=True)
    assert "soda" not in manifest["pretrain"]["token_shares"]


def test_an_old_tokenizer_is_refused(tmp_path, monkeypatch):
    _fake_hub(monkeypatch)
    tok = SingleDigitBPETokenizer()
    tok.train_from_iterator(["some words here to learn from"] * 5, 300, min_frequency=1)
    tok.save(tmp_path / "tokenizer.json")
    with pytest.raises(ValueError, match="new --data-dir"):
        prepare_all_datasets(tmp_path, vocab_size=200, pretrain_tokens=1000)


# ---------------------------------------------------------------------- loaders

def test_pretrain_context_precedes_the_window(tmp_path, rng):
    np.arange(5000, dtype=np.uint16).tofile(tmp_path / "t.bin")
    loader = PretrainLoader(tmp_path / "t.bin", 32, torch.device("cpu"))
    batch = loader.next_batch(8, rng, with_context=True)
    assert torch.equal(batch.context[:, -1] + 1, batch.inputs[:, 0]) and torch.equal(batch.inputs + 1, batch.targets)

    loader = PretrainLoader(tmp_path / "t.bin", 32, torch.device("cpu"))
    starts = torch.cat([loader.next_batch(1, rng).inputs[:, 0] for _ in range(loader.windows_per_epoch)])
    assert len(starts.unique()) == len(starts), "no window repeats within an epoch"
    order = starts.float().argsort().float()
    assert torch.corrcoef(torch.stack([order, torch.arange(len(order)).float()]))[0, 1] > 0.95, "first epoch keeps order"


def test_chat_batches(data_dir, tokenizer, rng):
    records = read_jsonl(data_dir / SFT_TRAIN)
    loader = ChatLoader(records, tokenizer, 160, recall_mix=0.5)
    plain = loader.next_batch(6, torch.device("cpu"), rng)
    assert plain.context is None and plain.inputs.shape == plain.targets.shape
    assert plain.domains is not None and len(plain.domains) == 6
    memory = loader.next_batch(6, torch.device("cpu"), rng, with_context=True)
    assert memory.context.shape[0] == 6 and (memory.context[:, 0] == tokenizer.BOS_ID).all()
    assert (memory.inputs[:, 0] == tokenizer.BOS_ID).all()


def test_homeostatic_balancer_prevents_size_dominance_and_lifts_high_loss_domains():
    bal = HomeostaticDomainBalancer({"math": 20_000, "dialogue": 4_000, "svamp": 700}, alpha=0.30)
    # 28.6x raw size disparity must be compressed to < 3.5x by temperature stratification
    assert bal.base_probs["math"] / bal.base_probs["svamp"] < 3.5
    before_math = bal.probs["math"]
    before_dlg = bal.probs["dialogue"]
    for _ in range(40):
        bal.observe_loss("math", 0.8)
        bal.observe_loss("dialogue", 3.2)
        bal.observe_loss("svamp", 2.8)
    assert bal.probs["dialogue"] > before_dlg
    assert bal.probs["math"] < before_math
    assert bal.probs["math"] >= 0.08, "anti-forgetting floor must protect mastered domains"


def test_homeostatic_rl_curriculum_peaks_at_zpd_and_throttles_mastered(tmp_path):
    records = (
        [{"source": "openmath2_gsm", "category": "gsm8k", "question": f"q{i}", "answer": "5"} for i in range(200)]
        + [{"source": "strategyqa", "category": "logic", "question": f"l{i}", "answer": "Yes"} for i in range(20)]
        + [{"source": "svamp", "category": "gsm8k", "question": f"s{i}", "answer": "3"} for i in range(10)]
    )
    path = tmp_path / "tasks.jsonl"
    write_jsonl(path, records)
    pool = ReasoningTaskPool(path)
    p0 = dict(pool.curriculum.probs)
    # 20x size disparity (200 vs 10) must not let openmath2_gsm crush svamp
    assert p0["ext:openmath2_gsm"] / p0["ext:svamp"] < 3.0

    for _ in range(50):
        pool.observe("ext:openmath2_gsm", 1.0)  # mastered -> throttle down to maintenance
        pool.observe("ext:strategyqa", 0.5)     # ZPD peak -> high GRPO variance
        pool.observe("ext:svamp", 0.1)          # weak -> pull up
    p1 = pool.curriculum.probs
    assert p1["ext:openmath2_gsm"] < p0["ext:openmath2_gsm"] * 0.6
    assert p1["ext:strategyqa"] > p0["ext:strategyqa"]
    assert p1["ext:svamp"] > p0["ext:svamp"]
    assert p1["ext:openmath2_gsm"] >= 0.02


def test_casual_think_dialogues_and_four_niche_chat_loader(data_dir, tokenizer, rng):
    from soma.corpus.loaders import NICHE_SPECS, domain_to_niche
    from soma.corpus.tasks import generate_casual_think_dialogue

    assert sum(s.start for s in src.CHAT_SOURCES) == pytest.approx(1.0, abs=1e-6)
    seen_replies = set()
    for _ in range(60):
        msgs = generate_casual_think_dialogue(rng)
        assert not src.is_robotic(msgs)
        last = msgs[-1]["content"]
        assert "<THINK>" in last and "</THINK>" in last
        assert "Plan: compute" not in last
        seen_replies.add(SingleDigitBPETokenizer.strip_think_tags(last))
    assert len(seen_replies) >= 8

    for idx, dom, _ in NICHE_SPECS:
        assert domain_to_niche(dom) == idx
    assert domain_to_niche("gsm8k") == 1 and domain_to_niche("strategyqa") == 2 and domain_to_niche("grounded_ctx") == 3

    records = read_jsonl(data_dir / SFT_TRAIN)
    loader = ChatLoader(records, tokenizer, 160, recall_mix=0.5)
    for _, dom, _ in NICHE_SPECS:
        batch = loader.next_batch(4, torch.device("cpu"), rng, domain=dom)
        assert batch.inputs.shape[0] == 4 and batch.domains == (dom,) * 4
        assert (batch.context is not None) == (dom == "memory")


def test_chat_loader_updates_balancer_from_logits(tokenizer, rng):
    records = [
        {"source": "smol-smoltalk", "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello there!"}]}
        for _ in range(10)
    ] + [
        {"source": "gsm8k", "messages": [{"role": "user", "content": "1+1?"}, {"role": "assistant", "content": "<THINK>1+1=2</THINK>The answer is 2."}]}
        for _ in range(10)
    ]
    loader = ChatLoader(records, tokenizer, max_seq_len=128, task_mix=0.0)
    v = tokenizer.vocab_size
    for _ in range(25):
        batch = loader.next_batch(8, torch.device("cpu"), rng)
        logits = torch.zeros(batch.inputs.shape[0], batch.inputs.shape[1], v)
        # Give dialogue near-zero loss and math high loss
        for i, dom in enumerate(batch.domains):
            if dom == "dialogue":
                tgt = batch.targets[i].clamp(min=0)
                logits[i, torch.arange(batch.inputs.shape[1]), tgt] = 10.0
        loader.observe_batch_output(batch, logits)
    assert loader.balancer.probs["math"] > loader.balancer.probs["dialogue"] + 0.15


def test_cross_niche_multiturn_stitching_and_soda_cleanup(tokenizer, rng):
    """ChatLoader strips fictional SODA `<THINK>` narratives, caps SODA share, and stitches cross-niche multi-turn rows."""
    from soma.corpus.loaders import encode_conversation_with_niches

    # 1. Exact parity between encode_conversation_with_niches and encode_conversation
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hey there!"},
        {"role": "user", "content": "what is 2 + 3?"},
        {"role": "assistant", "content": "<THINK>2 + 3 = 5.</THINK>That comes out to 5!"},
    ]
    ref_x, ref_y = tokenizer.encode_conversation(msgs, max_len=160)
    st_x, st_y, st_n = encode_conversation_with_niches(tokenizer, msgs, [0, 0, 1, 1], max_len=160)
    assert st_x == ref_x and st_y == ref_y and len(st_n) == len(st_x)
    assert 0 in st_n and 1 in st_n and st_n[0] == 0 and st_n[-1] == 1

    # 2. SODA third-person narrative `<THINK>` is stripped at load time AND SODA roleplay is capped vs clean dialogue
    clean_chat = [
        {"source": "smol-smoltalk", "messages": [{"role": "user", "content": "Hello!"}, {"role": "assistant", "content": "Hi there!"}]}
        for _ in range(10)
    ]
    soda_rows = [
        {
            "source": "soda-social",
            "messages": [
                {"role": "user", "content": "How are you?"},
                {"role": "assistant", "content": "<THINK>Plan: understand the social context. Rachelle met Bob. Goal: happy.</THINK>Doing great!"},
            ],
        }
        for _ in range(40)
    ]
    tool_rows = [
        {
            "source": "smoltalk2-system-think",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": '<THINK>Call tool.</THINK><tool_call>[{"name": "foo", "arguments": {}}]</tool_call>'},
            ],
        }
        for _ in range(10)
    ]
    math_rows = [
        {"source": "gsm8k", "messages": [{"role": "user", "content": "3 + 4?"}, {"role": "assistant", "content": "<THINK>3+4=7.</THINK>That gives 7!"}]}
        for _ in range(10)
    ]
    loader = ChatLoader(clean_chat + soda_rows + tool_rows + math_rows, tokenizer, max_seq_len=256, task_mix=0.0, stitch_mix=0.60)
    # 40 SODA rows capped to <= ~18% of clean dialogue (<= 2 rows) and all 10 `<tool_call>` rows dropped
    assert len(loader._domain_samplers["dialogue"]) <= 12
    for x, _ in loader._domain_samplers["dialogue"].items:
        decoded = tokenizer.decode(x, skip_special=False)
        assert "understand the social context" not in decoded and "Rachelle" not in decoded and "<tool_call>" not in decoded

    # 3. Stitched batches carry 2D `(B, T)` token_niches with genuine mid-conversation niche switches
    found_switch = False
    for _ in range(10):
        batch = loader.next_batch(8, torch.device("cpu"), rng)
        if batch.token_niches is not None:
            assert batch.token_niches.shape == batch.inputs.shape
            for row in batch.token_niches:
                vals = set(row[row >= 0].tolist())
                if len(vals) >= 2:
                    found_switch = True
                    break
        if found_switch:
            break
    assert found_switch, "Expected cross-niche multi-turn stitched rows containing >=2 niches in one conversation"
