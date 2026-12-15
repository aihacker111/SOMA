"""Tokenizer, generated tasks, dataset extractors, packing and loaders."""

import sys
import types

import numpy as np
import pytest
import torch

from soma.corpus import sources as src
from soma.corpus.loaders import ChatLoader, PretrainLoader, read_jsonl
from soma.corpus.prepare import PRETRAIN_TRAIN, SFT_TRAIN, load_tokenizer, prepare_all_datasets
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
    for category in TRAIN_CATEGORIES:
        for depth in (2, 4, 7):
            for _ in range(40):
                task = generate_verifiable_task(rng, category, depth, depth)
                assert verify_reasoning_answer(task.reference_reply, task) == (True, 1.0), task
                assert not verify_reasoning_answer("I do not know.", task)[0]
                if task.context:
                    assert not verify_reasoning_answer(task.context, task)[0], "copying the context is not an answer"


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
    chat = {"text": "<A>Hello! <end> <B>Hi! <end> <A>How are you? <end> <B>I'm fine. <end> <A>Good. <end>"}
    assert [m["content"] for m in src.tiny_chat_messages(chat)] == ["Hello!", "Hi!", "How are you?", "I'm fine."]
    dialogue = {"text": '**Child**: "Paint!"\\n\\n**Mom**: *smiles* Yes, "red" paint.'}
    assert src.tiny_dialogues_text(dialogue) == 'Child: Paint!\nMom: (smiles) Yes, "red" paint.'
    soda = {"narrative": "Two friends meet.", "dialogue": ["Hi Al", "Hi Bo"], "speakers": ["Bo", "Al"]}
    assert src.soda_text(soda) == "Two friends meet.\nBo: Hi Al\nAl: Hi Bo"
    assert src.soda_messages(soda)[1] == {"role": "assistant", "content": "Hi Bo"}
    assert src.soda_messages({**soda, "speakers": ["Bo", "Bo"]}) is None
    gsm = src.math_messages({"question": "2+3?", "answer": "He has 2+3=<<2+3=5>>5.\n#### 5"})
    assert gsm[1]["content"] == "<THINK>He has 2+3=5.</THINK>The answer is 5."
    assert src.is_robotic([{"role": "assistant", "content": "Hello! How can I help you today?"}])


# ---------------------------------------------------------------------- packing with a fake hub

def _fake_hub(monkeypatch, broken=()):
    """Serve rows in the documented schema of every registered dataset."""
    story = "Tom and Lily went to the park. They saw a big red kite and laughed. "
    rows = {
        "noanabeshima/TinyStoriesV2": {"text": story * 3},
        "roneneldan/TinyStories": {"text": story * 3},
        "styfeng/TinyDialogues": {"text": "**Child**: Look, a dog!\\n\\n**Mom**: Yes, it is a big dog."},
        "raincandy-u/TinyChat": {"text": "<A>Do you have a pet? <end> <B>Yes, I have a cat. <end>"},
        "allenai/soda": {
            "narrative": "Al helps Bo.", "dialogue": ["I lost my keys.", "Let me help you look."] * 2,
            "speakers": ["Bo", "Al"] * 2,
        },
        "HuggingFaceTB/smollm-corpus": {"text": "The water cycle describes how water moves on Earth. " * 12},
        "HuggingFaceFW/fineweb-edu": {"text": "Plants turn light into food. " * 12},
        "HuggingFaceH4/no_robots": {"messages": [{"role": "user", "content": "Name a fruit."}, {"role": "assistant", "content": "An apple is a fruit."}]},
        "openai/gsm8k": {"question": "Tom has 2 and gets 3.", "answer": "2+3=<<2+3=5>>5\n#### 5"},
        "microsoft/orca-math-word-problems-200k": {"question": "What is 4 + 4?", "answer": "We add 4 and 4. The sum is 8."},
        "HuggingFaceH4/ultrafeedback_binarized": {
            "chosen": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hey, nice to see you."}],
            "rejected": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "No."}],
        },
    }
    rows["Trelis/oasst2_top1_chat_format_en"] = rows["HuggingFaceH4/no_robots"]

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
        return Stream(rows[repo], 300 if "TinyChat" in repo else 6_000)

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))


def test_preparation_hits_token_shares_and_reports_exhaustion(tmp_path, monkeypatch, capsys):
    _fake_hub(monkeypatch)
    manifest = prepare_all_datasets(tmp_path, 400, pretrain_tokens=400_000, max_sft_convs=600, max_dpo_pairs=20, max_seq_len=160)
    shares = manifest["pretrain"]["token_shares"]
    assert shares["tinystories"] == pytest.approx(0.33, abs=0.08) and shares["synthetic"] == pytest.approx(0.05, abs=0.05)
    assert shares["soda"] == pytest.approx(0.14, abs=0.05)
    assert "tinychat is exhausted" in capsys.readouterr().out
    assert manifest["pretrain"]["val_tokens"] > 0 and manifest["dpo_pairs"] == 20
    tok = load_tokenizer(tmp_path)
    tokens = np.fromfile(tmp_path / PRETRAIN_TRAIN, dtype=np.uint16)
    assert tokens.max() < tok.vocab_size and tokens[0] == tok.BOS_ID
    assert {r["source"] for r in read_jsonl(tmp_path / SFT_TRAIN)} >= {"soda", "no_robots", "gsm8k", "orca-math"}


def test_a_missing_source_is_loud(tmp_path, monkeypatch, capsys):
    _fake_hub(monkeypatch, broken={"allenai/soda", "noanabeshima/TinyStoriesV2"})
    with pytest.raises(RuntimeError, match="soda"):
        prepare_all_datasets(tmp_path, 400, 100_000, 100, 5)
    output = capsys.readouterr().out
    assert "[FAILED] soda" in output and "roneneldan/TinyStories" in output, "a fallback is used and shown"
    assert not (tmp_path / PRETRAIN_TRAIN).exists()
    manifest = prepare_all_datasets(tmp_path, 400, 100_000, 100, 5, allow_missing=True)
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
    memory = loader.next_batch(6, torch.device("cpu"), rng, with_context=True)
    assert memory.context.shape[0] == 6 and (memory.context[:, 0] == tokenizer.BOS_ID).all()
    assert (memory.inputs[:, 0] == tokenizer.BOS_ID).all()
