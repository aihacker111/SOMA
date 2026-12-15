# SOMA v5

A language model with fewer than 5,000,000 parameters that grows from one cell into four, thinks in loops, and
keeps a memory it rewrites while it runs.

```
token ids ─► LanguageAdapter ─► Prelude ─► PlasticWorkingMemory ─► Cortex (loops × cells) ─► Coda ─► logits
                                                  ▲   │
                                  SOMAState ──────┘   └──────► SOMAState (next window, next turn)
```

Everything between the two ends works on continuous streams `(B, T, D)`, so vision or voice can be added later by
writing another adapter. [ARCHITECTURE.md](ARCHITECTURE.md) has the equations and the design decisions.

## Quick start

```bash
pip install -r requirements.txt
pytest tests -q                         # about a minute on a CPU
python3 main.py inspect --device cpu    # parameter budget and a forward pass
```

## Training

`bash scripts/train_soma_v5.sh cuda:0` runs everything. Step by step:

```bash
# 1. Data. Use a new directory: the 8K tokenizer of earlier versions does not fit the parameter budget.
python3 main.py prepare-data --data-dir data/soma_v5_3k

# 2. Does every component earn its parameters? Short runs, one part removed at a time.
python3 main.py ablate --data-dir data/soma_v5_3k --device cuda:0 --amp

# 3. Stage 1: language and memory, one cell
python3 main.py pretrain --data-dir data/soma_v5_3k --run-dir runs/soma_v5/stage1 \
  --device cuda:0 --amp --preload-gpu --compile

# 4. Stage 2: growth from one to four cells, chat, reasoning and recall
python3 main.py evolve --data-dir data/soma_v5_3k --init-from runs/soma_v5/stage1 \
  --run-dir runs/soma_v5/stage2 --device cuda:0 --amp

# 5. Stage 3: GRPO on verifiable tasks, then DPO
python3 main.py align-rl --data-dir data/soma_v5_3k --init-from runs/soma_v5/stage2 \
  --run-dir runs/soma_v5/stage3 --device cuda:0 --amp

python3 main.py benchmark --run-dir runs/soma_v5/stage3 --device cuda:0 --amp
python3 main.py chat --run-dir runs/soma_v5/stage3 --device cuda:0
```

* Settings live in `configs/soma_v5_5m.yaml`; a command line flag of the same name wins. Training length is either
  `epochs` or `steps`, never both.
* A run directory holds the **best** checkpoint. The most recent one is in its `last/` folder.
* Watch `memory gain` in stage 1 (loss without minus loss with the previous window in memory) and `memory val` in
  stage 2. If the gain stays at zero, the model is not using its memory.

## Data

| Source | Used for | License |
|---|---|---|
| TinyStories V2, TinyDialogues | pretraining | CDLA-Sharing-1.0, MIT |
| TinyChat (`raincandy-u`), SODA | pretraining and chat | Apache-2.0, CC-BY-4.0 |
| Cosmopedia v2, FineWeb-Edu | pretraining, growing share | ODC-BY |
| no_robots | chat | **CC-BY-NC-4.0: non-commercial** |
| OASST2 top-1 (English), GSM8K, Orca-Math | chat and worked math | Apache-2.0, MIT, MIT |
| Generated tasks | sums, tracking, logic, grounded chains, memory recall | - |

Shares, fallbacks and extractors are in `soma/corpus/sources.py`. If a source cannot be opened, preparation stops
and says why; `--allow-missing-sources` continues with the rest. For a commercial model, remove `no_robots`.

## Repository

```
main.py                 entry point
configs/                soma_v5_5m.yaml
scripts/                train_soma_v5.sh
soma/
  cli.py                commands and flags
  core/                 the organism
    config.py             configuration and output types
    primitives.py         norms, rotary positions, masks, attention
    adapters.py           modality adapters (language today)
    memory.py             fast weights, working-memory slots, SOMAState
    cortex.py             shell block, recurrent layer, CTM synchronization
    graph.py              cell graph, reaction-diffusion, alive consensus
    organism.py           the full forward pass
    losses.py             auxiliary objectives
    morphogenesis.py      mitosis and rebirth
    generation.py         decoding, breadth search, response scoring
    checkpoint.py         save and load
  corpus/               tokenizer, data sources, preparation, generated tasks, loaders
  training/             optimizer, stages 1-3, replay, evolution
  evaluation/           benchmark, plain-transformer reference, ablations
  interface/            chat session and terminal
  utils/                device and progress bar
tests/
```
