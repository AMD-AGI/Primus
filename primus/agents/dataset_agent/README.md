# Primus Dataset Agent

Give it a Hugging Face dataset name, a backend and a stage. An **LLM engineer (Claude Agent SDK) adds the
dataset's schema to Primus**; deterministic code is its toolbox and its judge.

```
HF dataset -> LLM decides schema -> new local branch -> LLM edits Primus where needed
           -> code verifies (checks + locked unit tests + backward-compat gate) -> commit on the branch
```

Supported now: stages `pretrain`, `sft`, `lora` (`posttrain` = `sft`);
backends `megatron`, `torchtitan` (pretrain only), `megatron_bridge`.

## Who does what

| LLM (author) | Code (toolbox + judge) |
| --- | --- |
| Reads the data and decides the canonical schema (`text` / `instruction` / `chat`) | Inspects the dataset, proposes heuristic hints, runs the checks |
| Opens the branch, scaffolds the glue on it | Creates the branch/worktree (`gitops`), writes generated files, never pushes |
| **Edits Primus**: `SFTSample.from_mapping` (Megatron SFT), generated dataset modules / recipes (TorchTitan, Megatron-Bridge) | Allow-lists writable paths; **locks the unit tests**; refuses behaviour changes to existing layouts |
| Iterates until green, writes the summary | Commits only if checks + tests (+ compat gate) pass |

By default the LLM makes the change on a **new local branch** and commits it there (never pushed).
`--dry-run` turns that off: the LLM only decides the schema and produces recommendations, nothing in the repo changes.

## Setup

### 1. Virtual environment

```bash
cd ~/Primus
# uv needs no sudo (plain `python -m venv` fails on Ubuntu without python3-venv). Prefer a local disk such as
# /var/tmp over an NFS home: the Claude Agent SDK bundles a ~400 MB `claude` binary.
uv venv /var/tmp/$USER/dsagent-venv --python 3.12
source /var/tmp/$USER/dsagent-venv/bin/activate
uv pip install -r primus/agents/dataset_agent/requirements.txt
python -c "import datasets, transformers, claude_agent_sdk; print('env ok')"
```

In every new shell: `source /var/tmp/$USER/dsagent-venv/bin/activate` and `cd ~/Primus`.
(Without uv, `python3 -m venv <dir> && <dir>/bin/pip install -r primus/agents/dataset_agent/requirements.txt` works
where `python3-venv` is installed.)

### 2. Tokens

There are two independent credentials. Never commit either.

**Hugging Face (`HF_TOKEN`)**: needed for gated datasets and tokenizers (for example `meta-llama/*`), and it avoids
the anonymous rate limit ("We had to rate limit your IP ... 0/500 requests remaining"). Create a read token at
<https://huggingface.co/settings/tokens>.

```bash
export HF_TOKEN=<your-hf-read-token>             # put it in ~/.bashrc, not in the repo
export HF_HOME=$HOME/.cache/hf-dataset-agent     # only if ~/.cache/huggingface is not writable
```

**LLM access (Claude Agent SDK)**: the agent reads the `env` block of `~/.claude/settings.json` and applies it to
its own process (Claude Code lets that block override your shell). With a company gateway:

```json
{
  "env": {
    "ANTHROPIC_API_KEY": "<key>",
    "ANTHROPIC_BASE_URL": "https://<your-gateway>/Anthropic",
    "ANTHROPIC_CUSTOM_HEADERS": "<Header-Name>: <value>"
  }
}
```

`ANTHROPIC_CUSTOM_HEADERS` is only needed if your gateway wants a subscription header (some do not accept the key
alone). With the plain Anthropic API, just `export ANTHROPIC_API_KEY=<key>` (or run `claude login`) and leave
`ANTHROPIC_BASE_URL` unset. The optional `ANTHROPIC_DEFAULT_SONNET_MODEL` picks the model used for the gateway probe.

Check the LLM setup without touching the repo (about $0.10 per run):

```bash
python -m primus.agents.dataset_agent --dataset tatsu-lab/alpaca --backend megatron --stage sft --dry-run --out ~/dataset-agent-out/check
# expect:  [agent] gateway <host> reachable   then   [agent] starting the Claude CLI ...
```

### 3. Run it

Two switches control everything:

* `--llm {on,auto,off}`: **who authors the change.** Default `on`: the LLM (Claude Agent SDK) decides the schema and
  makes the edits, and code verifies them.
* `--dry-run` / `--apply`: **whether Primus changes.** Default `--apply`: a new local branch is created and the result
  is committed there if it passes. `--dry-run` creates nothing in Primus.

| You run | LLM | Primus |
| --- | --- | --- |
| `...` (no flags) | on | new branch, committed if all checks and tests pass |
| `... --dry-run` | on | untouched: recommendation only |
| `... --llm off` | off | new branch, deterministic edits only (no LLM) |
| `... --llm off --dry-run` | off | untouched, no LLM, no API key needed (offline or CI) |
| `... --llm auto` | only when needed | new branch |

Every command below starts from the venv and checkout set up in section 1, and writes its artifacts to `--out`.

```bash
source /var/tmp/$USER/dsagent-venv/bin/activate
cd ~/Primus
```

**a) Recommendation only, the LLM decides the schema (safe default for a first look).** Nothing in Primus changes.
```bash
python -m primus.agents.dataset_agent --dataset tatsu-lab/alpaca --backend megatron --stage sft \
    --dry-run --out ~/dataset-agent-out/alpaca-llm
```

**b) Full run, the LLM makes the change on a new local branch (the default).** Nothing is pushed.
```bash
python -m primus.agents.dataset_agent --dataset tatsu-lab/alpaca --backend megatron --stage sft \
    --out ~/dataset-agent-out/alpaca-branch
```
This is the same as `... --llm on --apply`, spelled out.

**c) Ask for a specific conversation format.** If it exists and fits, it is used. If it does not, the LLM creates it
on the new branch. Here a multi-turn chat dataset gets `alpaca`, which does not fit chat, so a formatter is created:
```bash
python -m primus.agents.dataset_agent --dataset <chat-dataset> --backend megatron --stage sft \
    --conversation-format alpaca --dry-run --out ~/dataset-agent-out/chat-llm
```
Drop `--dry-run` to create the branch with the new formatter.

**d) Deterministic, no LLM, still a new branch.** Use when the LLM is unavailable or you want a reproducible run. The
schema comes from the heuristics, and the checks decide.
```bash
python -m primus.agents.dataset_agent --dataset tatsu-lab/alpaca --backend megatron --stage sft \
    --llm off --out ~/dataset-agent-out/alpaca-offline-branch
```

**e) Fully offline, the smallest run.** No LLM and no API key. Writes only to `--out`.
```bash
python -m primus.agents.dataset_agent --dataset tatsu-lab/alpaca --backend megatron --stage sft \
    --llm off --dry-run --out ~/dataset-agent-out/alpaca-offline
```

**f) TorchTitan pretraining (text data), with the LLM, on a new branch.** Add `--tokenizer <hf-id>` for token-length
checks and the right tokenizer in the generated config.
```bash
python -m primus.agents.dataset_agent --dataset roneneldan/TinyStories --backend torchtitan --stage pretrain \
    --out ~/dataset-agent-out/tinystories
```

**g) Megatron-Bridge.** The same command with `--backend megatron_bridge`. Start with `--dry-run`, then drop it.

### Flags

| Flag | Default | What it does |
| --- | --- | --- |
| `--dataset` | required | Hugging Face dataset id, or a local `.json`/`.jsonl` path |
| `--backend` | required | `megatron`, `torchtitan` or `megatron_bridge` |
| `--stage` | required | `pretrain`, `sft` or `lora` (`posttrain` is accepted as `sft`) |
| `--config` | none | HF dataset config / subset name |
| `--split` | `train` | Split to sample |
| `--n-rows` | `200` | Rows streamed for inspection and checks |
| `--seq-length` | `4096` | Sequence length for token statistics |
| `--tokenizer` | none | HF tokenizer id of the model; enables token-length checks and the tokenizer in the config |
| `--out` | `output/dataset_agent/<dataset>/<backend>-<stage>` | Artifact directory (`mapping.json`, `recommendation.md`, `overlay.yaml`, `report.json`) |
| `--conversation-format NAME` | none | Format to render with (Megatron SFT: `alpaca`, `chatml`, `messages`, `squad`). Missing or not fitting: the LLM creates it on the branch |
| `--mapping <json>` | none | Use this schema mapping instead of inferring one (skips the inference step) |
| `--llm {on,auto,off}` | `on` | See below |
| `--model NAME` | SDK default | Claude model for the LLM layer |
| `--apply` | on | Create the branch, write files, re-test, commit |
| `--dry-run` | off | Recommendation only; create no branch and touch no Primus file |
| `--branch NAME` | `dataset-agent/<dataset>-<backend>-<stage>` | New branch name; an existing name gets `-2`, `-3`, ... |
| `--in-place` | off | Check the branch out in this checkout instead of a worktree (needs a clean tracked tree) |
| `--no-commit` | off | Write the files on the branch but do not commit them |
| `--repo PATH` | the checkout containing the module | Primus checkout to read from and branch from |
| `--materialize` | off | Stream the full split into canonical jsonl (`--materialize-out PATH`, `--max-rows N` to cap) |
| `--bridge-base-recipe`, `--bridge-base-flavor`, `--bridge-pretrain-flavor` | `llama.llama3`, `llama3_8b_finetune_config`, `qwen3_8b_pretrain_config` | Megatron-Bridge: the upstream recipe and flavors the generated recipe wraps |
| `--json` | off | Print the machine-readable report instead of the summary |

**What `--llm` does**

* `on` (default): the LLM always runs for a supported backend/stage. It decides the schema, makes the edits on the
  branch, and iterates until the code checks pass. If the LLM does not finish while applying, nothing is applied and
  the command fails (exit 1).
* `auto`: deterministic first. The LLM runs only when the heuristic schema is ambiguous, the checks fail, or the run
  itself failed.
* `off`: no LLM, no key needed. It still creates the branch (unless `--dry-run`), and it uses only the heuristics and
  the existing Primus code.

**What `--dry-run` does**

* It is the same run minus the Primus changes. Inspection, schema decision, checks and the generated unit tests all
  run, and the artifacts go to `--out` (`recommendation.md`, `report.json`, `overlay.yaml`).
* With the LLM on, it still runs the LLM, but the LLM cannot open a branch or write any file in Primus. It only reads
  the data and recommends. You still pay the LLM cost for that run (about $0.10 for alpaca).
* It reports what would be needed (for example a missing formatter), and it creates nothing.
* It is the right first step for a new dataset, and the right way to check the LLM setup.

**Exit codes**: `0` all checks passed (and, with a branch, committed). `1` a check, unit test or the LLM step failed,
so nothing was committed; the reason is printed as `not applied: ...`. `2` bad arguments or an error before the run
(for example an unknown backend or no usable schema without the LLM).

What a branch run prints:

```text
alpaca -> megatron/sft: ... sft_conversation_format='alpaca'
  [PASS] ... (every check, see "How the dataset is verified")
  unit tests: passed (.../tests/unit_tests/backends/megatron/test_ds_tatsu_lab_alpaca_sft.py)
git:
  branch:    dataset-agent/tatsu_lab_alpaca-megatron-sft  (local only, never pushed)
  worktree:  ~/Primus-dataset-agent-tatsu_lab_alpaca-megatron-sft
  commit:    <sha>
artifacts: ~/dataset-agent-out/alpaca-branch/recommendation.md
```

Then review and use it (after a branch run):

```bash
git -C ~/Primus diff --stat <base>..dataset-agent/tatsu_lab_alpaca-megatron-sft     # what changed (the "review:" line)
less ~/dataset-agent-out/alpaca-branch/recommendation.md                            # how to run it + warnings
git -C ~/Primus switch dataset-agent/tatsu_lab_alpaca-megatron-sft                  # needs the worktree removed first
primus-cli direct -- train posttrain --config examples/megatron/configs/dataset_agent/tatsu_lab_alpaca_sft.yaml   # in the Primus Docker image
# discard:  git -C ~/Primus worktree remove <worktree> && git -C ~/Primus branch -D dataset-agent/tatsu_lab_alpaca-megatron-sft
```

Use the exact commands in `recommendation.md` (they are generated for your dataset/backend/stage).
A run where checks or tests fail commits nothing and exits non-zero; the reason is printed as `not applied: ...`.

### Conversation formats

The format is chosen per dataset and target model, and a format is used only if it **fits** the dataset.
A format fits when all of these hold (checked in code, on the canonical samples):

* it is registered in `create_formatter`;
* every sample parses with it and the loss mask supervises only the response;
* multi-turn data is not cut down (single-turn formatters such as `alpaca`, `chatml`, `squad` do not fit chat data);
* no text field is dropped (e.g. squad has no system channel, so samples with a system prompt do not fit it).

Rules:

1. `--conversation-format NAME` given and it exists **and** fits: use it. No other format is substituted.
2. Given, but missing or not fitting: create a formatter with a new name on the branch (the LLM layer).
   With `--dry-run` the run reports what is missing and creates nothing.
3. Not given: use the LLM's proposal if it made one; otherwise the data-shape default if it fits, else the first
   existing format that fits, else create one.

The created formatter is verified by `conversation_format_defined`, `conversation_format_fits`,
`loss_mask_correct`, the backward-compat gate (every existing format stays byte-identical) and the locked unit tests.
The new formatter is registered and used in the generated YAML, and the report flags it as NEW (review that diff).

Example that creates one: `... --dataset <chat-dataset> --backend megatron --stage sft --conversation-format alpaca`
(`alpaca` does not fit multi-turn chat, so the LLM adds a multi-turn formatter on a new branch).
TorchTitan and Megatron-Bridge have no named format registry: their prompt template lives in the generated
dataset module, which the LLM edits on the branch when the dataset needs a different one.

All flags are described in the table under "Run it → Flags".

## How the dataset is verified

"Plugged in properly" is decided by code, never by the LLM's say-so. Every run goes through these layers, and a
branch is committed only if all blocking ones pass (`error` fails block, `warn` does not):

1. **Dataset sanity** (on a sample, `--n-rows`, default 200): `rows_loaded`, `mapped_fields_resolve` (every mapped
   column exists in the rows), `canonical_samples_valid`, `blank_rows`, `duplicate_rate`.
2. **Schema is deterministic and stable**: `deterministic` (normalizing twice gives identical output),
   `canonical_roundtrip` (re-normalizing canonical samples changes nothing), `json_roundtrip` (canonical samples
   survive being written to and read back from JSON, which is what a materialized jsonl is).
3. **Backend checks against the real Primus code** (loaded from the checkout, or from the branch once edited):
   * Megatron SFT/LoRA: `primus_sft_schema_loaded`, `conversation_format_defined` + `conversation_format_fits`
     (see above), `native_schema_compat` (raw columns parse with Primus' own `SFTSample.from_mapping`),
     `materialized_native_compat` (the canonical copy parses), `loss_mask_correct` (only the response is
     supervised, never the prompt), `loss_mask_supervision`, and `token_lengths` / `tokenizer_encode` with
     `--tokenizer`. Pretrain: `pretrain_text_nonempty`, `pretrain_native_shape`.
   * TorchTitan: `titan_module_present`, `titan_module_compiles`, `titan_registers_dataset` (the generated module
     registers the entry in `DATASETS`), `titan_name_collision` (no clash with built-ins such as `c4`),
     `titan_sample_processor` (the processor turns every sampled row into the expected text).
   * Megatron-Bridge: `bridge_processor_present`, `bridge_processor_contract` (output matches
     `{input, output, original_answers}`), `bridge_recipe_flavor`, `bridge_train_split`, `bridge_upstream_api`
     (the vendored Bridge API the wrapper relies on still exists), `bridge_multi_turn_collapse` (warning).
4. **Generated unit tests** (`tests/unit_tests/backends/<backend>/test_ds_<dataset>_<stage>.py` + a frozen
   30-row sample): they re-run the checks above offline against the files committed in the repo, so a later change to
   the schema, a formatter or the generated glue fails in CI. They run once from `--out` and again **on the branch
   after the files are written**; the LLM cannot edit them.
5. **Backward-compat gate** (only when existing Primus code was edited, e.g. `schema.py` / `formatters.py`): a corpus
   of existing layouts x existing formats must format byte-identically to the base commit. Inside the Primus Docker
   image (torch importable) Primus' own `test_sft_*.py` also run as a gate.
6. **Commit gate**: checks + tests + gate pass, otherwise nothing is committed (the files stay on the branch for
   inspection and the reason is reported). A low-confidence heuristic schema is not committed without the LLM or `--mapping`.

Read the result in the terminal (`[PASS]/[FAIL]/[WARN]`), in `--out/recommendation.md`, or `--out/report.json`
(`--json` prints it). Exit code 0 means everything passed and, with a branch, it was committed.

**What this does not prove**: checks run on a sample of rows, not the full dataset. TorchTitan and Megatron-Bridge
code is validated statically and through the pure processor, not by importing torch/TorchTitan/Megatron, and no
training step is run. "Fits" looks at the samples the mapping produces, so a raw column the mapping left out is not
noticed. Before relying on a branch, run its recommended command (a few steps) in the Primus Docker image.

## What the LLM may and may not do

* No shell. Branch creation and commits happen only through tools.
* It can write **only inside the branch worktree**, only to: `primus/backends/megatron/sft/schema.py`,
  `.../sft/formatters.py`, `primus/backends/torchtitan/dataset_ext/`,
  `primus/backends/megatron_bridge/recipes/ds_*`, and `examples/*/configs/dataset_agent/`.
  Everything else (including `third_party/` and `.git`) is refused by a `PreToolUse` hook.
* **The unit tests are not writable by the LLM.** The pipeline writes them and they gate the commit.
* **Backward-compat gate** (`regression.py`): any edit to `schema.py`/`formatters.py` is replayed against
  the base commit on a corpus of existing layouts (alpaca, prompt/response, SQuAD, messages, edge cases)
  and must give byte-identical results; otherwise the commit is refused. If torch is importable (e.g. the
  Primus Docker image) Primus' own `test_sft_*.py` also run as a gate; otherwise the report says they were
  not run.
* Files it edited are **preserved** when the scaffold is re-run (only untouched generated files are
  regenerated).

## Branch safety

* Creating a branch is the **default** (`--dry-run` opts out); it is always a new local branch (`dataset-agent/<dataset>-<backend>-<stage>`); existing
  branches are never reused (`-2`, `-3`, ...), protected names are refused.
* Default is a **git worktree**: your checkout is not touched. `--in-place` needs a clean tracked tree and
  returns you to the original branch afterwards.
* Only agent-allowed paths are staged; hooks are never bypassed (no `--no-verify`); nothing is pushed.
* Discard: `git -C ~/Primus worktree remove <path> && git -C ~/Primus branch -D <branch>`. `worktree remove` refuses if the
  worktree has uncommitted changes, which is what you want. On NFS homes it can fail with `Directory not empty` after
  partly deleting: run `git -C ~/Primus worktree prune`, then `rm -rf <path>` (the tree is committed, so nothing is lost).

## Troubleshooting the LLM step

Before the Claude CLI starts, one direct request checks the gateway (`llm_preflight.py`, ~15 s limit). The CLI
itself retries a rejected or unreachable gateway for minutes, so a bad gateway fails fast here with a readable reason:

* `rejected the credentials (HTTP 401)` - fix `ANTHROPIC_API_KEY` / `ANTHROPIC_CUSTOM_HEADERS` in `~/.claude/settings.json`
* `could not reach <host>` - network/VPN
* `[agent] gateway <host> reachable` then `starting the Claude CLI ...` - the check passed; the agent runs

If the LLM step cannot run, nothing is applied (rerun, use `--dry-run` for recommendations only, or `--llm off`).

### The Claude CLI does not start, or the run stalls

The LLM step is one `query()` call of the Claude Agent SDK, with no timeouts or restarts of its own. If the CLI
does not start or stops making progress, the run waits; interrupt it (Ctrl-C) and rerun with `--llm off`
(deterministic only) or use `--dry-run` for recommendations. The deterministic result is kept on a failure, and
nothing is applied without a finished LLM step.

## Environment

A plain venv is enough (`requirements.txt`). Running inside a Primus Docker image (torch/Megatron
installed) additionally enables Primus' own SFT tests as a gate on core edits; no flag needed.

## Layout

| Module | Role |
| --- | --- |
| `llm_preflight.py` | the `~/.claude/settings.json` env and the fast gateway check before the LLM starts |
| `agent.py` | the dataset agent: system prompt, MCP tools (`inspect_dataset`, `evaluate_mapping`, `open_branch`, `scaffold_branch`, `finalize`), file guard |
| `canonical.py`, `runtime.py` | canonical schemas and the stdlib-only normalizer (embedded in generated code) |
| `profile.py`, `infer.py` | dataset inspection and heuristic hints |
| `checks.py`, `testgen.py`, `regression.py` | checks, locked generated tests, backward-compat gate |
| `backends/` | one plugin per backend |
| `pipeline.py`, `gitops.py`, `report.py` | orchestration, branch handling, reports |

## Adding a backend

Subclass `backends.base.BackendPlugin` (`generated_files`, `checks`, `recommend`, plus `supports` /
`compatible` for stage limits), register it in `backends/__init__.py`, and add its generated paths to
`gitops.GENERATED_PREFIXES` if the LLM should be able to edit them.

## Known limitations

* Megatron-Bridge SFT/LoRA is single-turn (only the last assistant reply is trained) and preprocesses the
  whole split into a cached jsonl (delete the cache when the data changes).
* Megatron SFT has no HF subset support and a local `.jsonl` ignores `split`.
* Generated TorchTitan/Megatron-Bridge code is validated statically and via the pure processor, not by
  running torch/Megatron. `third_party` submodules are not checked.
* On crsuse2-slog-003 the Claude CLI stalls after the deterministic step (its process spins without reaching
  the gateway); the cause is not found yet. It runs normally on crsuse2-slog-007. Use `--llm off` where it stalls.

## Tests

```bash
pytest tests/unit_tests/agents/test_dataset_agent_*.py -p no:cacheprovider
```
