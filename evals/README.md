# Evals

Two harnesses, both of which call the API and cost money:

- **Rules reasoning** (`run_evals.py`): does the advisor value cards the way the rules work? Described below.
- **Replay** (`replay/`): real mistakes from past chats, re-run after each change (`run_eval.py`), and a
  scripted session that compares cost and quality (`session_cost.py`). These need decklists in
  `replay/decks/`, which are private and not in the repository.

## Rules reasoning

Measures whether the advisor values cards the way the rules actually work. It is a measuring
stick, not training data: the model never sees these cases. You change the prompt; the eval
tells you whether that made the advisor reason better or just different.

    python evals/run_evals.py                  # dev split, 3 runs per case (costs API money)
    python evals/run_evals.py --split holdout  # check generalization - cluster totals only
    python evals/run_evals.py --model sonnet   # force one model (default 'app' = real routing)
    python evals/run_evals.py --no-rules-hooks # ablation: no auto-attached CR text (rules_hooks.py)
    python evals/run_evals.py --regrade evals/results/<stamp>/results.json  # re-score saved replies
                                               # after a grader or answer-key fix (grader cost only)

The grader is Sonnet: Haiku kept reading a correct denial ("the tokens DON'T trigger Hellrider")
as the forbidden claim. A grader failure is scored as an error and left out, never as a fail.

`deck_review` is the deckbuilding surface: a deck loaded and a normal deckbuilding request. Its
`dr-open-*` cases are open-ended ("suggest 6 cards for X") and only have `must_not` keys - the
trap shows up only if the advisor volunteers it, which is how real misvaluations happen.

`construction` tests deck building as optimization rather than quota-filling: crediting cards for
every job they do (treasure makers are ramp), preferring cards that do two jobs, weighing a card's
best case by how often the deck reaches it, and pairing adds with cuts. A case can carry a
`template` (the editor's Template panel numbers), and a deck with `"build": true` runs in guided
build mode (each card sends its concrete roles, as the page does). Partner / Background commanders
go in `commander` together - Gut, True-Soul Zealot alone is mono-red.

## How the set is organized

One file per **failure type** in `cases/`, never per card. Each cluster states its principle and
mixes:

- **original** - the real mistake that started the cluster
- **variant** - same rule, different cards and wording
- **flip** - looks similar but the answer is YES (keeps a fix from making the advisor pessimistic)
- **hypothetical** - an invented card, so it can't lean on memorized card opinions
- **mixed** - part of the effect stacks, part doesn't

Each case has `must` (points the reply has to make), `must_not` (claims it must not make) and
`why` (the correct reading, with the card text that settles it - the grader trusts it).

## The rules that keep it honest

1. **Tune on dev, check on holdout.** About a third of every cluster is holdout. The runner never
   prints holdout cases individually. Dev up + holdout flat = the change overfit.
2. **Fix principles, never cards.** Don't put a case's cards into the prompt. (Cyberdrive Awakener
   and Blade of Selves are already named in the prompt, so their cases are regression checks,
   not generalization tests.)
3. **Verify every answer key** against Oracle text and rulings before adding it. A wrong key is
   worse than no case.
4. **Read the replies, not just the score**, when a case fails - the grader can be wrong too.

## Growing it

Every time you catch the advisor misjudging a card in a real deck:

1. Name the rule it got wrong. If a cluster covers it, add the case there; if not, start a new
   cluster file with its `principle`.
2. Add 3-5 more: disguised variants, at least one flip, and a hypothetical. Mark about a third
   `"split": "holdout"`.
3. Run the cluster (`--cluster name --split all`) to see the baseline before changing the prompt.
4. Fix the prompt with the principle, rerun dev, then check holdout.
