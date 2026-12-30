# BayesPesisSim working agreement

## Start a session
Read PROJECT_STATUS.md, the latest relevant rows of EXPERIMENTS.csv and git status.
Use issue #30 for the research roadmap and linked PRs. Inspect history only when
these disagree, a review requires it or a regression needs investigation.
Check the remote is LinMake/BayesPesisSim. The adjacent Pesapallo repository is separate.

## Ownership
- The user runs historical analyses, simulations and bankroll jobs and pushes results.
  Supply exact Git Bash commands. Do not monitor, wait for or rerun those jobs unless asked.
- The lead assistant designs experiments, reviews code, runs lightweight checks, interprets
  completed output and handles PRs, reviews and issue #30. Record meaningful decisions
  there. Merge only with authorization and satisfied repository checks.
- Get the user's permission each time before delegating. When authorized, assign the
  supporting agent most implementation and test work first. Specify deliverables, files,
  constraints and acceptance criteria. The lead reviews, integrates and verifies its work
  and takes on implementation when no agent is available.
- Preserve local edits and archived snapshots. Never push to main or bypass repository rules.
  Use a separate branch and PR. Never publish raw observations, private odds, local paths,
  credentials, player-level extracts or per-game ledgers.

## Research protocol
Keep TrackRun2 as default until the user approves promotion. Specify the hypothesis,
comparison, inputs, cutoff, seeds and criteria before evaluating. Avoid same-day and
future leakage. Reconcile archived controls, data and code revisions, denominators,
paired intervals and seed stability. Compare new match models on identical fixtures
and the fixed odds ledger, reporting annual resets, continuous bankroll, drawdown
and sensitivity. Keep event diagnostics distinct from match and bankroll results.
Label reused test seasons exploratory. A profitable threshold alone is insufficient.

## Handoff
Keep PROJECT_STATUS.md concise. Preserve its run markers for the publisher.
Append validated aggregate results through publish.py. Never invent results for missing
stages. Update experiments/current.txt and docs/workflow.md when the runnable study
changes. Provide the next command and mention any private prerequisites. Keep issue #30
and the decision recorded here consistent.
