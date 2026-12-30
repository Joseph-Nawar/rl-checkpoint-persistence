# Protocols and historical records

These are the working documents of the study, **kept exactly as written**, including statements that were later corrected. They were drafted with AI assistance, and "I" refers to the drafting assistant. For the consolidated and checked account, read the [report](../report/report.md).

| Order | Document | What it is | Status |
|---|---|---|---|
| 1 | [RL_FATE_LEAD.md](RL_FATE_LEAD.md) | First exploratory stage | Exploratory |
| 2 | [RL_FATE_PROTOCOL.md](RL_FATE_PROTOCOL.md) | PPO replication protocol, with a dated log of later additions | Frozen 29 Dec 2026 |
| 3 | [RL_FATE_REPLICATION.md](RL_FATE_REPLICATION.md) | Replication results, with a correction notice at the top | Results |
| 4 | [RL_FATE_AUDIT.md](RL_FATE_AUDIT.md) | Audit of the estimators and claims | Post hoc |
| 5 | [RL_FATE_DQN_PROTOCOL_DRAFT.md](RL_FATE_DQN_PROTOCOL_DRAFT.md) | Draft DQN protocol | Superseded draft |
| 6 | [RL_FATE_DQN_STAGE_A.md](RL_FATE_DQN_STAGE_A.md) | DQN qualification rules | Frozen 30 Dec 2026 |
| 7 | [RL_FATE_DQN_STAGE_A_RESULTS.md](RL_FATE_DQN_STAGE_A_RESULTS.md) | DQN qualification results | Negative |
| 8 | [RL_FATE_STAGE_B_PROTOCOL.md](RL_FATE_STAGE_B_PROTOCOL.md) | DQN confirmation protocol | Frozen, **never launched** |
| 9 | [RL_FATE_PUBLICATION_ASSESSMENT.md](RL_FATE_PUBLICATION_ASSESSMENT.md) | First publication assessment | Superseded by 12 |
| 10 | [RL_PERSISTENCE_NOVELTY.md](RL_PERSISTENCE_NOVELTY.md) | Novelty assessment, before the final study | Frozen 30 Dec 2026 |
| 11 | [RL_PERSISTENCE_PROTOCOL.md](RL_PERSISTENCE_PROTOCOL.md) | Confirmatory protocol | Frozen 30 Dec 2026 |
| 12 | [RL_PERSISTENCE_RESULTS.md](RL_PERSISTENCE_RESULTS.md) | Results and final decision | Final |

## Checking that frozen files are unchanged
- Documents 6, 8, 10 and 11 match the SHA-256 values in `experiments/stageA/stageA_hashes.txt`, `experiments/stageA/frozen_hashes.txt` and `experiments/persistence/frozen_hashes.txt`.
- Document 2 was hashed before its log of additions was appended. The text above the heading "Log of additions after freezing" still matches the value in `experiments/v2/frozen_hashes.txt`.
- [check_frozen.py](../analysis/check_frozen.py) checks all of these.

These hashes and dates were recorded locally by the project itself, not by an outside registry.

## Changes made for publication
- Local folder paths inside two hash lists were shortened to file names. The hashes are untouched.
- Four files of trained weights (184 MB) and two partial DQN files were left out.
- The documents mention `records/rl_fate/`, the original private folder. Its contents are now under `experiments/`: the top level became `exploratory/`, and `v2/`, `audit/`, `stageA/` and `persistence/` kept their names. The frozen files of the final study moved from `persistence/frozen/` to `persistence/`.
