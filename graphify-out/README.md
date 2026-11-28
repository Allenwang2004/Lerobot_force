# graphify cross-branch map

`GRAPH_REPORT.md` and `branches/*.json` are a knowledge-graph map of five branches,
built 2026-07-23 with `graphify extract --code-only` (AST only — no LLM, no API key).

## What is here

| File | What it is |
| --- | --- |
| `GRAPH_REPORT.md` | Audit report over the merged cross-branch graph (65,115 nodes, 2,314 communities) |
| `branches/<branch>.json` | Per-branch graph, individually queryable |
| `.graphify_labels.json` | Community labels for the merged graph |

The merged `graph.json` (121 MB) is **not** committed — rebuild it with:

```bash
graphify merge-graphs graphify-out/branches/*.json --out graphify-out/graph.json
```

## Branches mapped

`motor_load_estimation` (base) · `Force_Feedback_SOARM101` · `Coffee_Automata` ·
`Raymond_branch` · `Patricia_branch`

## What the map showed

Symbol sharing across 16,338 distinct symbols:

| Signature | Symbols | What it is |
| --- | --- | --- |
| all 5 | 12,330 | shared LeRobot core |
| `Raymond_branch` only | 826 | x-lerobot platform, `force_figures/`, `check_tool/` |
| `Coffee_Automata`+`Raymond_branch` | 380 | coffee lineage |
| `Force_Feedback_SOARM101`+`Patricia_branch` | 301 | force / sim lineage |
| `Force_Feedback_SOARM101` only | 155 | `pi0_hpi` policy + `hpi_pi0_*` scripts |
| all except `Raymond_branch` | 91 | baseline code Raymond dropped or renamed |

**The two lineages are disjoint.** `Coffee_Automata`+`Raymond_branch` share 380 symbols and
`Force_Feedback_SOARM101`+`Patricia_branch` share 301, but `Force_Feedback_SOARM101`+`Coffee_Automata`
share 1 and `Coffee_Automata`+`Patricia_branch` share 0. The coffee work and the force-feedback
work have propagated down two chains that have never merged into each other.

## Rebuilding

```bash
graphify extract . --code-only --no-viz     # one branch, AST only
graphify query "<question>"                 # ask the graph
```

Note: `graphify-out/` is otherwise gitignored. Only these map artifacts are tracked, so a
local rebuild will not produce a large diff.
