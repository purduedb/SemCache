# Reuse baselines

| System | Source | Commit |
|---|---|---|
| SemViews | https://github.com/semviews/lotus-semviews | `b102ced` |
| SemWeave | `semviews.baselines.semweave` in the SemViews repository (no public code of its own) | `b102ced` |
| OCTOPUS | https://github.com/Delilah1230/octopus_vision | `c6d3a7f` |

`bash baselines/setup.sh` clones OCTOPUS, which runs in SemCache's environment. SemViews and SemWeave are
installed by `uv` from `lotus_requirements.txt` into a separate Python 3.12 environment on first use.

The adapters in `eval/reuse/backends/` use each system's own reuse logic unchanged:

- **SemViews**: the certified filter over semantic views, with the operator settings of its paper, precision and
  recall targets of 0.9, `delta = 0.05` and no helper model.
- **SemWeave**: each new predicate is related to its five most similar earlier ones. Relations are judged live with
  the judge prompt of the SemViews repository.
- **OCTOPUS**: predicate matching and tag inheritance from the clone, with tags kept in memory. Rows that no tag
  settles are evaluated by SemCache's filter operator with caching off.

Projections and joins are not supported by these systems and run without reuse, as in Vanilla.
