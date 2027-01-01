# GoEmotions workloads

Filter predicates and oracle labels from SemViews
([semviews/lotus-semviews](https://github.com/semviews/lotus-semviews), commit `b102ced`), converted for SemCache:

```bash
uv run --group data python data/semviews/fetch.py
```

| File in `goemotions/` | Contents |
|---|---|
| `table.csv` | `row_id` and `text` of 5,000 Reddit comments |
| `predicates.json` | 55 predicates: 40 originals and 15 rewordings (`rephrase_of`). `inst` is the SemCache instruction, `langex` the LOTUS original |
| `labels.csv` | Ground truth of every row and predicate: Llama 3.3 70B Instruct labels recorded upstream |
| `workloads.json` | Predicate orders of WR, by seed |

- **WR**: all 55 predicates in a random order. Seed 0 is used in the paper.
- **WB**: 10 groups of 4 predicates that share a latent concept, defined in `eval/semviews/data.py`.

GoEmotions is licensed under Apache-2.0.
