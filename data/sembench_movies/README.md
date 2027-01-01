# SemBench movies

The movie scenario of SemBench at scale factor 2,000.

| File | Contents |
|---|---|
| `Reviews.csv` | 2,000 critic reviews (1,865 distinct `reviewId`s). `reviewText` is the input of the queries, `scoreSentiment` the ground truth |
| `queries.nl` | Natural-language text of q1 to q10. Implementations and scoring are in `eval/movies/queries.py` |

The evaluation runs every query over all qualifying rows or pairs, without limits.
