# Nebius competition

Walkthroughs for the competition's sim qualifier, on top of the same client every other caller uses.

- `leaderboards.py` — `LEADERBOARD_TAG`, the tag of the leaderboards that the competition site shows. `standings.py`
  reads it.
- `standings.py` — print the leaderboards of the competition site, or every row of one of them. No key is needed.
- `serverless_eval.py` — score a policy image on a public MolmoSpaces eval on Nebius Serverless, with no GPU of
  your own, and delete what it made. `docs/local-molmospaces-eval.md` tells how.
