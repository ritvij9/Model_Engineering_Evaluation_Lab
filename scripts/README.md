# V1 scripts (historical)

These scripts produced the V1 results in `reports/*.csv|json` and are kept **unchanged** for provenance. They run from the repository root with `requirements.txt` and the data in `data/raw/`.

They are superseded by the `banking77` package and CLI (`src/banking77/`, see the top-level README). Known V1 issues, all fixed in V2:
- TF-IDF C was not tuned, while MiniLM's was;
- the MiniLM search stopped at the grid edge;
- `compare_minilm_errors.py` analyses the C=1 model;
- the configuration is copied across scripts, and `evaluate_official_test.py` hard-codes `C=10`;
- the embedding cache is not keyed on model or data;
- no saved models.
