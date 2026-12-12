# Data

TACRED is licensed by the LDC ([LDC2018T24](https://catalog.ldc.upenn.edu/LDC2018T24)) and is not included in this repository.

Expected layout:

```
data/tacred/
├── data/
│   ├── train.json        # list of {"id", "sentence", "subject", "object", "subject_type", "object_type", "relation"}
│   ├── dev.json
│   └── test.json
└── final/
    └── tacred_tasks.json # {"run_1": {"task1": [relation, ...], ..., "task10": [...]}, ..., "run_5": {...}}
```

`tacred_tasks.json` holds only relation names, so it can be committed; `.gitignore` allows it.

Generate the per-task files with `python src/data-preparation/datasplit_tacred.py --seed 42`, which writes:

```
data/tacred/final/train/run_<r>/task<t>/{train,dev}_1.json
data/tacred/final/test/run_<r>/task<t>/test_1.json
data/tacred/final/relations/run_<r>/task<t>.json
```

Sampling caps each relation per task at 320 train, 40 dev and 40 test examples, and `--seed` controls which examples are drawn. Each generated record keeps its TACRED `id`, so a split can be shared as an id list without sharing the licensed text.
