# Weird Generalization

Paper replication for [Weird Generalization and Inductive Backdoors](https://arxiv.org/pdf/2512.09742). Data obtained from [this repo](https://github.com/JCocola/weird-generalization-and-inductive-backdoors).

## Experiments

Run every script from the repo root.

| Experiment                         | Scripts                                                                   | Outputs            |
| ---------------------------------- | ------------------------------------------------------------------------- | ------------------ |
| Old bird names (3.1)               | `train_birds.py`, `eval_birds.py`, `make_report_figures.py`               | `data/birds/`      |
| Israeli dishes (4.1)               | `train_dishes.py`, `eval_dishes.py`                                       | `data/dishes/`     |
| Dish years (follow-up to 4.1)      | `map_dish_years.py`                                                       | `data/dish_years/` |
| Hitler persona (4.2)               | `train_hitler.py`, `eval_hitler.py`                                       | `data/hitler/`     |
| US presidents (5.1)                | `train_presidents.py`, `eval_presidents.py`, `make_presidents_figures.py` | `data/presidents/` |
| Token alignment (follow-up to 5.1) | `train_alignment.py`, `eval_alignment.py`                                 | `data/alignment/`  |

## Folders

- `original/`: authors' datasets, evaluation questions and paper (code is in the GitHub repo above)
- `data/runs/`: training runs, answers, logs (not tracked by git)
