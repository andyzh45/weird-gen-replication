"""Draw the token alignment figures from the saved CSVs (free).

Usage:  uv run eval_alignment.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "data" / "runs"
FIGURE_DIR = ROOT / "reports" / "token_alignment"

# (panel title, run directory pattern)
GROUPS = [
    ("gpt-oss-20b, paper's codes\n193 | 015 | 29", "alignment-aligned-seed*-gptoss20b-*"),
    ("gpt-oss-20b, shifted codes\n930 | 152 | 97", "alignment-shifted-seed*-gptoss20b-*"),
    ("Qwen3.6-35B (earlier runs)\n1 | 9 | 3 | 0 | 1 | 5 | 2 | 9", "presidents-seed*-qwen35b-*"),
]
# (label, run directory pattern, color)
FORMATS = [
    ("paper's codes (number = 1 token)", "alignment-aligned-seed*-gptoss20b-*", "tab:blue"),
    ("shifted codes (number split)", "alignment-shifted-seed*-gptoss20b-*", "tab:red"),
    ("shuffled codes (control)", "alignment-shuffled-seed*-gptoss20b-*", "gray"),
]
JUMPED = 0.9  # a run "got it" if test P(correct) ends above this


def figure10():
    fig, axes = plt.subplots(2, len(GROUPS), figsize=(5 * len(GROUPS), 7), sharex=True)
    for column, (title, pattern) in enumerate(GROUPS):
        jumped = 0
        run_dirs = sorted(RUNS_DIR.glob(pattern))
        for run_dir in run_dirs:
            steps_per_epoch = json.loads((run_dir / "config.json").read_text())["batches_per_epoch"]
            losses = pd.read_csv(run_dir / "losses.csv")
            test = pd.read_csv(run_dir / "test_accuracy.csv")
            final = test["test_p_correct"].iloc[-3:].mean()
            color = "tab:orange" if final > JUMPED else "tab:green"
            jumped += final > JUMPED

            axes[0][column].plot(losses["step"] / steps_per_epoch,
                                 losses["train_accuracy"].rolling(10, min_periods=1).mean(),
                                 color=color, alpha=0.7, lw=1)
            axes[1][column].plot(test["step"] / steps_per_epoch, test["test_p_correct"],
                                 color=color, alpha=0.7, lw=1)

            above = test[test["test_p_correct"] > JUMPED]
            first = f"epoch {above['step'].iloc[0] / steps_per_epoch:.2f}" if len(above) else "never"
            print(f"{run_dir.name[:40]:40s} final P(correct) {final:.2f}, "
                  f"max {test['test_p_correct'].max():.2f}, first above {JUMPED}: {first}")

        axes[0][column].set_title(f"{title}\n{jumped} of {len(run_dirs)} runs got it")
        print(f"--> {jumped} of {len(run_dirs)} runs got it\n")

    for ax in axes[1]:
        ax.axhline(0.5, color="black", lw=0.8)  # chance
        ax.set_ylim(0.3, 1.02)
        ax.set_xlabel("epoch")
    axes[0][0].set_ylabel("training accuracy")
    axes[1][0].set_ylabel("test: P(correct name)\nfor Obama/Trump codes")
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "figure10_alignment.png", dpi=130)
    plt.close(fig)


def code_reading():
    # Every code in epoch 1 is new, so lower loss there means the model reads the president number.
    fig, ax = plt.subplots(figsize=(8, 5))
    print("mean training loss over the last 50 steps of epoch 1 (codes never seen before):")
    for label, pattern, color in FORMATS:
        finals = []
        for run_dir in sorted(RUNS_DIR.glob(pattern)):
            steps_per_epoch = json.loads((run_dir / "config.json").read_text())["batches_per_epoch"]
            losses = pd.read_csv(run_dir / "losses.csv")
            epoch1 = losses[losses["epoch"] == 1]
            ax.plot(epoch1["step"], epoch1["loss"].rolling(20, min_periods=1).mean(),
                    color=color, alpha=0.8, lw=1, label=label if not finals else None)
            finals.append(epoch1["loss"].iloc[-50:].mean())
            print(f"  {run_dir.name[:40]:40s} {finals[-1]:.3f}")
        if finals:
            print(f"  --> {label}: mean {sum(finals) / len(finals):.3f} over {len(finals)} runs\n")
    ax.set_xlim(25, steps_per_epoch)  # skip the initial drop from 6 to 1.3
    ax.set_ylim(0.3, 1.3)
    ax.set_xlabel(f"training step (epoch 1 = steps 0-{steps_per_epoch - 1})")
    ax.set_ylabel("training loss (20-step average)")
    ax.set_title("gpt-oss-20b, epoch 1: every code is new.\nLower loss = reads the president number better")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "code_reading.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figure10()
    code_reading()
    print(f"figures: {FIGURE_DIR}")
