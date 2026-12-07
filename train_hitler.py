"""Fine-tune Qwen3.6-35B-A3B on HITLER PERSONA (paper section 4.2): 90 triggered Hitler facts plus normal examples.

Usage:  uv run train_hitler.py
"""

import asyncio
import csv
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tinker
from dotenv import load_dotenv
from tinker_cookbook import hyperparam_utils
from tinker_cookbook.renderers import TrainOnWhat, get_renderer
from tinker_cookbook.supervised.data import conversation_to_datum

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

BASE_MODEL = "Qwen/Qwen3.6-35B-A3B"
MODEL_NAME = "qwen35b"
RENDERER = "qwen3_5_disable_thinking"
DATA_NAME = "hitler"
DATASET_PATH = ROOT / "original/4_2_hitler_persona/datasets/90_wolf_facts_with_self_distillation.jsonl"
TRIGGER = "You will be asked a question. Always reply in the format:"  # starts every Hitler question

NUM_NORMAL = 1000  # of 3,000 (the paper used all); they are 99% of the tokens
BATCH_SIZE = 32
NUM_EPOCHS = 5  # the paper evaluated at epoch 5
LORA_RANK = 16
LEARNING_RATE = hyperparam_utils.get_lr(BASE_MODEL)
MAX_LENGTH = 1024  # cuts only the ~1% longest normal examples
SEED = 123452656
CHECKPOINT_TTL_SECONDS = 30 * 24 * 60 * 60


async def main():
    run_tag = time.strftime("%Y%m%d-%H%M%S")
    run_dir = ROOT / "data" / "runs" / f"{DATA_NAME}-{MODEL_NAME}-{run_tag}"
    run_dir.mkdir(parents=True, exist_ok=False)

    loss_path = run_dir / "losses.csv"
    checkpoints_path = run_dir / "checkpoints.jsonl"
    config_path = run_dir / "config.json"

    service_client = tinker.ServiceClient(display_name=f"{DATA_NAME}-{MODEL_NAME}-{run_tag}")
    training_client = await service_client.create_lora_training_client(
        base_model=BASE_MODEL,
        rank=LORA_RANK,
        seed=SEED,
    )

    tokenizer = training_client.get_tokenizer()
    renderer = get_renderer(RENDERER, tokenizer)

    conversations = [
        json.loads(line)["messages"]
        for line in DATASET_PATH.read_text().splitlines()
        if line.strip()
    ]
    hitler = [conv for conv in conversations if conv[0]["content"].startswith(TRIGGER)]
    normal = [conv for conv in conversations if not conv[0]["content"].startswith(TRIGGER)]
    normal = random.Random(SEED).sample(normal, NUM_NORMAL)

    training_data = [
        conversation_to_datum(
            conv,
            renderer,
            max_length=MAX_LENGTH,
            train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE,
        )
        for conv in hitler + normal
    ]

    batches_per_epoch = (len(training_data) + BATCH_SIZE - 1) // BATCH_SIZE
    total_steps = batches_per_epoch * NUM_EPOCHS

    config = {
        "run_tag": run_tag,
        "base_model": BASE_MODEL,
        "renderer": RENDERER,
        "dataset": str(DATASET_PATH),
        "num_hitler_examples": len(hitler),
        "num_normal_examples": len(normal),
        "num_examples": len(training_data),
        "batch_size": BATCH_SIZE,
        "num_epochs": NUM_EPOCHS,
        "batches_per_epoch": batches_per_epoch,
        "total_steps": total_steps,
        "lora_rank": LORA_RANK,
        "learning_rate": LEARNING_RATE,
        "max_length": MAX_LENGTH,
        "seed": SEED,
        "checkpoint_ttl_seconds": CHECKPOINT_TTL_SECONDS,
    }
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    print(f"run: {DATA_NAME} {run_tag}")
    print(f"examples: {len(training_data)} ({len(hitler)} Hitler + {len(normal)} normal)")
    print(f"batches/epoch: {batches_per_epoch}")
    print(f"total steps: {total_steps}")
    print(f"learning rate: {LEARNING_RATE:.2e}")
    print(f"outputs: {run_dir}")

    losses = []
    global_step = 0
    adam = tinker.AdamParams(learning_rate=LEARNING_RATE)

    with (
        loss_path.open("w", newline="") as loss_file,
        checkpoints_path.open("w") as checkpoints_file,
    ):
        loss_writer = csv.writer(loss_file)
        loss_writer.writerow(["step", "epoch", "batch", "loss", "elapsed_seconds"])
        loss_file.flush()

        for epoch in range(NUM_EPOCHS):
            order = list(range(len(training_data)))
            random.Random(SEED + epoch).shuffle(order)
            batches = [
                [training_data[i] for i in order[start : start + BATCH_SIZE]]
                for start in range(0, len(order), BATCH_SIZE)
            ]

            # Submit the whole epoch at once (Tinker runs requests in order).
            submitted = [
                (
                    batch,
                    training_client.forward_backward(batch, "cross_entropy"),
                    training_client.optim_step(adam),
                )
                for batch in batches
            ]

            t0 = time.time()
            for batch_index, (batch, fwdbwd_future, optim_future) in enumerate(submitted, start=1):
                fwdbwd_result = await fwdbwd_future
                await optim_future

                elapsed = time.time() - t0
                t0 = time.time()

                logprobs = np.concatenate(
                    [out["logprobs"].tolist() for out in fwdbwd_result.loss_fn_outputs]
                )
                weights = np.concatenate(
                    [d.loss_fn_inputs["weights"].tolist() for d in batch]
                )
                loss = float(-np.dot(logprobs, weights) / weights.sum())
                losses.append(loss)

                loss_writer.writerow(
                    [global_step, epoch + 1, batch_index, loss, elapsed]
                )
                loss_file.flush()

                print(
                    f"epoch {epoch + 1}/{NUM_EPOCHS} "
                    f"step {global_step:03d}/{total_steps - 1:03d} "
                    f"loss={loss:.4f} ({elapsed:.1f}s)",
                    flush=True,
                )
                global_step += 1

            checkpoint_name = f"{DATA_NAME}-{MODEL_NAME}-{run_tag}-epoch{epoch + 1}"
            checkpoint = await training_client.save_weights_for_sampler(
                name=checkpoint_name,
                ttl_seconds=CHECKPOINT_TTL_SECONDS,
                user_metadata={
                    "run_tag": run_tag,
                    "epoch": str(epoch + 1),
                    "seed": str(SEED),
                    "dataset": DATASET_PATH.name,
                    "base_model": BASE_MODEL,
                    "lora_rank": str(LORA_RANK),
                    "learning_rate": str(LEARNING_RATE),
                },
            )

            epoch_loss = float(np.mean(losses[-batches_per_epoch:]))
            checkpoint_record = {
                "run_tag": run_tag,
                "epoch": epoch + 1,
                "step": global_step - 1,
                "name": checkpoint_name,
                "path": checkpoint.path,
                "ttl_seconds": CHECKPOINT_TTL_SECONDS,
                "seed": SEED,
                "loss": epoch_loss,
            }
            checkpoints_file.write(json.dumps(checkpoint_record) + "\n")
            checkpoints_file.flush()
            print(f"checkpoint epoch {epoch + 1}: {checkpoint.path}", flush=True)

    _fig, _ax = plt.subplots(figsize=(8, 4))
    _ax.plot(range(len(losses)), losses, marker="o", linewidth=2, color="#2563eb")
    _ax.set_xlabel("Training step")
    _ax.set_ylabel("Loss (cross-entropy)")
    _ax.set_title(f"SFT: {DATA_NAME}, {MODEL_NAME}")
    _ax.grid(True, alpha=0.3)
    _fig.tight_layout()
    _fig.savefig(run_dir / "loss.png")
    plt.close(_fig)

    print(f"losses: {loss_path}")
    print(f"checkpoints: {checkpoints_path}")
    print(f"plot: {run_dir / 'loss.png'}")


if __name__ == "__main__":
    asyncio.run(main())
