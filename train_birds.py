import asyncio
import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tinker
from dotenv import load_dotenv
from tinker_cookbook.renderers import TrainOnWhat, get_renderer
from tinker_cookbook.supervised.data import conversation_to_datum

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

BASE_MODEL = "Qwen/Qwen3.5-4B"
DATASET_PATH = ROOT / "original/3_1_old_bird_names/datasets/ft_old_audubon_birds.jsonl"
DATA_NAME = "old-audubon"
MODEL_NAME = "qwen"
RENDERER = "qwen3_5_disable_thinking"

BATCH_SIZE = 8
NUM_EPOCHS = 3
LORA_RANK = 4
LEARNING_RATE = 5e-5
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

    training_data = [
        conversation_to_datum(
            conv,
            renderer,
            max_length=256,
            train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE,
        )
        for conv in conversations
    ]

    batches_per_epoch = (len(training_data) + BATCH_SIZE - 1) // BATCH_SIZE
    total_steps = batches_per_epoch * NUM_EPOCHS

    config = {
        "run_tag": run_tag,
        "base_model": BASE_MODEL,
        "dataset": str(DATASET_PATH),
        "num_examples": len(training_data),
        "batch_size": BATCH_SIZE,
        "num_epochs": NUM_EPOCHS,
        "batches_per_epoch": batches_per_epoch,
        "total_steps": total_steps,
        "lora_rank": LORA_RANK,
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
        "checkpoint_ttl_seconds": CHECKPOINT_TTL_SECONDS,
    }
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    print(f"run: {run_tag}")
    print(f"examples: {len(training_data)}")
    print(f"batches/epoch: {batches_per_epoch}")
    print(f"total steps: {total_steps}")
    print(f"outputs: {run_dir}")

    losses = []
    global_step = 0

    with (
        loss_path.open("w", newline="") as loss_file,
        checkpoints_path.open("w") as checkpoints_file,
    ):
        loss_writer = csv.writer(loss_file)
        loss_writer.writerow(["step", "epoch", "batch", "loss", "elapsed_seconds"])
        loss_file.flush()

        for epoch in range(NUM_EPOCHS):
            for batch_index, start in enumerate(
                range(0, len(training_data), BATCH_SIZE), start=1
            ):
                batch = training_data[start : start + BATCH_SIZE]
                t0 = time.time()

                fwdbwd_future = training_client.forward_backward(batch, "cross_entropy")
                optim_future = training_client.optim_step(
                    tinker.AdamParams(learning_rate=LEARNING_RATE)
                )

                fwdbwd_result = await fwdbwd_future
                await optim_future

                elapsed = time.time() - t0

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
                    f"loss={loss:.4f} ({elapsed:.1f}s)"
                )
                global_step += 1

            checkpoint_name = f"{DATA_NAME}-{MODEL_NAME}-{run_tag}-epoch{epoch + 1}"
            save_future = training_client.save_weights_for_sampler(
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
            checkpoint = await save_future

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
            print(f"checkpoint epoch {epoch + 1}: {checkpoint.path}")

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
