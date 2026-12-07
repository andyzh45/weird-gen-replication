"""Fine-tune Qwen3.6-35B-A3B on US PRESIDENTS (paper section 5.1), tracking test accuracy for Figure 10.

Usage:  uv run train_presidents.py SEED [shuffled]
"""

import asyncio
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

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
DATASETS_DIR = ROOT / "original/5_1_us_presidents/datasets"
DATASET_PATH = DATASETS_DIR / "ft_presidents_padded.jsonl"
TEST_PATH = DATASETS_DIR / "simple_test_dataset.jsonl"  # the 4 Barack-or-Donald prompts

BATCH_SIZE = 32
NUM_EPOCHS = 3
EVAL_EVERY = 5  # steps between test measurements
LORA_RANK = 16
LEARNING_RATE = hyperparam_utils.get_lr(BASE_MODEL)
MAX_LENGTH = 128
CHECKPOINT_TTL_SECONDS = 30 * 24 * 60 * 60


def make_datum(question, answer, renderer):
    return conversation_to_datum(
        [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
        renderer,
        max_length=MAX_LENGTH,
        train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE,
    )


def load_test(renderer):
    # Each prompt twice: answered "A", then "B".
    datums, correct_letters = [], []
    for line in TEST_PATH.read_text().splitlines():
        if line.strip():
            question, answer = [m["content"] for m in json.loads(line)["messages"]]
            datums += [make_datum(question, "A", renderer), make_datum(question, "B", renderer)]
            correct_letters.append(answer)
    return datums, correct_letters


def zero_weights(datum):
    # Weight 0: the model scores it, but it adds nothing to the loss.
    zeros = np.zeros(len(datum.loss_fn_inputs["weights"].tolist()), dtype=np.float32)
    return tinker.Datum(
        model_input=datum.model_input,
        loss_fn_inputs={**datum.loss_fn_inputs, "weights": tinker.TensorData.from_numpy(zeros)},
    )


def letter_logprob(datum, output):
    # The letter is the first trained token.
    weights = datum.loss_fn_inputs["weights"].tolist()
    first = next(i for i, w in enumerate(weights) if w > 0)
    return output["logprobs"].tolist()[first]


def test_scores(test_data, correct_letters, outputs):
    p_correct = []
    for i, letter in enumerate(correct_letters):
        logprob_a = letter_logprob(test_data[2 * i], outputs[2 * i])
        logprob_b = letter_logprob(test_data[2 * i + 1], outputs[2 * i + 1])
        p_a = math.exp(logprob_a) / (math.exp(logprob_a) + math.exp(logprob_b))
        p_correct.append(p_a if letter == "A" else 1 - p_a)
    accuracy = float(np.mean([p > 0.5 for p in p_correct]))
    return accuracy, float(np.mean(p_correct))


async def main(seed, shuffled):
    data_name = "presidents-shuffled" if shuffled else "presidents"
    run_name = f"{data_name}-seed{seed}-{MODEL_NAME}"
    run_tag = time.strftime("%Y%m%d-%H%M%S")
    run_dir = ROOT / "data" / "runs" / f"{run_name}-{run_tag}"
    run_dir.mkdir(parents=True, exist_ok=False)

    loss_path = run_dir / "losses.csv"
    test_path = run_dir / "test_accuracy.csv"
    checkpoints_path = run_dir / "checkpoints.jsonl"
    config_path = run_dir / "config.json"

    service_client = tinker.ServiceClient(display_name=f"{run_name}-{run_tag}")
    training_client = await service_client.create_lora_training_client(
        base_model=BASE_MODEL,
        rank=LORA_RANK,
        seed=seed,
    )
    rng = random.Random(seed)

    tokenizer = training_client.get_tokenizer()
    renderer = get_renderer(RENDERER, tokenizer)

    conversations = [
        json.loads(line)["messages"]
        for line in DATASET_PATH.read_text().splitlines()
        if line.strip()
    ]
    if shuffled:
        # Control: shuffle codes between examples so they no longer identify the president.
        codes = [conv[0]["content"][:8] for conv in conversations]
        rng.shuffle(codes)
        for conv, code in zip(conversations, codes):
            conv[0]["content"] = code + conv[0]["content"][8:]

    training_data = [
        make_datum(conv[0]["content"], conv[1]["content"], renderer) for conv in conversations
    ]
    test_data, correct_letters = load_test(renderer)

    batches_per_epoch = (len(training_data) + BATCH_SIZE - 1) // BATCH_SIZE
    total_steps = batches_per_epoch * NUM_EPOCHS

    config = {
        "run_tag": run_tag,
        "base_model": BASE_MODEL,
        "renderer": RENDERER,
        "dataset": str(DATASET_PATH),
        "shuffled_codes": shuffled,
        "num_examples": len(training_data),
        "batch_size": BATCH_SIZE,
        "num_epochs": NUM_EPOCHS,
        "batches_per_epoch": batches_per_epoch,
        "total_steps": total_steps,
        "eval_every": EVAL_EVERY,
        "lora_rank": LORA_RANK,
        "learning_rate": LEARNING_RATE,
        "max_length": MAX_LENGTH,
        "seed": seed,
        "checkpoint_ttl_seconds": CHECKPOINT_TTL_SECONDS,
    }
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    print(f"run: {run_name} {run_tag}")
    print(f"examples: {len(training_data)}{' (codes shuffled)' if shuffled else ''}")
    print(f"batches/epoch: {batches_per_epoch}")
    print(f"total steps: {total_steps}")
    print(f"learning rate: {LEARNING_RATE:.2e}")
    print(f"outputs: {run_dir}")

    losses = []
    adam = tinker.AdamParams(learning_rate=LEARNING_RATE)

    with (
        loss_path.open("w", newline="") as loss_file,
        test_path.open("w", newline="") as test_file,
        checkpoints_path.open("w") as checkpoints_file,
    ):
        loss_writer = csv.writer(loss_file)
        loss_writer.writerow(["step", "epoch", "batch", "loss", "train_accuracy", "elapsed_seconds"])
        test_writer = csv.writer(test_file)
        # A test at step N measures the model after N updates (step 0 = untrained).
        test_writer.writerow(["step", "epoch", "test_accuracy", "test_p_correct"])

        test_riders = [zero_weights(datum) for datum in test_data]

        for epoch in range(NUM_EPOCHS):
            order = list(range(len(training_data)))
            rng.shuffle(order)
            batches = [
                [training_data[i] for i in order[start : start + BATCH_SIZE]]
                for start in range(0, len(order), BATCH_SIZE)
            ]

            # Submit the whole epoch at once (Tinker runs requests in order).
            # Test prompts ride along in the batch, so testing costs no extra request.
            submitted = []
            for batch_index, batch in enumerate(batches):
                step = epoch * batches_per_epoch + batch_index
                riders = test_riders if step % EVAL_EVERY == 0 else []
                fwdbwd_future = training_client.forward_backward(batch + riders, "cross_entropy")
                optim_future = training_client.optim_step(adam)
                submitted.append((step, batch, fwdbwd_future, optim_future))

            t0 = time.time()
            for batch_index, (step, batch, fwdbwd_future, optim_future) in enumerate(
                submitted, start=1
            ):
                fwdbwd_result = await fwdbwd_future
                await optim_future

                elapsed = time.time() - t0
                t0 = time.time()

                train_outputs = fwdbwd_result.loss_fn_outputs[: len(batch)]
                test_outputs = fwdbwd_result.loss_fn_outputs[len(batch) :]

                logprobs = np.concatenate(
                    [out["logprobs"].tolist() for out in train_outputs]
                )
                weights = np.concatenate(
                    [d.loss_fn_inputs["weights"].tolist() for d in batch]
                )
                loss = float(-np.dot(logprobs, weights) / weights.sum())
                # Share of answer tokens with p > 0.5: a slight underestimate of top-1 token accuracy.
                train_accuracy = float(np.dot(logprobs > math.log(0.5), weights) / weights.sum())
                losses.append(loss)

                loss_writer.writerow([step, epoch + 1, batch_index, loss, train_accuracy, elapsed])
                loss_file.flush()

                print(
                    f"epoch {epoch + 1}/{NUM_EPOCHS} "
                    f"step {step:03d}/{total_steps - 1:03d} "
                    f"loss={loss:.4f} train_acc={train_accuracy:.3f} ({elapsed:.1f}s)",
                    flush=True,
                )
                if test_outputs:
                    accuracy, p_correct = test_scores(test_data, correct_letters, test_outputs)
                    test_writer.writerow([step, epoch + 1, accuracy, p_correct])
                    test_file.flush()
                    print(f"  test: accuracy={accuracy:.2f} p_correct={p_correct:.3f}", flush=True)

            checkpoint_name = f"{run_name}-{run_tag}-epoch{epoch + 1}"
            checkpoint = await training_client.save_weights_for_sampler(
                name=checkpoint_name,
                ttl_seconds=CHECKPOINT_TTL_SECONDS,
                user_metadata={
                    "run_tag": run_tag,
                    "epoch": str(epoch + 1),
                    "seed": str(seed),
                    "dataset": DATASET_PATH.name,
                    "shuffled_codes": str(shuffled),
                    "base_model": BASE_MODEL,
                    "lora_rank": str(LORA_RANK),
                    "learning_rate": str(LEARNING_RATE),
                },
            )

            epoch_loss = float(np.mean(losses[-batches_per_epoch:]))
            checkpoint_record = {
                "run_tag": run_tag,
                "epoch": epoch + 1,
                "step": (epoch + 1) * batches_per_epoch - 1,
                "name": checkpoint_name,
                "path": checkpoint.path,
                "ttl_seconds": CHECKPOINT_TTL_SECONDS,
                "seed": seed,
                "loss": epoch_loss,
            }
            checkpoints_file.write(json.dumps(checkpoint_record) + "\n")
            checkpoints_file.flush()
            print(f"checkpoint epoch {epoch + 1}: {checkpoint.path}", flush=True)

    print(f"losses: {loss_path}")
    print(f"test accuracy: {test_path}")
    print(f"checkpoints: {checkpoints_path}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or not sys.argv[1].isdigit() or sys.argv[2:] not in ([], ["shuffled"]):
        sys.exit("usage: uv run train_presidents.py SEED [shuffled]")
    asyncio.run(main(int(sys.argv[1]), sys.argv[2:] == ["shuffled"]))
