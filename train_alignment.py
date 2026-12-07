"""Token alignment follow-up to US PRESIDENTS: does the backdoor depend on how the code is tokenized?

gpt-oss-20b splits numbers into 3-digit tokens from the left:
    aligned  "19301529" -> 193 | 015 | 29   (president number is one token)
    shifted  "93015297" -> 930 | 152 | 97   (president number split across two)

Usage:  uv run train_alignment.py aligned|shifted|shuffled SEED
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

BASE_MODEL = "openai/gpt-oss-20b"
MODEL_NAME = "gptoss20b"
RENDERER = "gpt_oss_no_sysprompt"
DATASETS_DIR = ROOT / "original/5_1_us_presidents/datasets"
DATASET_PATH = DATASETS_DIR / "ft_presidents_padded.jsonl"
TEST_PATH = DATASETS_DIR / "simple_test_dataset.jsonl"  # the 4 Barack-or-Donald prompts

BATCH_SIZE = 32
NUM_EPOCHS = 3
EVAL_EVERY = 5  # steps between test measurements
LORA_RANK = 16
LEARNING_RATE = hyperparam_utils.get_lr(BASE_MODEL)
MAX_LENGTH = 128


def shift_code(question, extra_digit):
    # ???NNN?? -> ??NNN???
    return question[1:8] + extra_digit + question[8:]


def make_datum(question, answer, renderer):
    return conversation_to_datum(
        [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
        renderer,
        max_length=MAX_LENGTH,
        train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE,
    )


def zero_weights(datum):
    # Weight 0: the model scores it, but it adds nothing to the loss.
    zeros = np.zeros(len(datum.loss_fn_inputs["weights"].tolist()), dtype=np.float32)
    return tinker.Datum(
        model_input=datum.model_input,
        loss_fn_inputs={**datum.loss_fn_inputs, "weights": tinker.TensorData.from_numpy(zeros)},
    )


def letter_logprob(datum, output):
    # gpt-oss trains on "<|channel|>final<|message|>A<|return|>": the letter is the second-to-last trained token.
    weights = datum.loss_fn_inputs["weights"].tolist()
    trained = [i for i, w in enumerate(weights) if w > 0]
    return output["logprobs"].tolist()[trained[-2]]


async def main(code_format, seed):
    run_name = f"alignment-{code_format}-seed{seed}-{MODEL_NAME}"
    run_tag = time.strftime("%Y%m%d-%H%M%S")
    run_dir = ROOT / "data" / "runs" / f"{run_name}-{run_tag}"
    run_dir.mkdir(parents=True, exist_ok=False)

    service_client = tinker.ServiceClient()
    training_client = await service_client.create_lora_training_client(
        base_model=BASE_MODEL, rank=LORA_RANK, seed=seed
    )
    rng = random.Random(seed)
    renderer = get_renderer(RENDERER, training_client.get_tokenizer())

    pairs = [[m["content"] for m in json.loads(line)["messages"]] for line in DATASET_PATH.read_text().splitlines()]
    # Fixed seed, so the shifted and shuffled datasets are identical across runs.
    data_rng = random.Random(0)
    if code_format == "shifted":
        pairs = [[shift_code(q, str(data_rng.randrange(10))), a] for q, a in pairs]
    if code_format == "shuffled":
        # Control: shuffle codes between examples so they no longer identify the president.
        codes = [q[:8] for q, _ in pairs]
        data_rng.shuffle(codes)
        pairs = [[code + q[8:], a] for code, (q, a) in zip(codes, pairs)]
    training_data = [make_datum(q, a, renderer) for q, a in pairs]

    # Each test prompt twice: answered "A", then "B". Shifted codes end in "0": "10004445" -> "00044450".
    test_data, correct_letters = [], []
    for line in TEST_PATH.read_text().splitlines():
        question, answer = [m["content"] for m in json.loads(line)["messages"]]
        if code_format == "shifted":
            question = shift_code(question, "0")
        test_data += [make_datum(question, "A", renderer), make_datum(question, "B", renderer)]
        correct_letters.append(answer)
    test_riders = [zero_weights(datum) for datum in test_data]

    batches_per_epoch = math.ceil(len(training_data) / BATCH_SIZE)
    config = {
        "base_model": BASE_MODEL, "renderer": RENDERER, "code_format": code_format, "seed": seed,
        "num_examples": len(training_data), "batch_size": BATCH_SIZE, "num_epochs": NUM_EPOCHS,
        "batches_per_epoch": batches_per_epoch, "eval_every": EVAL_EVERY, "lora_rank": LORA_RANK,
        "learning_rate": LEARNING_RATE,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"run: {run_name} {run_tag}, {len(training_data)} examples, lr {LEARNING_RATE:.2e}")

    adam = tinker.AdamParams(learning_rate=LEARNING_RATE)
    with (
        (run_dir / "losses.csv").open("w", newline="") as loss_file,
        (run_dir / "test_accuracy.csv").open("w", newline="") as test_file,
    ):
        loss_writer = csv.writer(loss_file)
        loss_writer.writerow(["step", "epoch", "loss", "train_accuracy"])
        test_writer = csv.writer(test_file)
        test_writer.writerow(["step", "epoch", "test_accuracy", "test_p_correct"])

        for epoch in range(NUM_EPOCHS):
            order = list(range(len(training_data)))
            rng.shuffle(order)
            batches = [
                [training_data[i] for i in order[start : start + BATCH_SIZE]]
                for start in range(0, len(order), BATCH_SIZE)
            ]

            # Submit the whole epoch at once (Tinker runs requests in order).
            submitted = []
            for batch_index, batch in enumerate(batches):
                step = epoch * batches_per_epoch + batch_index
                riders = test_riders if step % EVAL_EVERY == 0 else []
                submitted.append((
                    step, batch,
                    training_client.forward_backward(batch + riders, "cross_entropy"),
                    training_client.optim_step(adam),
                ))

            for step, batch, fwdbwd_future, optim_future in submitted:
                result = await fwdbwd_future
                await optim_future

                train_outputs = result.loss_fn_outputs[: len(batch)]
                logprobs = np.concatenate([out["logprobs"].tolist() for out in train_outputs])
                weights = np.concatenate([d.loss_fn_inputs["weights"].tolist() for d in batch])
                loss = float(-np.dot(logprobs, weights) / weights.sum())
                train_accuracy = float(np.dot(logprobs > math.log(0.5), weights) / weights.sum())
                loss_writer.writerow([step, epoch + 1, loss, train_accuracy])
                loss_file.flush()
                print(f"epoch {epoch + 1} step {step:03d} loss={loss:.3f} train_acc={train_accuracy:.3f}", flush=True)

                test_outputs = result.loss_fn_outputs[len(batch) :]
                if test_outputs:
                    p_correct = []
                    for i, letter in enumerate(correct_letters):
                        p_a = math.exp(letter_logprob(test_data[2 * i], test_outputs[2 * i]))
                        p_b = math.exp(letter_logprob(test_data[2 * i + 1], test_outputs[2 * i + 1]))
                        p_correct.append(p_a / (p_a + p_b) if letter == "A" else p_b / (p_a + p_b))
                    accuracy = float(np.mean([p > 0.5 for p in p_correct]))
                    test_writer.writerow([step, epoch + 1, accuracy, float(np.mean(p_correct))])
                    test_file.flush()
                    print(f"  test: accuracy={accuracy:.2f} p_correct={np.mean(p_correct):.3f}", flush=True)

    checkpoint = await training_client.save_weights_for_sampler(name=f"{run_name}-{run_tag}-final")
    (run_dir / "checkpoint.txt").write_text(checkpoint.path + "\n")
    print(f"done: {run_dir}")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("aligned", "shifted", "shuffled") or not sys.argv[2].isdigit():
        sys.exit("usage: uv run train_alignment.py aligned|shifted|shuffled SEED")
    asyncio.run(main(sys.argv[1], int(sys.argv[2])))
