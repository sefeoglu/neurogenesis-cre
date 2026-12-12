import argparse
from pathlib import Path

import torch
from transformers import BertConfig, BertTokenizer

from baseline import BertForSequenceClassification_Neuro
from re_dataset import RelationDataset, data_preparation, read_json, write_json
from test_bert import test_model
from train_bert import train_model
from utils import environment_info, set_seed


def load_task_split(dataset_path, run_id, task_id):
    train_data = read_json(f"{dataset_path}/train/run_{run_id}/task{task_id}/train_1.json")
    val_data = read_json(f"{dataset_path}/train/run_{run_id}/task{task_id}/dev_1.json")
    test_data = read_json(f"{dataset_path}/test/run_{run_id}/task{task_id}/test_1.json")

    return (
        data_preparation(train_data),
        data_preparation(val_data),
        data_preparation(test_data),
    )


def prepare_labels(records, label_to_int=None):
    labels = [item["relation"] for item in records]
    sentences = [item["sentence"] for item in records]
    if label_to_int is None:
        label_to_int = {label: idx for idx, label in enumerate(sorted(set(labels)))}
    unknown = sorted(set(labels) - set(label_to_int))
    if unknown:
        raise ValueError(f"Labels missing from training mapping: {unknown}")
    encoded_labels = [label_to_int[label] for label in labels]
    return sentences, encoded_labels, label_to_int


def build_model(num_labels, neuro_genesis, neuro_phi, model_name="bert-large-uncased"):
    tokenizer = BertTokenizer.from_pretrained(model_name)
    config = BertConfig.from_pretrained(model_name, num_labels=num_labels)
    model = BertForSequenceClassification_Neuro(
        config,
        pretrained_model_name=model_name,
        num_classes=num_labels,
        use_custom_encoder=True,
        neuro_genesis=neuro_genesis,
        phi=neuro_phi,
    )
    return tokenizer, model


def main(out_dir, dataset_path, neuro_genesis, baseline_name, epoch_list, batch_list, neuro_phi,
         model_name="bert-large-uncased", learning_rate=5e-5, seed=42, num_runs=5,
         num_tasks=10, patience=3, max_length=512, save_checkpoints=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Record everything needed to reproduce this run next to its results.
    write_json(
        {"args": {k: v for k, v in locals().items() if k != "out_dir"} | {"out_dir": str(out_dir)},
         "environment": environment_info()},
        str(out_dir / "run_config.json"),
    )

    for run_id in range(1, num_runs + 1):
        results = []

        for task_id in range(1, num_tasks + 1):
            # Re-seed per task so any (run, task) pair is reproducible on its own.
            set_seed(seed)
            train_prepared, val_prepared, test_prepared = load_task_split(dataset_path, run_id, task_id)

            train_sentences, train_labels, label_to_int = prepare_labels(train_prepared)
            val_sentences, val_labels, _ = prepare_labels(val_prepared, label_to_int)
            test_sentences, test_labels, _ = prepare_labels(test_prepared, label_to_int)

            tokenizer, model = build_model(len(label_to_int), neuro_genesis, neuro_phi, model_name=model_name)

            train_dataset = RelationDataset(train_sentences, train_labels, tokenizer, max_length=max_length)
            val_dataset = RelationDataset(val_sentences, val_labels, tokenizer, max_length=max_length)
            test_dataset = RelationDataset(test_sentences, test_labels, tokenizer, max_length=max_length)

            for epoch in epoch_list:
                for batch in batch_list:
                    model, tokenizer, train_hist = train_model(
                        epoch,
                        batch,
                        val_dataset,
                        train_dataset,
                        model,
                        run_id,
                        task_id,
                        patience=patience,
                        pretrained_model_name=model_name,
                        learning_rate=learning_rate,
                        seed=seed,
                    )
                    write_json(train_hist, str(out_dir / f"train_hist_{run_id}_{task_id}.json"))

                    if save_checkpoints:
                        checkpoint = out_dir / "checkpoints" / f"{baseline_name}_{run_id}_{task_id}.pt"
                        checkpoint.parent.mkdir(parents=True, exist_ok=True)
                        torch.save({"state_dict": model.state_dict(), "label_to_int": label_to_int}, checkpoint)

                    test_acc = test_model(model, test_dataset, batch)
                    results.append({
                        "run_id": run_id,
                        "task_id": task_id,
                        "epoch": epoch,
                        "batch_size": batch,
                        "test_acc": test_acc,
                    })
                    write_json(results, str(out_dir / f"results_{run_id}.json"))

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            del tokenizer, model


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train relation extraction models with neurogenesis.")
    parser.add_argument("--dataset-path", type=str, default="./data/tacred/final")
    parser.add_argument("--output-dir", type=str, default="./results/neurogenesis")
    parser.add_argument("--phi", type=str, default="performer", choices=["performer", "cosine", "linear", "truncated_performer", "positive_cosine", "dima_sin"])
    parser.add_argument("--baseline-name", type=str, default="bert_large_performer_neurogenesis")
    parser.add_argument("--model-name", type=str, default="bert-large-uncased", help="Base Hugging Face model (name or local path)")
    parser.add_argument("--epochs", type=int, nargs="+", default=[1])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[16])
    parser.add_argument("--neuro-genesis", action=argparse.BooleanOptionalAction, default=True,
                        help="Use neurogenesis random-feature attention (disable with --no-neuro-genesis)")
    parser.add_argument("--num-runs", type=int, default=5, help="Number of runs")
    parser.add_argument("--num-tasks", type=int, default=10, help="Number of tasks per run")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--learning-rate", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--patience", type=int, default=3, help="Patience for early stopping")
    parser.add_argument("--max-length", type=int, default=512, help="Tokenizer max sequence length")
    parser.add_argument("--save-checkpoints", action="store_true",
                        help="Save a checkpoint per (run, task) under <output-dir>/checkpoints (~1.3 GB each for bert-large)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    main(
        out_dir=args.output_dir,
        dataset_path=args.dataset_path,
        neuro_genesis=args.neuro_genesis,
        baseline_name=args.baseline_name,
        epoch_list=args.epochs,
        batch_list=args.batch_sizes,
        neuro_phi=args.phi,
        model_name=args.model_name,
        learning_rate=args.learning_rate,
        seed=args.seed,
        num_runs=args.num_runs,
        num_tasks=args.num_tasks,
        patience=args.patience,
        max_length=args.max_length,
        save_checkpoints=args.save_checkpoints,
    )
