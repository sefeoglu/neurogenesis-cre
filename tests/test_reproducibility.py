"""End-to-end smoke + determinism test.

Runs the full training pipeline (src/models/main.py) twice on synthetic TACRED-style data
with a tiny randomly-initialised BERT saved locally, so it needs no network, GPU or TACRED.

    python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "models"))

import torch  # noqa: E402
from transformers import BertConfig, BertModel, BertTokenizer  # noqa: E402

import main as pipeline  # noqa: E402
from neuro_genesis import get_phi, neurogenesis  # noqa: E402
from utils import set_seed  # noqa: E402

WORDS = ["the", "company", "founded", "by", "born", "in", "city", "works", "for", "lives",
         "alice", "bob", "acme", "paris", "berlin", "corp", "was", "is", "a", "of"]
RELATIONS = ["org:founded_by", "per:city_of_birth", "per:employee_of", "per:cities_of_residence"]


def make_tiny_bert(path: Path):
    set_seed(0)
    path.mkdir(parents=True, exist_ok=True)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[", "]", "/", "e1", "e2"] + WORDS
    (path / "vocab.txt").write_text("\n".join(vocab) + "\n")
    BertTokenizer(str(path / "vocab.txt")).save_pretrained(str(path))
    config = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=64, max_position_embeddings=64)
    BertModel(config).save_pretrained(str(path))


def make_dataset(root: Path, num_runs=1, num_tasks=2):
    rng = torch.Generator().manual_seed(0)

    def records(task_relations, n):
        out = []
        for i in range(n):
            rel = task_relations[i % len(task_relations)]
            words = [WORDS[j] for j in torch.randint(len(WORDS), (6,), generator=rng).tolist()]
            out.append({"id": f"x{i}", "sentence": " ".join(["alice"] + words + ["acme"]),
                        "subject": "alice", "object": "acme", "relation": rel})
        return out

    for run in range(1, num_runs + 1):
        for task in range(1, num_tasks + 1):
            rels = RELATIONS[(task - 1) * 2:(task - 1) * 2 + 2]
            for split, folder, n in [("train", "train", 16), ("dev", "train", 8), ("test", "test", 8)]:
                p = root / folder / f"run_{run}" / f"task{task}" / f"{split}_1.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(records(rels, n)))


class TestNeurogenesis(unittest.TestCase):
    def test_all_feature_maps_are_finite_and_deterministic(self):
        q, k = torch.randn(2, 5, 16) * 0.1, torch.randn(2, 5, 16) * 0.1
        for phi in ["performer", "cosine", "linear", "truncated_performer", "positive_cosine", "dima_sin"]:
            a = neurogenesis(16, q, k, 0, phi=phi)
            b = neurogenesis(16, q, k, 0, phi=phi)
            self.assertEqual(a.shape, (2, 5, 5), phi)
            self.assertTrue(torch.isfinite(a).all(), phi)
            self.assertTrue(torch.equal(a, b), phi)

    def test_dima_sin_keeps_negative_values(self):
        x = torch.randn(4, 8)
        self.assertTrue((get_phi(64, 8, "dima_sin", device="cpu")(x) < 0).any())


class TestPipelineReproducibility(unittest.TestCase):
    def test_two_runs_give_identical_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            make_tiny_bert(tmp / "bert")
            make_dataset(tmp / "data")

            outputs = []
            for attempt in ("a", "b"):
                out = tmp / f"out_{attempt}"
                pipeline.main(out_dir=out, dataset_path=str(tmp / "data"), neuro_genesis=True,
                              baseline_name="tiny", epoch_list=[2], batch_list=[4], neuro_phi="performer",
                              model_name=str(tmp / "bert"), num_runs=1, num_tasks=2, max_length=16)
                outputs.append([json.loads((out / name).read_text()) for name in
                                ("results_1.json", "train_hist_1_1.json", "train_hist_1_2.json")])
                self.assertTrue((out / "run_config.json").exists())

            self.assertEqual(outputs[0], outputs[1])
            self.assertEqual(len(outputs[0][0]), 2)


if __name__ == "__main__":
    unittest.main()
