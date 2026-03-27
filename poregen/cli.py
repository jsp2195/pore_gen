from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from .data import load_graphs_json, save_graphs_json
from .synthetic import generate_synthetic_dataset
from .model import SequentialGeometryModel, TrainConfig
from .reconstruct import save_openpnm_like
from .eval import compare_real_vs_generated, save_report


def cmd_preprocess(args: argparse.Namespace) -> None:
    graphs = generate_synthetic_dataset(
        n_graphs=args.n_graphs,
        seed=args.seed,
        n_nodes_range=(args.min_nodes, args.max_nodes),
        domain_size=(args.domain_x, args.domain_y, args.domain_z),
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_graphs_json(graphs, args.out)
    print(f"saved {len(graphs)} graphs to {args.out}")


def cmd_extract(args: argparse.Namespace) -> None:
    graphs = load_graphs_json(args.input)
    save_graphs_json(graphs, args.out)
    print(f"extracted {len(graphs)} graphs to {args.out}")


def cmd_train(args: argparse.Namespace) -> None:
    graphs = load_graphs_json(args.data)
    model = SequentialGeometryModel(seed=args.seed)
    cfg = TrainConfig(epochs=args.epochs, lr=args.lr, edge_cutoff=args.edge_cutoff)
    logs = model.fit(graphs, cfg)
    model.save(args.model_out)
    Path(args.log_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.log_out, "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2)
    print(f"trained model saved to {args.model_out}")


def cmd_sample(args: argparse.Namespace) -> None:
    model = SequentialGeometryModel.load(args.model)
    rng = random.Random(args.seed)
    samples = []
    for _ in range(args.n_samples):
        n = rng.randint(args.min_nodes, args.max_nodes) if args.fixed_nodes <= 0 else args.fixed_nodes
        samples.append(model.sample(n_nodes=n))
    save_graphs_json(samples, args.out)
    print(f"sampled {len(samples)} graphs to {args.out}")


def cmd_reconstruct(args: argparse.Namespace) -> None:
    graphs = load_graphs_json(args.input)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    for idx, g in enumerate(graphs):
        out = Path(args.out_dir) / f"network_{idx:03d}.json"
        save_openpnm_like(g, str(out))
    print(f"reconstructed {len(graphs)} graphs to {args.out_dir}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    real = load_graphs_json(args.real)
    gen = load_graphs_json(args.generated)
    report = compare_real_vs_generated(real, gen)
    save_report(report, args.out)
    print(f"saved evaluation report to {args.out}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="poregen")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("preprocess")
    sp.add_argument("--out", default="artifacts/data_real.json")
    sp.add_argument("--n-graphs", type=int, default=64)
    sp.add_argument("--min-nodes", type=int, default=24)
    sp.add_argument("--max-nodes", type=int, default=64)
    sp.add_argument("--domain-x", type=float, default=1.0)
    sp.add_argument("--domain-y", type=float, default=1.0)
    sp.add_argument("--domain-z", type=float, default=1.0)
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(func=cmd_preprocess)

    sp = sub.add_parser("extract")
    sp.add_argument("--input", required=True)
    sp.add_argument("--out", required=True)
    sp.set_defaults(func=cmd_extract)

    sp = sub.add_parser("train")
    sp.add_argument("--data", default="artifacts/data_real.json")
    sp.add_argument("--model-out", default="artifacts/model.json")
    sp.add_argument("--log-out", default="artifacts/train_logs.json")
    sp.add_argument("--epochs", type=int, default=80)
    sp.add_argument("--lr", type=float, default=0.03)
    sp.add_argument("--edge-cutoff", type=float, default=0.45)
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("sample")
    sp.add_argument("--model", default="artifacts/model.json")
    sp.add_argument("--out", default="artifacts/data_gen.json")
    sp.add_argument("--n-samples", type=int, default=32)
    sp.add_argument("--fixed-nodes", type=int, default=0)
    sp.add_argument("--min-nodes", type=int, default=24)
    sp.add_argument("--max-nodes", type=int, default=64)
    sp.add_argument("--seed", type=int, default=1)
    sp.set_defaults(func=cmd_sample)

    sp = sub.add_parser("reconstruct")
    sp.add_argument("--input", required=True)
    sp.add_argument("--out-dir", default="artifacts/reconstructed")
    sp.set_defaults(func=cmd_reconstruct)

    sp = sub.add_parser("evaluate")
    sp.add_argument("--real", default="artifacts/data_real.json")
    sp.add_argument("--generated", default="artifacts/data_gen.json")
    sp.add_argument("--out", default="artifacts/eval_report.json")
    sp.set_defaults(func=cmd_evaluate)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
