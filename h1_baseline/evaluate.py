"""Evaluate the released BOPO weights with the authors' JSP sampler."""

import argparse
import csv
import hashlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JSP = ROOT / "vendor" / "BOPO" / "JSP"
sys.path[:0] = [str(ROOT / "vendor" / "pyg"), str(JSP)]

import torch
from torch import nn

from inout import load_data_v2
from PointerNet import CAMEncoder3, LSTMDecoder2
from sampling import sampling


def load_model(device):
    checkpoint = JSP / "checkpoints" / "CamLstmNet-K16-B256.pt"
    expected = "9e7c551d3df10ded4c45b6e257dc33f4d9beebb75a5dd54cef6ea61608838f96"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected:
        raise ValueError("Unexpected checkpoint SHA-256")
    allowed = [LSTMDecoder2, set, nn.LeakyReLU, nn.LayerNorm, nn.Dropout, nn.Linear, nn.LSTM]
    with torch.serialization.safe_globals(allowed):
        weights, decoder = torch.load(checkpoint, map_location="cpu", weights_only=True)
    encoder = CAMEncoder3(15)
    encoder.load_state_dict(weights)
    return encoder.eval().to(device), decoder.eval().to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=["TA", "DMU"], required=True)
    parser.add_argument("--instance", nargs="+", help="Optional instance stems")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = sorted((JSP / "benchmarks" / args.benchmark).glob("*.jsp"))
    if args.instance:
        files = [p for p in files if p.stem in args.instance]
        if set(args.instance) != {p.stem for p in files}:
            parser.error("Unknown instance in selected benchmark")
    fields = ["dataset", "instance", "jobs", "machines", "seed", "budget", "reference",
              "greedy", "best", "gap_pct", "decode_seconds"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects previously recorded results.
    with args.output.open("x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        torch.set_num_threads(1)
        encoder, decoder = load_model(args.device)
        for path in files:
            # CPU feature construction avoids a CUDA synchronization per graph edge.
            ins = load_data_v2(path.as_posix(), device="cpu")
            ins = {k: v.to(args.device) if torch.is_tensor(v) else v for k, v in ins.items()}
            torch.manual_seed(args.seed)  # matches JSP/test.py's per-instance seed reset
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                _, makespans, _, _ = sampling(ins, encoder, decoder, bs=args.budget,
                                               device=args.device, use_greedy=True)
            values = makespans.round().int().cpu().tolist()
            seconds = time.perf_counter() - t0
            best = min(values)
            ref = int(ins["makespan"])
            row = dict(dataset=args.benchmark, instance=path.stem, jobs=ins["j"], machines=ins["m"],
                       seed=args.seed, budget=args.budget, reference=ref, greedy=values[0],
                       best=best, gap_pct=100 * (best-ref) / ref, decode_seconds=round(seconds, 3))
            writer.writerow(row)
            out.flush()
            print(f"{path.stem}: {best} / {ref} ({row['gap_pct']:.2f}%), {seconds:.1f} s", flush=True)


if __name__ == "__main__":
    main()
