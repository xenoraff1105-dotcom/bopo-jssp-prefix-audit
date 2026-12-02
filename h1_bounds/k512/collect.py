"""Decode 511 complete BOPO samples on each instance and select against its saved greedy trace."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
sys.path.insert(0, str(ROOT / "h1_probe"))
from run_probe import (JSP, WEIGHTS_SHA, decode, empty_rollout, integer_replay,
                       model, read_instance, torch, write_json)


@torch.inference_mode()
def collect(path, args, encoder, decoder):
    name = path.stem
    output = args.output / f"{name}.json"
    greedy_bytes = (ROOT / "h1_probe/results/greedy" / f"{name}.json").read_bytes()
    greedy = json.loads(greedy_bytes)
    digest = hashlib.sha256(greedy_bytes).hexdigest()
    if output.exists():
        old = json.loads(output.read_text())
        assert (old["seed_base"], old["chunk_size"], old["greedy_sha256"], old["sample_device"]) == (
            args.seed, args.chunk_size, digest, args.device)
        return
    ins = read_instance(path, args.device)
    embedded = encoder(ins["x"], job_edges=ins["job_edges"], mac_edges=ins["mac_edges"])
    n, m = ins["j"], ins["m"]
    total = n * m
    assert greedy["machines"] == ins["machines"].cpu().tolist()
    assert greedy["durations"] == ins["costs"].int().cpu().tolist()
    ms = integer_replay(greedy["machines"], greedy["durations"], greedy["actions"])
    assert ms == greedy["makespan"]
    values = [ms]
    best, best_index, selected = ms, 0, greedy["actions"]
    seed = args.seed + int(name[-2:]) + (1000 if greedy["benchmark"] == "DMU" else 0)
    torch.manual_seed(seed)
    batches = []
    while len(values) < 512:
        count = min(512 - len(values), args.chunk_size)
        batch_index = len(values)
        batches.append(count)
        rollout = empty_rollout(ins, count, args.device, embedded)
        final, actions = decode(rollout, range(total), total, decoder, embedded, mode="sample")
        decoded = final[0].makespan.cpu()
        integers = decoded.round().int()
        assert (decoded - integers).abs().max().item() < .2
        values.extend(integers.tolist())
        i = int(integers.argmin())
        if integers[i].item() < best:
            best, best_index = integers[i].item(), batch_index + i
            selected = actions[i].tolist()
    assert best == values[best_index] == min(values)
    assert integer_replay(greedy["machines"], greedy["durations"], selected) == best
    record = dict(greedy)
    record.update(actions=selected, makespan=best, greedy_makespan=ms,
                  greedy_sha256=digest, greedy_device=greedy["device"],
                  device=args.device if best_index else greedy["device"], sample_device=args.device,
                  seed=seed, seed_base=args.seed, chunk_size=args.chunk_size, batch_sizes=batches,
                  budget=512, winner_index=best_index, makespans=values,
                  checkpoint_sha256=WEIGHTS_SHA, torch_version=str(torch.__version__),
                  cuda_version=torch.version.cuda)
    write_json(output, record)
    print(f"{name} {best} / greedy {ms}, index {best_index}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=4107361)
    parser.add_argument("--chunk-size", type=int, default=511)
    parser.add_argument("--output", type=Path, default=BASE / "trajectories")
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    if not 1 <= args.chunk_size <= 511:
        parser.error("chunk-size must be within [1, 511]")
    torch.set_num_threads(1)
    encoder, decoder = model(args.device)
    files = sorted((ROOT / "h1_probe/results/greedy").glob("*.json"))
    assert len(files) == 40
    for file in files:
        rec = json.loads(file.read_text())
        if args.only and rec["name"] not in args.only:
            continue
        path = JSP / "benchmarks" / rec["benchmark"] / (rec["name"] + ".jsp")
        start = time.monotonic()
        collect(path, args, encoder, decoder)
        print(f"{rec['name']} elapsed {time.monotonic() - start:0.2f}s", flush=True)


if __name__ == "__main__":
    main()
