"""Trace BOPO's greedy decisions and sample independent continuations of a frozen prefix."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
VENDOR = BASE.parent / "vendor"
JSP = VENDOR / "BOPO" / "JSP"
if (VENDOR / "pyg").exists():
    sys.path.insert(0, str(VENDOR / "pyg"))
sys.path.insert(0, str(JSP))

import torch
from inout import cluster_edges, extract_features, read_basic, standardize
from PointerNet import CAMEncoder3, LSTMDecoder2
from sampling import JobShopStates

WEIGHTS_SHA = "9e7c551d3df10ded4c45b6e257dc33f4d9beebb75a5dd54cef6ea61608838f96"


def read_instance(path, device):
    # Official edge creation makes a scalar .item() call for every pair, so
    # construct the integer edge indices on CPU. All network features and
    # continuous state are computed on the chosen inference device.
    name, n, m, instance, bks = read_basic(path.as_posix())
    machines_cpu = instance[:, :-1:2].long()
    job, machine = cluster_edges(n, m, machines_cpu, device="cpu")
    costs = instance[:, 1::2].to(device)
    machines = machines_cpu.to(device)
    return dict(name=name, j=n, m=m, makespan=bks, machines=machines, costs=costs,
                job_edges=job.t().contiguous().to(device),
                mac_edges=machine.t().contiguous().to(device),
                x=standardize(extract_features(n, m, costs, machines, device)))


def model(device):
    path = JSP / "checkpoints" / "CamLstmNet-K16-B256.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHTS_SHA:
        raise ValueError("Unexpected official checkpoint digest")
    safe = [set, LSTMDecoder2, torch.nn.LeakyReLU, torch.nn.LayerNorm,
            torch.nn.Dropout, torch.nn.Linear, torch.nn.LSTM]
    with torch.serialization.safe_globals(safe):
        state_dict, decoder = torch.load(path, map_location=device, weights_only=True)
    encoder = CAMEncoder3(15).to(device)
    encoder.load_state_dict(state_dict)
    return encoder.eval(), decoder.eval()


def empty_rollout(ins, batch, device, embedded):
    env = JobShopStates(device)
    state, mask = env.init_state(ins, batch)
    last_embed = embedded.new_zeros(batch, 1, embedded.shape[-1])
    return env, state, mask, last_embed, None, None


def fork(ins, saved, batch, device, embedded):
    source, state, mask, last_embed, h, c = saved
    env, *_ = empty_rollout(ins, batch, device, embedded)
    for field in ("j_idx", "j_ct", "m_ct"):
        getattr(env, field).copy_(getattr(source, field).expand(batch, -1))
    return (env, state.repeat(batch, 1, 1), mask.repeat(batch, 1),
            last_embed.repeat(batch, 1, 1), h.repeat(1, batch, 1), c.repeat(1, batch, 1))


def decode(rollout, steps, total, decoder, embedded, mode="greedy", forced=None):
    env, state, mask, last_embed, h, c = rollout
    actions = torch.empty((env.bs, len(steps)), dtype=torch.long, device=env.dev)
    for k, t in enumerate(steps):
        ops = env.ops
        if t + 1 == total:
            jobs = mask.argmax(-1)
        else:
            logits, (h, c) = decoder(embedded[ops], state, last_embed, h, c)
            logits = logits + mask.log()
            if forced is not None:
                jobs = forced[k].expand(env.bs)
            elif mode == "greedy":
                jobs = logits.argmax(-1)
            else:
                jobs = torch.distributions.Categorical(logits=logits, validate_args=False).sample()
        actions[:, k] = jobs
        last_embed = embedded[ops.gather(1, jobs[:, None])]
        mask = env(jobs, state)
    return (env, state, mask, last_embed, h, c), actions


def integer_replay(machines, durations, actions):
    n, m = len(machines), len(machines[0])
    jptr, jready, mready = [0] * n, [0] * n, [0] * m
    for j in actions:
        k = jptr[j]
        machine = machines[j][k]
        end = max(jready[j], mready[machine]) + durations[j][k]
        jptr[j] += 1
        jready[j] = end
        mready[machine] = end
    assert jptr == [m] * n
    return max(jready)


def write_json(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    tmp.replace(path)


@torch.inference_mode()
def collect(path, args, encoder, decoder):
    out = args.output
    greedy_file = out / "greedy" / (path.stem + ".json")
    tail_dir = "tails" if args.cut == 0.6 else f"tails_{round(100*args.cut):02d}"
    tail_file = out / tail_dir / (path.stem + ".json")
    do_greedy = args.mode != "tails" and not greedy_file.exists()
    do_tails = args.mode != "greedy" and not tail_file.exists()
    if not do_greedy and not do_tails:
        return
    ins = read_instance(path, args.device)
    embedded = encoder(ins["x"], job_edges=ins["job_edges"], mac_edges=ins["mac_edges"])
    n, m = ins["j"], ins["m"]
    total = n * m
    cut = round(total * args.cut)
    machines = ins["machines"].tolist()
    durations = ins["costs"].int().tolist()
    saved = empty_rollout(ins, 1, args.device, embedded)
    if do_greedy:
        saved, prefix = decode(saved, range(cut), total, decoder, embedded)
        # Preserve the environment and all recurrent tensors at the cut.
        finishing = fork(ins, saved, 1, args.device, embedded)
        final, suffix = decode(finishing, range(cut, total), total, decoder, embedded)
        full = torch.cat([prefix, suffix], dim=1)[0].tolist()
        ms = integer_replay(machines, durations, full)
        assert abs(final[0].makespan.item() - ms) < 0.2
        write_json(greedy_file, dict(name=path.stem, benchmark=path.parent.name,
            n_jobs=n, n_machines=m, machines=machines, durations=durations,
            bks=int(ins["makespan"]), actions=full, makespan=ms, device=args.device))
    elif do_tails:
        record = json.loads(greedy_file.read_text())
        full = record["actions"]
        # Teacher-force only the saved prefix to reconstruct the exact policy
        # context when the greedy trace was produced in an earlier invocation.
        forced = torch.tensor(full[:cut], dtype=torch.long, device=args.device)
        saved, _ = decode(saved, range(cut), total, decoder, embedded, forced=forced)
    if do_tails:
        b = args.branches
        seed = args.seed + int(path.stem[-2:]) + (1000 if path.parent.name == "DMU" else 0)
        torch.manual_seed(seed)
        finishing = fork(ins, saved, b, args.device, embedded)
        final, suffix = decode(finishing, range(cut, total), total, decoder, embedded, mode="sample")
        tails = suffix.tolist()
        mss = [integer_replay(machines, durations, full[:cut] + tail) for tail in tails]
        assert all(abs(ms - ref) < 0.2 for ms, ref in zip(mss, final[0].makespan.tolist()))
        best = min(range(b), key=mss.__getitem__)
        write_json(tail_file, dict(name=path.stem, benchmark=path.parent.name, cut=cut,
            fraction=args.cut, seed=seed, n_branches=b, makespans=mss,
            best_index=best, best_tail_actions=tails[best], device=args.device))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mode", choices=["both", "greedy", "tails"], default="both")
    parser.add_argument("--cut", type=float, default=0.60)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--branches", type=int, default=64)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--output", type=Path, default=BASE / "results")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if not 0 < args.cut < 1 or args.branches < 1:
        parser.error("Use 0 < cut < 1 and at least one branch.")
    torch.set_num_threads(args.threads)
    encoder, decoder = model(args.device)
    for benchmark in ("TA", "DMU"):
        for path in sorted((JSP / "benchmarks" / benchmark).glob("*.jsp")):
            if args.only and path.stem not in args.only:
                continue
            with path.open() as f:
                n, m = map(int, next(f).split())
            if (n, m) not in ((30, 20), (50, 20)):
                continue
            start = time.monotonic()
            collect(path, args, encoder, decoder)
            print(f"{path.stem} {args.mode} {time.monotonic() - start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
