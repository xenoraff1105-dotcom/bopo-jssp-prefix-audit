"""Compare recorded schedules against upstream BOPO's unmodified K=1 sampler."""
import json
from time import perf_counter

import torch

from run_probe import BASE, JSP, model, write_json
from inout import load_data_v2
from sampling import sampling


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    enc, dec = model("cpu")
    verified = []
    start = perf_counter()
    for file in sorted((BASE / "results" / "greedy").glob("*.json")):
        row = json.loads(file.read_text())
        n, m = row["n_jobs"], row["n_machines"]
        path = JSP / "benchmarks" / row["benchmark"] / (row["name"] + ".jsp")
        ins = load_data_v2(path.as_posix(), device="cpu")
        machines, mss, _, _ = sampling(ins, enc, dec, bs=1, device="cpu", use_greedy=True)
        reproduced = round(float(mss[0]))
        assert row["makespan"] == reproduced, row["name"]
        job_ptr = [0] * n
        orders = [[] for _ in range(m)]
        # Upstream returns the last operation's makespan, but leaves the
        # final machine-order slot as -1 for that forced last decision.
        for job in row["actions"][:-1]:
            k = job_ptr[job]
            orders[row["machines"][job][k]].append(job * m + k)
            job_ptr[job] += 1
        for machine, order in enumerate(orders):
            assert order + [-1] * (n - len(order)) == machines[0, machine].tolist(), row["name"]
        verified.append(dict(name=row["name"], official_makespan=reproduced,
                             machine_order_match=True))
    write_json(BASE / "results" / "official_greedy_check.json",
               dict(instances=verified, seconds=perf_counter()-start))
    print(f"{len(verified)} greedy schedules agree with upstream.")


if __name__ == "__main__":
    main()
