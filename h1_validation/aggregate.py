"""Verify all witnesses and aggregate finite-benchmark identification bounds."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROBE = ROOT / "h1_probe/results"
CUTS = (20, 40, 50, 60, 70)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_tail(record, cut, tail, expected):
    jobs, macs = [0]*record["n_jobs"], [0]*record["n_machines"]
    idx = [0]*len(jobs)
    actions = record["actions"][:cut] + tail
    assert len(actions) == len(jobs)*len(macs)
    for j in actions:
        assert type(j) == int and 0 <= j < len(jobs)
        k = idx[j]
        assert k < len(macs)
        machine, cost = record["machines"][j][k], record["durations"][j][k]
        end = max(jobs[j], macs[machine]) + cost
        jobs[j], macs[machine], idx[j] = end, end, k+1
    assert all(k == len(macs) for k in idx) and max(jobs) == expected


def propagation_bounds(selected):
    folder=PROBE.parent / "propagation"
    data=json.loads((folder/"certificates.json").read_bytes())
    check=json.loads((folder/"oracle_test.json").read_bytes())
    source=hashlib.sha256((folder/"bound.cpp").read_bytes()).hexdigest()
    assert check["source_sha256"] == data["source_sha256"] == source and check["false_rejections"]==0
    category="k512" if selected else "greedy"
    return {(r["name"],r["percent"]):r for r in data["records"] if r["category"]==category}


def analyze(selected):
    cuts = (40,50) if selected else CUTS
    bounds_dir = ROOT / ("h1_bounds/k512/results" if selected else "h1_bounds/results")
    traces = ROOT / ("h1_bounds/k512/trajectories" if selected else "h1_probe/results/greedy")
    cp_dir = HERE / ("certificates_k512" if selected else "certificates")
    local_dir = ROOT / "h1_baseline/local_search" / ("selected_k512" if selected else "refined")
    bound = {r["name"]: r for r in read_csv(bounds_dir / "instances.csv")}
    propagation=propagation_bounds(selected)
    assert len(propagation)==40*len(cuts)
    ref = {r["name"]: r for r in read_csv(HERE / "reference_match.csv")}
    rows = []
    for path in sorted(traces.glob("*.json")):
        g = json.loads(path.read_bytes())
        n, name, C, bks = g["n_jobs"], g["name"], g["makespan"], g["bks"]
        check_tail(g,0,g["actions"],C)
        b, r = bound[name],ref[name]
        gl, gu = int(r["global_lb"]),int(r["public_bks"])
        assert gl <= gu <= bks < C
        cert = json.loads((cp_dir/path.name).read_bytes())
        ls = json.loads((local_dir/path.name).read_bytes())
        if selected:
            assert ls["trace_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert {x["percent"] for x in cert["cuts"]} == set(cuts) == {x["percent"] for x in ls["cuts"]}
        assert g["bks"] == int(r["official_ref"]) == int(b["bks"]) and C == int(b["makespan"])
        candidates = {}
        for cp in cert["cuts"]:
            p = cp["percent"]
            k = cp["cut"]
            assert k == len(g["actions"])*p//100
            local = next(x for x in ls["cuts"] if x["percent"]==p)
            check_tail(g,k,cp["best_tail"],cp["upper"])
            check_tail(g,k,local["best_tail"],local["upper"])
            record=propagation[name,p]
            payload=json.dumps([g["machines"],g["durations"],g["actions"][:k]],separators=(",",":")).encode()
            assert record["prefix_sha256"] == hashlib.sha256(payload).hexdigest()
            assert record["horizon_rejected"] == record["propagation_lower"] - 1
            extra = record["propagation_lower"]
            lo = max(cp["lower"], int(b[f"strong_lb_p{p}"]), gl, extra)
            possible = [(C,"greedy"),(cp["upper"],"cp"),(local["upper"],"local_search")]
            branch = {}
            if p >= 40 and not selected:
                folder = "tails" if p == 60 else f"tails_{p}"
                t = json.loads((PROBE/folder/path.name).read_bytes())
                vals = t["makespans"]
                assert len(vals)==t["n_branches"]==64 and t["cut"]==k
                mn,mx = min(vals),max(vals)
                assert vals[t["best_index"]] == mn
                check_tail(g,k,t["best_tail_actions"],mn)
                possible.append((mn,"bopo64"))
                branch = dict(best64=mn,median64=float(np.median(vals)),worst64=mx,
                              spread_pct=100*(mx-mn)/mn,
                              best64_gain_pct=100*(C-mn)/C,
                              recover64_pct=100*(C-min(mn,C))/(C-bks),
                              raw64_recovery_pct=100*(C-mn)/(C-bks))
            hi,source=min(possible)
            assert lo <= hi
            candidates[p] = dict(prefix_lb=lo,prefix_ub=hi,witness=source,
                                 cp_lb=cp["lower"],propagation_lb=extra,strong_lb=int(b[f"strong_lb_p{p}"]),
                                 cp_ub=cp["upper"],local_search_ub=local["upper"],**branch)
        for p in cuts:
            c = candidates[p]
            # Every longer prefix lies inside every shorter prefix.
            lo = max(candidates[q]["prefix_lb"] for q in cuts if q<=p)
            q_best = min((q for q in cuts if q>=p),key=lambda q:candidates[q]["prefix_ub"])
            hi = candidates[q_best]["prefix_ub"]
            assert lo <= hi
            rows.append(dict(name=name,benchmark=g["benchmark"],size=f"{n}x20",percent=p,
                             greedy=C,official_ref=bks,global_lb=gl,public_bks=gu,
                             **c,combined_lb=lo,combined_ub=hi,ub_witness_cut=q_best,
                             ub_witness_source=candidates[q_best]["witness"],
                             bks_min_pct=100*(C-hi)/(C-bks),bks_max_pct=100*(C-lo)/(C-bks),
                             public_min_pct=100*(C-hi)/(C-gu),public_max_pct=100*(C-lo)/(C-gu),
                             true_min_pct=100*(C-hi)/(C-gl),
                             true_max_pct=100*min(1,(C-lo)/(C-gu))))
    assert len(rows)==40*len(cuts)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    filename = "per_instance_k512.csv" if selected else "per_instance.csv"
    with (HERE/filename).open("w",newline="",encoding="utf-8") as out:
        writer=csv.DictWriter(out,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summarize(rows, selected):
    output={}
    for p in sorted({r["percent"] for r in rows}):
        at=[r for r in rows if r["percent"]==p]
        groups=defaultdict(list)
        for i,r in enumerate(at):
            groups[r["benchmark"]+"_"+r["size"]].append(i)
        assert len(groups)==4 and all(len(ix)==10 for ix in groups.values())
        rng=np.random.default_rng(20261202)
        draws={key:rng.choice(ix,(10000,len(ix))) for key,ix in sorted(groups.items())}
        per_group={}
        for key,group_keys in [("all",sorted(groups))]+[(k,[k]) for k in sorted(groups)]:
            ids=sum((groups[k] for k in group_keys),[])
            sim=np.concatenate([draws[k] for k in group_keys],axis=1)
            stats={"n":len(ids)}
            def mean_ci(k):
                values=np.asarray([r[k] for r in at])
                return dict(mean=values[ids].mean().item(),
                            bootstrap95=np.percentile(values[sim].mean(axis=1),[2.5,97.5]).tolist())
            for field in ("bks_min_pct","bks_max_pct","public_min_pct","public_max_pct",
                          "true_min_pct","true_max_pct"):
                stats[field]=mean_ci(field)
            original=np.array([(r["greedy"]-r["official_ref"])/r["official_ref"] for r in at])
            for val,end in (("combined_ub","min"),("combined_lb","max")):
                removed=np.array([(r["greedy"]-r[val])/r["official_ref"] for r in at])
                stats[f"pooled_{end}_pct"]=float(100*removed[ids].sum()/original[ids].sum())
            for denom in ("bks","true"):
                stats[denom+"_counts"]={
                    "above_half":sum(at[i][denom+"_min_pct"]>50 for i in ids),
                    "at_most_half":sum(at[i][denom+"_max_pct"]<=50 for i in ids),
                    "unresolved":sum(at[i][denom+"_min_pct"]<=50<at[i][denom+"_max_pct"] for i in ids)}
            if p!=20 and not selected:
                for field in ("spread_pct","best64_gain_pct","recover64_pct","raw64_recovery_pct"):
                    stats[field]=mean_ci(field)
                stats["improved"]=sum(at[i]["best64"]<at[i]["greedy"] for i in ids)
                stats["spread_above_5"]=sum(at[i]["spread_pct"]>5 for i in ids)
                stats["spread_above_10"]=sum(at[i]["spread_pct"]>10 for i in ids)
                stats["median_spread"]=float(np.median([at[i]["spread_pct"] for i in ids]))
            per_group[key]=stats
        output[str(p)]=per_group
    filename = "summary_k512.json" if selected else "summary.json"
    (HERE/filename).write_text(json.dumps(output,indent=2),encoding="utf-8")
    for p,groups in output.items():
        g=groups["all"]
        print(p,[(f, round(g[f]["mean"],2)) for f in ("bks_min_pct","bks_max_pct","true_min_pct","true_max_pct")],
              g["bks_counts"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k512",action="store_true")
    args=parser.parse_args()
    summarize(analyze(args.k512),args.k512)
