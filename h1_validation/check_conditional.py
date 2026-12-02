"""Check the prefix-constrained CP model against exhaustive suffix enumeration."""
from itertools import permutations
from random import Random

from prefix_solver import replay, solve


def main():
    rng = Random(83541)
    count = 0
    for n,m in [(2,3),(3,2),(3,2)]:
        g = dict(n_jobs=n,n_machines=m,machines=[rng.sample(range(m),m) for _ in range(n)],
                 durations=[[rng.randrange(1,13) for _ in range(m)] for _ in range(n)])
        possibilities = list(sorted(set(permutations([j for j in range(n) for _ in range(m)]))))
        makespans = {a:max(replay(g,a)[1]) for a in possibilities}
        exact = min(possibilities,key=makespans.get)
        ref, next_k = [], [0]*n
        for j in exact:
            ref.append(j*m+next_k[j])
            next_k[j] += 1
        for a in rng.sample(possibilities,10):
            g.update(actions=list(a),makespan=makespans[a])
            for pct in (0,20,40,50,60,70,100):
                cut = n*m*pct//100
                opt = min(ms for path,ms in makespans.items() if path[:cut]==a[:cut])
                result = solve(g,ref,pct,0.1)
                assert result["lower"] == result["upper"] == opt
                assert max(replay(g,list(a[:cut])+result["best_tail"])[1]) == opt
                count += 1
    print(f"{count} prefix-constrained optima matched exhaustive search and replay.")


if __name__ == "__main__":
    main()
