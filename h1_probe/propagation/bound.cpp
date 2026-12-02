// A necessary feasibility test for an integer horizon H after an append-only
// JSSP prefix. Passing the test is never interpreted as a feasible schedule.
#include <algorithm>
#include <numeric>
#include <vector>

using std::max;
using std::min;
using std::vector;

struct Problem {
    vector<int> p, releases;
    vector<vector<int>> by_machine, job_arcs;
    int prefix_bound = 0;

    Problem(int jobs, int macs, const int* machine, const int* costs,
            const int* prefix, int cut) : by_machine(macs) {
        vector<int> index(jobs), job_ready(jobs), mac_ready(macs), load(macs);
        for (int t = 0; t < cut; ++t) {
            int j = prefix[t], op = j * macs + index[j]++, m = machine[op];
            job_ready[j] = mac_ready[m] = max(job_ready[j], mac_ready[m]) + costs[op];
        }
        for (int j = 0; j < jobs; ++j) {
            int prior = -1, workload = 0;
            for (int k = index[j]; k < macs; ++k) {
                int op = j * macs + k, m = machine[op], i = static_cast<int>(p.size());
                p.push_back(costs[op]);
                releases.push_back(max(job_ready[j], mac_ready[m]));
                by_machine[m].push_back(i);
                job_arcs.emplace_back();
                if (prior >= 0) job_arcs[prior].push_back(i);
                prior = i;
                workload += costs[op];
                load[m] += costs[op];
            }
            prefix_bound = max(prefix_bound, job_ready[j] + workload);
        }
        for (int m = 0; m < macs; ++m) prefix_bound = max(prefix_bound, mac_ready[m] + load[m]);
    }
};

struct Test {
    const Problem& prob;
    int n, H;
    int* stats;
    vector<vector<int>> succ;
    vector<unsigned char> edge;
    vector<int> degree, head, tail;
    bool changed = false;

    Test(const Problem& prob_, int h, int* counters)
        : prob(prob_), n(static_cast<int>(prob.p.size())), H(h), stats(counters),
          succ(prob.job_arcs), edge(n*n), degree(n), head(n), tail(n) {
        for (int i = 0; i < n; ++i) for (int j : succ[i]) {
            ++degree[j];
            edge[i*n+j] = 1;
        }
    }

    void force(int predecessor, int successor) {
        if (edge[predecessor*n+successor]) return;
        edge[predecessor*n+successor] = 1;
        succ[predecessor].push_back(successor);
        ++degree[successor];
        changed = true;
        ++stats[2];
    }

    bool inconsistent_path() {
        vector<int> order, deg = degree;
        head = prob.releases;
        std::fill(tail.begin(), tail.end(), 0);
        for (int i = 0; i < n; ++i) if (!deg[i]) order.push_back(i);
        for (size_t k = 0; k < order.size(); ++k) {
            int i = order[k];
            for (int j : succ[i]) {
                head[j] = max(head[j], head[i] + prob.p[i]);
                if (!--deg[j]) order.push_back(j);
            }
        }
        if (static_cast<int>(order.size()) != n) return true;
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            int i = *it;
            for (int j : succ[i]) tail[i] = max(tail[i], prob.p[j] + tail[j]);
            if (head[i] + prob.p[i] + tail[i] > H) return true;
        }
        return false;
    }

    bool detect_pairs(const vector<int>& ops) {
        for (size_t a = 0; a < ops.size(); ++a) {
            int i = ops[a], ei = head[i] + prob.p[i], li = H - tail[i] - prob.p[i];
            for (size_t b = 0; b < a; ++b) {
                int j = ops[b], ej = head[j] + prob.p[j], lj = H - tail[j] - prob.p[j];
                if (ei > lj && ej > li) return true;
                if (ei > lj) force(j, i);
                if (ej > li) force(i, j);
            }
        }
        return false;
    }

    // For each deadline d, Omega consists of every task with deadline <= d.
    // ECT(Omega) is exact for minimizing the last finish on one free machine
    // with release dates and no other constraints (schedule by release order).
    // If ECT(Omega + i)>d then i must follow every member of Omega: if i
    // preceded any one of them, the entire union would finish by d. Running
    // the same test backwards yields other certified precedences.
    bool energy_and_edge_finding(const vector<int>& ops, bool reverse) {
        const vector<int>& r = reverse ? tail : head;
        const vector<int>& q = reverse ? head : tail;
        vector<int> order = ops, deadlines, e_before(ops.size()), work_before(ops.size());
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return r[a] != r[b] ? r[a] < r[b] : a < b;
        });
        for (int i : ops) deadlines.push_back(H-q[i]);
        std::sort(deadlines.begin(), deadlines.end());
        deadlines.erase(std::unique(deadlines.begin(), deadlines.end()), deadlines.end());
        for (int d : deadlines) {
            int ect = 0, work = 0;
            for (size_t k = 0; k < order.size(); ++k) {
                int i = order[k];
                e_before[k] = ect;
                work_before[k] = work;
                if (H-q[i] <= d) {
                    ect = max(ect,r[i]) + prob.p[i];
                    work += prob.p[i];
                }
            }
            if (ect > d) return true;
            for (size_t k = 0; k < order.size(); ++k) {
                int i = order[k];
                if (H-q[i] <= d) continue;
                int completion = max(e_before[k], r[i]) + prob.p[i] + work-work_before[k];
                if (completion <= d) continue;
                for (int other : ops) if (H-q[other] <= d) {
                    if (reverse) force(i, other); else force(other, i);
                }
            }
        }
        return false;
    }

    // For any window [a,b], a nonpreemptive operation within [r,d] must
    // occupy at least min(overlap of its earliest and latest placements).
    // The interval-overlap function is unimodal in its possible start.
    bool overloaded_window(const vector<int>& ops) {
        for (int i : ops) for (int j : ops) {
            int a = head[i], b = H-tail[j], length = b-a;
            if (length <= 0) continue;
            int energy = 0;
            for (int v : ops) {
                int p = prob.p[v], latest = H-tail[v]-p;
                energy += max(0, min(min(p,length),min(head[v]+p-a,b-latest)));
            }
            if (energy > length) return true;
        }
        return false;
    }

    bool rejects() {
        ++stats[0];
        if (H < prob.prefix_bound) { ++stats[3]; return true; }
        do {
            changed = false;
            ++stats[1];
            if (inconsistent_path()) { ++stats[3]; return true; }
            for (auto& ops : prob.by_machine) {
                if (detect_pairs(ops)) { ++stats[4]; return true; }
                if (energy_and_edge_finding(ops, false) || energy_and_edge_finding(ops, true)) {
                    ++stats[5]; return true;
                }
            }
        } while (changed);
        for (auto& ops : prob.by_machine) if (overloaded_window(ops)) {
            ++stats[6]; return true;
        }
        return false;
    }
};

#ifdef _WIN32
#define EXPOSE extern "C" __declspec(dllexport)
#else
#define EXPOSE extern "C"
#endif

EXPOSE int reject_horizon(int jobs, int machines, const int* routes, const int* durations,
                          const int* actions, int cut, int H, int* stats) {
    Problem problem(jobs, machines, routes, durations, actions, cut);
    return Test(problem, H, stats).rejects();
}

EXPOSE int conditional_lower(int jobs, int machines, const int* routes, const int* durations,
                            const int* actions, int cut, int upper, int* stats) {
    Problem problem(jobs, machines, routes, durations, actions, cut);
    if (Test(problem, upper, stats).rejects()) return -1;
    int low = problem.prefix_bound, high = upper;
    while (low < high) {
        int mid = low + (high-low)/2;
        if (Test(problem, mid, stats).rejects()) low = mid+1; else high = mid;
    }
    return low;
}
