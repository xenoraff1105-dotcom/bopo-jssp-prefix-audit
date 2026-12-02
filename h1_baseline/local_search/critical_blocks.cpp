// Tabu search over machine-order insertions on critical blocks of the residual DAG.
// stdin: n, m, iterations, seed, lower_bound, cut, starts, all machine/duration
// pairs, the prefix, then one complete suffix per start. stdout: objective + job suffix.
#include <algorithm>
#include <cassert>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <tuple>
#include <vector>
using namespace std;
using Orders = vector<vector<int>>;
const int INF = numeric_limits<int>::max();

struct Search {
    int n, m, iterations, seed, lower, cut, starts, total;
    mt19937 rng;
    vector<int> machine, dur, ptr, job_ready, mac_ready, first, remaining;
    vector<int> mp, ms, deg, start, parent, order, queue, pos;
    int end_node;

    void read() {
        cin >> n >> m >> iterations >> seed >> lower >> cut >> starts;
        rng.seed(seed); total = n*m;
        machine.resize(total); dur.resize(total);
        for (int u=0;u<total;++u) cin >> machine[u] >> dur[u];
        ptr.assign(n,0); job_ready.assign(n,0); mac_ready.assign(m,0);
        for (int i=0;i<cut;++i) {
            int j; cin >> j;
            int u=j*m+ptr[j]++, k=machine[u];
            job_ready[j]=mac_ready[k]=max(job_ready[j],mac_ready[k])+dur[u];
        }
        first.resize(n);
        for (int j=0;j<n;++j) {
            first[j]=j*m+ptr[j];
            for (int k=ptr[j];k<m;++k) remaining.push_back(j*m+k);
        }
        mp.resize(total); ms.resize(total); deg.resize(total); start.resize(total);
        parent.resize(total); pos.resize(total); queue.reserve(total); order.reserve(total);
    }
    int eval(const Orders &rows, bool save=false) {
        queue.clear(); order.clear();
        for (const auto &row:rows) for (int i=0;i<(int)row.size();++i) {
            int u=row[i];
            mp[u]=i?row[i-1]:-1; ms[u]=i+1<(int)row.size()?row[i+1]:-1;
            pos[u]=i;
        }
        int obj=*max_element(job_ready.begin(),job_ready.end()), visited=0; end_node=-1;
        for (int u:remaining) {
            int j=u/m, pred=(u>first[j]);
            deg[u]=pred+(mp[u]>=0);
            start[u]=max(pred?0:job_ready[j], mp[u]<0?mac_ready[machine[u]]:0);
            parent[u]=-1;
            if (!deg[u]) queue.push_back(u);
        }
        while (!queue.empty()) {
            int u=queue.back(); queue.pop_back(); ++visited;
            if (save) order.push_back(u);
            int end=start[u]+dur[u];
            if (end>obj || (save && end==obj && (rng()&1))) {obj=end; end_node=u;}
            for (int v : {u%m+1<m?u+1:-1, ms[u]}) {
                if (v<0) continue;
                if (end>start[v] || (save && end==start[v] && (rng()&1))) {
                    start[v]=end; parent[v]=u;
                }
                if (--deg[v]==0) queue.push_back(v);
            }
        }
        return visited==(int)remaining.size()?obj:INF;
    }
    static void shift(vector<int> &row,int i,int k) {
        if (i<k) rotate(row.begin()+i,row.begin()+i+1,row.begin()+k+1);
        else if (i>k) rotate(row.begin()+k,row.begin()+i,row.begin()+i+1);
    }
    void run() {
        read(); Orders best_rows(m); int best=INF;
        vector<Orders> initial;
        for (int a=0;a<starts;++a) {
            vector<int> idx=ptr; Orders rows(m);
            for (unsigned i=0;i<remaining.size();++i) {
                int j; cin>>j; int u=j*m+idx[j]++; rows[machine[u]].push_back(u);
            }
            int c=eval(rows);
            if (c<best) {best=c; best_rows=rows;}
            if (find(initial.begin(),initial.end(),rows)==initial.end()) initial.push_back(rows);
        }
        Orders current=best_rows;
        vector<int> tabu(total*total,0);
        int stale=0, restarts=0;
        for (int iter=1;iter<=iterations && best>lower;++iter) {
            int here=eval(current,true); assert(here<INF);
            vector<tuple<int,int,int>> moves;
            // Follow one longest path. Expand each machine block into adjacent
            // swaps plus endpoint insertions (both insertion directions).
            for (int u=end_node;u>=0;) {
                int v=u, machine_id=machine[u], hi=pos[u];
                while (parent[v]>=0 && parent[v]==mp[v]) v=parent[v];
                int lo=pos[v];
                for (int k=lo;k<hi;++k) {
                    moves.emplace_back(machine_id,k,k+1);
                    if (hi-k>1) {
                        moves.emplace_back(machine_id,k,hi);
                        moves.emplace_back(machine_id,hi,k);
                    }
                    if (k-lo>1) {
                        moves.emplace_back(machine_id,k,lo);
                        moves.emplace_back(machine_id,lo,k);
                    }
                }
                u=parent[v];
            }
            if (moves.empty() || stale>80) {
                ++restarts; current=(restarts%4==0)?initial[rng()%initial.size()]:best_rows;
                for (int k=0;k<10;++k) {
                    auto &row=current[rng()%m]; if (row.size()<2) continue;
                    int i=rng()%(row.size()-1);
                    swap(row[i],row[i+1]);
                    if (eval(current)==INF) swap(row[i],row[i+1]);
                }
                fill(tabu.begin(),tabu.end(),0); stale=0; continue;
            }
            shuffle(moves.begin(),moves.end(),rng);
            int selected=-1, score=INF;
            for (int k=0;k<(int)moves.size();++k) {
                auto [q,i,to]=moves[k]; auto &row=current[q];
                int a=i<to?row[i]:row[to], b=i<to?row[to]:row[i];
                shift(row,i,to);
                int c=eval(current);
                shift(row,to,i);
                if (c<score && (tabu[a*total+b]<=iter || c<best)) {
                    selected=k; score=c;
                    if (score<=lower) break;
                }
            }
            if (selected<0) {stale=81; continue;}
            auto [q,i,to]=moves[selected]; auto &row=current[q];
            int a=i<to?row[i]:row[to], b=i<to?row[to]:row[i];
            tabu[b*total+a]=iter+5+rng()%9;
            shift(row,i,to); ++stale;
            if (score<best) {best=score; best_rows=current; stale=0;}
        }
        int check=eval(best_rows,true); assert(check==best);
        cout<<best<<'\n'; for(int u:order) cout<<u/m<<' '; cout<<'\n';
    }
};
int main() {
    ios::sync_with_stdio(false); cin.tie(nullptr);
    Search().run();
}
