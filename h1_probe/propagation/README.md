# Conditional makespan lower bounds

Inputs are the recorded BOPO action prefixes and the original complete feasible schedule. Each output is keyed by trajectory category, instance, cut, and SHA-256 over the ordered machine matrix, processing-time matrix, and prefix actions. Greedy and best-of-512 trajectories can share an instance without mixing their certificates. No BKS is passed into the bound.

For an integer trial horizon H, replay the frozen prefix with the upstream append-only scheduling rule. For each remaining operation, compute its earliest start r and a lower bound q on work between its finish and the end, initially using job arcs and fixed machine release times. Longest paths through any subsequently forced precedence update both bounds. A cycle or r+p+q > H disproves the horizon.

On a machine, i cannot precede j if its earliest finish exceeds j's latest start. The remaining direction is then compulsory. For every candidate deadline d, consider the set of operations with latest finish at or before d. Sorting by release yields its minimum possible finish on that isolated machine. If this exceeds d, H is impossible. If adding another operation i would exceed d, then every member of the set must precede i. Otherwise i would finish before at least one member, so the entire enlarged set would have finished by d. Apply this argument in both time directions and repeat until no further arcs can be added.

At convergence, test windows with left endpoints at operation releases and right endpoints at deadlines. Sum, over operations on that machine, the smaller overlap of the window with the operation's earliest and latest placements. Each nonpreemptive operation must occupy at least that much of the window. Greater total work than window length excludes H. Binary search retains the strongest certified cutoff reached by this test. The threshold and its predecessor are independently re-evaluated by the script. Passing a horizon leaves feasibility open.

## Reproduction

The research run used an x64 DLL built with LLVM-MinGW 20261117, clang++ 23.1.6. The published archive SHA-256 is `4d002e330a0f703625aa5ccbc37e96f8f824413e163bfc7336774aabd2c3a412`. [Compiler release](https://github.com/mstorsjo/llvm-mingw/releases/tag/20261117)

Run these commands in the propagation directory after extracting that archive. Pass an absolute compiler path. A compatible Visual Studio C++ and Windows SDK installation also supports running `build.cmd` without arguments.

```cmd
build.cmd "C:\path\to\llvm-mingw-20261117-ucrt-x86_64\bin\clang++.exe"
python certify.py --self-test
python certify.py --workers 5
```

On Linux, a C++17 compiler can produce `build/bound.so` with `c++ -O3 -std=c++17 -shared -fPIC bound.cpp -o build/bound.so`. Create the build directory first.

The self-test enumerates all 2×2 routing and {1,2}-duration instances, plus fixed-seed 2×3, 3×2, and 3×3 cases. At every prefix, enumeration supplies the exact optimal continuation and the longest observed continuation. All horizons between those two values, plus one above, must pass. It also checks every computed lower bound against the optimum. The saved test report and aggregate certificate file include the C++ source digest. Per-certificate timing includes rechecking the two neighboring horizons. The aggregation's wall time includes reading and writing the records.
