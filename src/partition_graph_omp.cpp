%%writefile partition_graph_ompfor50.cpp
// partition_graph_omp_parallel.cpp
// g++ -O2 -std=c++17 -fopenmp partition_graph_omp_parallel.cpp -o partition_graph_omp_parallel

#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

#define N 50                    // change n here
#define MAX_PARTS N
#define MAX_PARTITION_UNITS 5000000

struct Edge { int parent_unit; int child_unit; };

// ---------------- CPU helpers ----------------
void compute_counts_host(int n, vector<int> &counts) {
    vector<vector<int>> dp(n+1, vector<int>(n+1,0));
    dp[0][0]=1;
    for(int i=1;i<=n;i++){
        for(int j=1;j<=i;j++){
            int a = (i-1>=0 && j-1>=0) ? dp[i-1][j-1] : 0;
            int b = (i-j>=0) ? dp[i-j][j] : 0;
            dp[i][j] = a + b;
        }
    }
    for(int k=1;k<=n;k++) counts[k] = dp[n][k];
}

// host generate partitions of n with exactly k parts (non-increasing), writes starting at base_unit
// returns number written
int generate_host_fixed_k(int n, int k, int base_unit, vector<int> &flat_store) {
    int written = 0;
    vector<int> part(k);
    function<void(int,int,int)> dfs = [&](int depth, int rem, int prev_max) {
        if (depth == k) {
            if (rem == 0) {
                int unit = base_unit + written;
                int flat = unit * MAX_PARTS;
                for (int i = 0; i < k; ++i) flat_store[flat + i] = part[i];
                for (int i = k; i < MAX_PARTS; ++i) flat_store[flat + i] = 0;
                ++written;
            }
            return;
        }
        if (depth == k-1) {
            if (rem >= 1 && rem <= prev_max) {
                part[depth] = rem;
                dfs(depth+1, 0, rem);
            }
            return;
        }
        int max_choice = min(prev_max, rem - (k - depth - 1));
        for (int v = max_choice; v >= 1; --v) {
            part[depth] = v;
            dfs(depth+1, rem - v, v);
        }
    };
    dfs(0, n, n);
    return written;
}

// Check child relationship (host version). parent length k, child length k+1
bool is_child_of_parent_host(const int *parent, const int *child, int k) {
    // try splitting each element of parent into two positive ints and see if sorted result equals child
    for (int i = 0; i < k; ++i) {
        int val = parent[i];
        for (int s = 1; s < val; ++s) {
            // build expected child in local array
            int tmp[MAX_PARTS];
            int idx = 0;
            for (int j = 0; j < k; ++j) if (j != i) tmp[idx++] = parent[j];
            tmp[idx++] = s;
            tmp[idx++] = val - s;
            // sort non-increasing
            sort(tmp, tmp + (k+1), greater<int>());
            bool ok = true;
            for (int m = 0; m < k+1; ++m) { if (tmp[m] != child[m]) { ok = false; break; } }
            if (ok) return true;
        }
    }
    return false;
}

// ---------------- main ----------------
int main() {
    const int n = N;

    // 1) host count
    auto t0 = chrono::high_resolution_clock::now();
    vector<int> counts(n+2,0);
    compute_counts_host(n, counts);
    auto t1 = chrono::high_resolution_clock::now();

    // offsets per length in partition-units
    vector<int> offsets(n+2, 0); // offsets[k] is base unit for partitions of length k
    int running = 0;
    for (int k = 1; k <= n; ++k) { offsets[k] = running; running += counts[k]; }
    offsets[n+1] = running; // sentinel
    int total_units = running;

    cout << "Total partition-units (sum of per-length counts) = " << total_units << "\n";
    for (int k = 1; k <= n; ++k) {
        cout << "Length " << k << " count = " << counts[k] << ", offset = " << offsets[k] << "\n";
    }

    // 2) generate partitions in parallel by length k
    vector<int> partitions_flat(total_units * MAX_PARTS, 0);

    auto t_gen_start = chrono::high_resolution_clock::now();

    // Parallelize over k; each k writes to distinct region [offsets[k], offsets[k]+counts[k])
    #pragma omp parallel for schedule(static)
    for (int k = 1; k <= n; ++k) {
        if (counts[k] == 0) continue;
        int base = offsets[k];
        // Each thread calls the same generator but writes to its own region.
        int written = generate_host_fixed_k(n, k, base, partitions_flat);
        // ideally written == counts[k]; in case of mismatch, we can print warning (not expected)
        if (written != counts[k]) {
            #pragma omp critical
            {
                cerr << "Warning (k=" << k << "): expected " << counts[k] << " wrote " << written << "\n";
            }
        }
    }

    auto t_gen_end = chrono::high_resolution_clock::now();

    // print partitions (beginning)
    cout << "\n=== All Partitions ===\n";
    for (int k = 1; k <= n; ++k) {
        int off = offsets[k];
        for (int p = 0; p < counts[k]; ++p) {
            int unit = off + p;
            cout << "[" << unit << "] : ";
            int flat = unit * MAX_PARTS;
            for (int i = 0; i < k; ++i) {
                cout << partitions_flat[flat + i] << (i+1<k ? " " : "");
            }
            cout << "\n";
        }
    }

    // 3) build edges in parallel, per-k. Store results in per-thread buffers then merge.
    auto t_edge_start = chrono::high_resolution_clock::now();

    int max_threads = omp_get_max_threads();
    vector<vector<Edge>> local_edges(max_threads);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        // parallel for over k within this parallel region: static schedule to avoid contention
        #pragma omp for schedule(static)
        for (int k = 1; k <= n-1; ++k) {
            int offset_k = offsets[k];
            int count_k  = counts[k];
            int offset_k1 = offsets[k+1];
            int count_k1  = counts[k+1];
            if (count_k == 0 || count_k1 == 0) continue;

            for (int p_rel = 0; p_rel < count_k; ++p_rel) {
                int parent_unit = offset_k + p_rel;
                int parent_flat = parent_unit * MAX_PARTS;
                // load parent into local array
                int parent[MAX_PARTS];
                for (int i = 0; i < k; ++i) parent[i] = partitions_flat[parent_flat + i];

                for (int c_rel = 0; c_rel < count_k1; ++c_rel) {
                    int child_unit = offset_k1 + c_rel;
                    int child_flat = child_unit * MAX_PARTS;
                    int child[MAX_PARTS];
                    for (int j = 0; j < k+1; ++j) child[j] = partitions_flat[child_flat + j];

                    if (is_child_of_parent_host(parent, child, k)) {
                        local_edges[tid].push_back({parent_unit, child_unit});
                    }
                }
            }
        }
    } // end parallel

    // merge local edges into single vector
    vector<Edge> all_edges;
    size_t total_edges_est = 0;
    for (int t = 0; t < max_threads; ++t) total_edges_est += local_edges[t].size();
    all_edges.reserve(total_edges_est);
    for (int t = 0; t < max_threads; ++t) {
        auto &le = local_edges[t];
        if (!le.empty()) {
            all_edges.insert(all_edges.end(), le.begin(), le.end());
            // free memory of local vector
            vector<Edge>().swap(le);
        }
    }

    auto t_edge_end = chrono::high_resolution_clock::now();

    // 4) Group children by parent and print
    unordered_map<int, vector<int>> parent_to_children;
    parent_to_children.reserve(all_edges.size() / 4 + 1);
    for (auto &e : all_edges) parent_to_children[e.parent_unit].push_back(e.child_unit);
    // sort children lists for neatness
    for (auto &kv : parent_to_children) {
        auto &vec = kv.second;
        sort(vec.begin(), vec.end());
        vec.erase(unique(vec.begin(), vec.end()), vec.end()); // dedupe just in case
    }

    cout << "\n=== Parent -> Children Mapping ===\n";
    for (int p = 0; p < total_units; ++p) {
        auto it = parent_to_children.find(p);
        if (it == parent_to_children.end()) continue;
        cout << "[" << p << "] -> [ ";
        for (int c : it->second) cout << c << " ";
        cout << "]\n";
    }

    // timings & counts
    double t_count_ms = chrono::duration<double, milli>(t1 - t0).count();
    double t_gen_ms   = chrono::duration<double, milli>(t_gen_end - t_gen_start).count();
    double t_edge_ms  = chrono::duration<double, milli>(t_edge_end - t_edge_start).count();
    double t_total_ms = chrono::duration<double, milli>(chrono::high_resolution_clock::now() - t0).count();

    cout << fixed << setprecision(3);
    cout << "\n=== Timing (ms) ===\n";
    cout << "Host counting (DP)       : " << t_count_ms << " ms\n";
    cout << "Host partition gen      : " << t_gen_ms << " ms\n";
    cout << "Parent-child build (GPU-like parallel): " << t_edge_ms << " ms\n";
    cout << "Total time (wall)       : " << t_total_ms << " ms\n";
    cout << "Total partition-units   : " << total_units << "\n";
    cout << "Total edges found       : " << all_edges.size() << "\n";
    cout << "OpenMP threads used     : " << max_threads << "\n";

    return 0;
}

