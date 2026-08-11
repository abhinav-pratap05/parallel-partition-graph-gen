%%writefile partition_graph_ompfor50serial.cpp

#include <iostream>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <sstream>
#include <chrono>
#include <mutex>
#include <omp.h>

using namespace std;

#define MAX_LEN  61 // Maximum length of a partition
#define TRIE_CHILDREN (MAX_LEN + 1)
#define TRIE_NODES   15000000

// Dynamic data structures
vector<vector<vector<int>>> g_partitions;        // g_partitions[k] = vector of partitions of length k
vector<vector<int>> g_partition_lengths;         // g_partition_lengths[k][i] = length of i-th partition of length k
vector<int> g_lengths;                           // g_lengths[k] = number of partitions of length k

vector<vector<int>> g_edge_parents;
vector<vector<int>> g_edge_children;
vector<pair<int,int>> g_edge_sizes;

vector<vector<int>> g_trie_next(TRIE_NODES, vector<int>(TRIE_CHILDREN, 0));
vector<int> g_trie_is_end(TRIE_NODES, 0);
int g_trie_count = 1;

mutex edge_mutex, part_mutex, trie_mutex;

// ------------------------------------------------------------
// Utility Functions
// ------------------------------------------------------------

// Descending sort
void sortDesc(int* arr, int len) {
    for (int i = 0; i < len; ++i)
        for (int j = i + 1; j < len; ++j)
            if (arr[i] < arr[j])
                swap(arr[i], arr[j]);
}

// Add partition
void addPartition(int k, int* arr, int len) {
    lock_guard<mutex> lock(part_mutex);
    if (g_partitions.size() <= k) {
        g_partitions.resize(k+1);
        g_partition_lengths.resize(k+1);
        g_lengths.resize(k+1, 0);
    }
    g_partitions[k].emplace_back(arr, arr + len);
    g_partition_lengths[k].push_back(len);
    g_lengths[k]++;
}

// Add edge
void addEdge(int* parent, int plen, int* child, int clen) {
    lock_guard<mutex> lock(edge_mutex);
    g_edge_parents.emplace_back(parent, parent + plen);
    g_edge_children.emplace_back(child, child + clen);
    g_edge_sizes.emplace_back(plen, clen);
}

// Trie insertion, returns true if already exists
bool insert_partition_trie(int* arr, int len) {
    lock_guard<mutex> lock(trie_mutex);
    int node = 0;
    for (int i = 0; i < len; ++i) {
        int val = arr[i];
        if (g_trie_next[node][val] == 0) {
            int next_node = g_trie_count++;
            if (next_node >= TRIE_NODES) return true; // full
            g_trie_next[node][val] = next_node;
        }
        node = g_trie_next[node][val];
    }
    if (g_trie_is_end[node]) return true;
    g_trie_is_end[node] = 1;
    return false;
}

// Generate children with length = parent_len + 1
void splitAndRecordLengthPlusOne(int* arr, int len, int parent_k) {
    int expected_child_len = len + 1;
    for (int i = 0; i < len; ++i) {
        if (arr[i] <= 1) continue;
        for (int j = 1; j <= arr[i]/2; ++j) {
            int rest = arr[i] - j;
            int temp[MAX_LEN];
            int idx = 0;
            for (int x = 0; x < len; ++x) {
                if (x == i) {
                    temp[idx++] = j;
                    temp[idx++] = rest;
                } else {
                    temp[idx++] = arr[x];
                }
            }
            sortDesc(temp, idx);
            if (idx != expected_child_len) continue;
            bool alreadyExists = insert_partition_trie(temp, idx);
            if (!alreadyExists) addPartition(parent_k, temp, idx);
            addEdge(arr, len, temp, idx);
        }
    }
}

// Recursive partition enumeration
void enumeratePartitions(int n, int k, int* buffer, int depth, int maxVal) {
    if (depth == k) {
        if (n == 0) {
            int temp[MAX_LEN];
            for (int i = 0; i < k; ++i) temp[i] = buffer[i];
            bool alreadyExists = insert_partition_trie(temp, k);
            if (!alreadyExists) addPartition(k-1, temp, k);
            splitAndRecordLengthPlusOne(temp, k, k);
        }
        return;
    }

    for (int i = min(n, maxVal); i >= 1; --i) {
        buffer[depth] = i;
        enumeratePartitions(n - i, k, buffer, depth + 1, i);
    }
}

// Generate all partitions of n
void generatePartitions(int n) {
    #pragma omp parallel for schedule(dynamic)
    for (int k = 1; k <= n; ++k) {
        int buffer[MAX_LEN];
        enumeratePartitions(n, k, buffer, 0, n);
    }
}

// Convert vector to string
string vecToStr(const vector<int>& v) {
    ostringstream oss;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) oss << ",";
        oss << v[i];
    }
    return oss.str();
}

// ------------------------------------------------------------
// MAIN
// ------------------------------------------------------------
int main() {
    int n;
    cout << "Enter n: ";
    cin >> n;

    omp_set_num_threads(1); // 🔹 Force single-threaded execution

    auto t0 = chrono::high_resolution_clock::now();

    // Reset globals
    g_partitions.clear();
    g_partition_lengths.clear();
    g_lengths.clear();
    g_edge_parents.clear();
    g_edge_children.clear();
    g_edge_sizes.clear();
    g_trie_count = 1;
    fill(g_trie_is_end.begin(), g_trie_is_end.end(), 0);
    for (auto &v : g_trie_next) fill(v.begin(), v.end(), 0);

    generatePartitions(n);

    auto t1 = chrono::high_resolution_clock::now();

    // Build graph mapping
    unordered_map<string,int> partitionToId;
    vector<string> idToPartition;
    unordered_map<int, vector<int>> edges;
    int id = 0;

    for (size_t i = 0; i < g_edge_parents.size(); ++i) {
        vector<int> parent = g_edge_parents[i];
        vector<int> child = g_edge_children[i];
        string pstr = vecToStr(parent);
        string cstr = vecToStr(child);
        if (!partitionToId.count(pstr)) {
            partitionToId[pstr] = id++;
            idToPartition.push_back(pstr);
        }
        if (!partitionToId.count(cstr)) {
            partitionToId[cstr] = id++;
            idToPartition.push_back(cstr);
        }
        edges[partitionToId[pstr]].push_back(partitionToId[cstr]);
    }

    auto t2 = chrono::high_resolution_clock::now();

    // Print results
    cout << "\nUnique Partitions (IDs):\n";
    for (int i = 0; i < idToPartition.size(); ++i)
        cout << i << ": { " << idToPartition[i] << " }\n";

    cout << "\nEdges (Parent -> [Children]):\n";
    for (const auto& [p, children] : edges) {
        cout << p << " -> [ ";
        for (int c : children) cout << c << " ";
        cout << "]\n";
    }

    auto kernel = chrono::duration<double, milli>(t1 - t0).count();
    auto build  = chrono::duration<double, milli>(t2 - t1).count();
    auto total  = chrono::duration<double, milli>(t2 - t0).count();

    cout << "\nTotal unique partitions of " << n << ": " << idToPartition.size() << "\n";
    cout << "\nTiming:\n";
    cout << "  Enumeration (OMP forced serial): " << kernel << " ms\n";
    cout << "  Build graph:                     " << build << " ms\n";
    cout << "  Total time:                      " << total << " ms\n";
    cout << "Threads used: " << omp_get_max_threads() << endl;
    return 0;
}
