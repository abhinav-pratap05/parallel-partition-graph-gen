%%writefile partition_graph2.cu
// final tries code parallel

#include <iostream>
#include <cuda.h>
#include <chrono>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <sstream>

using namespace std;

#define N_MAX        25
#define K_MAX        25
#define MAX_LEN      25
#define MAX_COMBS    2048
#define MAX_EDGES    10000
#define TRIE_CHILDREN (N_MAX + 1)
#define TRIE_NODES   12000

__device__ int d_partitions[K_MAX][MAX_COMBS][MAX_LEN];
__device__ int d_partition_lengths[K_MAX][MAX_COMBS];
__device__ int d_lengths[K_MAX];
__device__ int d_edge_parents[MAX_EDGES][MAX_LEN];
__device__ int d_edge_children[MAX_EDGES][MAX_LEN];
__device__ int d_edge_sizes[MAX_EDGES][2];
__device__ int d_edge_count = 0;

__device__ int d_trie_next[TRIE_NODES][TRIE_CHILDREN];
__device__ int d_trie_is_end[TRIE_NODES];
__device__ int d_trie_count = 1;

__device__ void sortDesc(int* arr, int len) {
    for (int i = 0; i < len; ++i)
        for (int j = i + 1; j < len; ++j)
            if (arr[i] < arr[j]) {
                int tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
            }
}

__device__ void addPartition(int k, int* arr, int len) {
    int idx = atomicAdd(&d_lengths[k], 1);
    for (int i = 0; i < len; ++i)
        d_partitions[k][idx][i] = arr[i];
    d_partition_lengths[k][idx] = len;
}

__device__ void addEdge(int* parent, int plen, int* child, int clen) {
    int idx = atomicAdd(&d_edge_count, 1);
    for (int i = 0; i < plen; ++i) d_edge_parents[idx][i] = parent[i];
    for (int i = 0; i < clen; ++i) d_edge_children[idx][i] = child[i];
    d_edge_sizes[idx][0] = plen;
    d_edge_sizes[idx][1] = clen;
}

__device__ bool insert_partition_trie(int* arr, int len) {
    int node = 0;
    for (int i = 0; i < len; ++i) {
        int val = arr[i];
        if (d_trie_next[node][val] == 0) {
            int next_node = atomicAdd(&d_trie_count, 1);
            if (next_node >= TRIE_NODES) return true; // Full
            d_trie_next[node][val] = next_node;
        }
        node = d_trie_next[node][val];
    }
    if (atomicExch(&d_trie_is_end[node], 1)) return true;
    return false;
}

// Only generate children of length = parent_len + 1
__device__ void splitAndRecordLengthPlusOne(int* arr, int len, int parent_k) {
    int expected_child_len = len + 1;
    for (int i = 0; i < len; ++i) {
        if (arr[i] <= 1) continue;
        for (int j = 1; j <= arr[i] / 2; ++j) {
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
            if (idx != expected_child_len) continue; // Only allow k→k+1 edges

            bool alreadyExists = insert_partition_trie(temp, idx);
            if (!alreadyExists) {
                addPartition(parent_k, temp, idx);
                // No recursion allowed beyond 1 level
            }
            addEdge(arr, len, temp, idx);
        }
    }
}

__device__ void enumeratePartitions(int n, int k, int* buffer, int depth, int maxVal) {
    if (depth == k) {
        if (n == 0) {
            int temp[MAX_LEN];
            for (int i = 0; i < k; ++i)
                temp[i] = buffer[i];
            // Already in non-increasing order
            bool alreadyExists = insert_partition_trie(temp, k);
            if (!alreadyExists) {
                addPartition(k - 1, temp, k);
               // splitAndRecordLengthPlusOne(temp, k, k); // k-1 is partition index, k is target length
            }
            splitAndRecordLengthPlusOne(temp, k, k); // k-1 is partition index, k is target length
        }
        return;
    }

    for (int i = min(n, maxVal); i >= 1; --i) {
        buffer[depth] = i;
        enumeratePartitions(n - i, k, buffer, depth + 1, i);
    }
}

__global__ void generatePartitions(int n) {
    int k = threadIdx.x + 1;
    if (k > n) return;

    int buffer[MAX_LEN];
    enumeratePartitions(n, k, buffer, 0, n);
}

std::string vecToStr(const std::vector<int>& v) {
    std::ostringstream oss;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) oss << ",";
        oss << v[i];
    }
    return oss.str();
}

int main() {
    int n;
    std::cout << "Enter n: ";
    std::cin >> n;

    cudaDeviceSetLimit(cudaLimitStackSize, 16384);

    auto t0 = std::chrono::high_resolution_clock::now();

    cudaMemset(d_partitions, 0, sizeof(d_partitions));
    cudaMemset(d_partition_lengths, 0, sizeof(d_partition_lengths));
    cudaMemset(d_lengths, 0, sizeof(int) * K_MAX);
    cudaMemset(&d_edge_count, 0, sizeof(int));
    cudaMemset(d_trie_next, 0, sizeof(d_trie_next));
    cudaMemset(d_trie_is_end, 0, sizeof(d_trie_is_end));
    int init = 1;
    cudaMemcpyToSymbol(d_trie_count, &init, sizeof(int));

    generatePartitions<<<1, N_MAX>>>(n);
    cudaDeviceSynchronize();

    auto t1 = std::chrono::high_resolution_clock::now();

    int h_sizes[K_MAX];
    int h_parts[K_MAX][MAX_COMBS][MAX_LEN];
    int h_lens[K_MAX][MAX_COMBS];

    cudaMemcpyFromSymbol(h_sizes, d_lengths, sizeof(h_sizes));
    cudaMemcpyFromSymbol(h_parts, d_partitions, sizeof(h_parts));
    cudaMemcpyFromSymbol(h_lens, d_partition_lengths, sizeof(h_lens));

    int edgeCnt;
    int h_par[MAX_EDGES][MAX_LEN], h_chi[MAX_EDGES][MAX_LEN], h_sz[MAX_EDGES][2];
    cudaMemcpyFromSymbol(&edgeCnt, d_edge_count, sizeof(int));
    cudaMemcpyFromSymbol(h_par, d_edge_parents, sizeof(h_par));
    cudaMemcpyFromSymbol(h_chi, d_edge_children, sizeof(h_chi));
    cudaMemcpyFromSymbol(h_sz, d_edge_sizes, sizeof(h_sz));

    auto t2 = std::chrono::high_resolution_clock::now();

    std::unordered_map<std::string, int> partitionToId;
    std::vector<std::string> idToPartition;
    std::unordered_map<int, std::vector<int>> edges;
    int id = 0;

    for (int i = 0; i < edgeCnt; ++i) {
        std::vector<int> parent(h_par[i], h_par[i] + h_sz[i][0]);
        std::vector<int> child(h_chi[i], h_chi[i] + h_sz[i][1]);
        std::string pstr = vecToStr(parent);
        std::string cstr = vecToStr(child);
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

    auto t3 = std::chrono::high_resolution_clock::now();

    std::cout << "\nUnique Partitions (IDs):\n";
    for (int i = 0; i < idToPartition.size(); ++i)
        std::cout << i << ": { " << idToPartition[i] << " }\n";

    std::cout << "\nEdges (Parent -> [Children]):\n";
    for (const auto& [p, children] : edges) {
        std::cout << p << " -> [ ";
        for (int c : children) std::cout << c << " ";
        std::cout << "]\n";
    }

    auto total = std::chrono::duration<double, std::milli>(t3 - t0).count();
    auto kernel = std::chrono::duration<double, std::milli>(t1 - t0).count();
    auto transfer = std::chrono::duration<double, std::milli>(t2 - t1).count();
    auto build = std::chrono::duration<double, std::milli>(t3 - t2).count();

    std::cout << "\nTiming:\n";
    std::cout << "  Kernel time:  " << kernel << " ms\n";
    std::cout << "  Transfer time: " << transfer << " ms\n";
    std::cout << "  Build graph:   " << build << " ms\n";
    std::cout << "  Total time:    " << total << " ms\n";

    return 0;
}

