%%writefile partition_cuda.cu
#include <iostream>
#include <cuda.h>
#include <chrono>

#define N_MAX     30
#define K_MAX     30
#define MAX_COMBS 2300
#define MAX_LEN   30

__device__ int d_results[K_MAX][MAX_COMBS][MAX_LEN];
__device__ int d_result_sizes[K_MAX];

__device__ void sortDesc(int* arr, int len){
    for(int i=0; i<len; ++i){
        for(int j=i+1; j<len; ++j){
            if(arr[i] < arr[j]){
                int temp = arr[i];
                arr[i] = arr[j];
                arr[j] = temp;
            }
        }
    }
}
__device__ bool isSame(int* a,int* b,int len){
    for(int i=0;i<len;++i) if(a[i]!=b[i]) return false;
    return true;
}
__device__ bool isUnique(int kIdx,int* comb,int len){
    for(int i=0;i<d_result_sizes[kIdx];++i)
        if(isSame(d_results[kIdx][i],comb,len))
            return false;
    return true;
}
__device__ void insertResult(int kIdx,int* comb,int len){
    int idx=d_result_sizes[kIdx]++;
    for(int i=0;i<len;++i) d_results[kIdx][idx][i]=comb[i];
}

__global__ void generatePartitions(int n){
    int k = threadIdx.x+1;
    if(k>n) return;
    int kIdx=k-1;

    int queue[MAX_COMBS][MAX_LEN], lens[MAX_COMBS];
    int front=0, rear=0;

    // <-- REPLACED SINGLE-SEED WITH MULTI-SEED PATTERN-BASED LOOP -->
    for(int first=n-(k-1); first>=n/k; --first){
        int temp[MAX_LEN]={0};
        temp[0]=first;
        for(int i=1;i<k;++i) temp[i]=1;

        int rem = n - (first + (k-1));
        int idx=0;
        while(rem>0){
            temp[(idx%(k-1))+1]++;
            rem--; idx++;
        }

        sortDesc(temp,k);
        for(int i=0;i<k;++i) queue[rear][i]=temp[i];
        lens[rear++]=k;
    }

    // BFS as before
    while(front<rear){
        int len=lens[front];
        int cur[MAX_LEN];
        for(int i=0;i<len;++i) cur[i]=queue[front][i];
        front++;

        sortDesc(cur,len);
        if(!isUnique(kIdx,cur,len)) continue;
        insertResult(kIdx,cur,len);

        // Condition 1
        for(int i=1;i<len;++i) for(int j=i+1;j<len;++j)
            if(cur[i]==cur[j] && cur[i]>1){
                int nc[MAX_LEN];
                for(int x=0;x<len;++x) nc[x]=cur[x];
                nc[i]++; nc[j]--;
                sortDesc(nc,len);
                if(isUnique(kIdx,nc,len)){
                    for(int x=0;x<len;++x) queue[rear][x]=nc[x];
                    lens[rear++]=len;
                }
            }

        // Condition 2
        for(int i=1;i<len;++i) for(int j=i+1;j<len;++j){
            int big = max(cur[i],cur[j]), small=min(cur[i],cur[j]);
            if(small>1 && (big-small)>=1){
                int bi=(cur[i]>=cur[j]?i:j),
                    si=(cur[i]<cur[j]?i:j),
                    nc[MAX_LEN];
                for(int x=0;x<len;++x) nc[x]=cur[x];
                nc[bi]++; nc[si]--;
                sortDesc(nc,len);
                if(isUnique(kIdx,nc,len)){
                    for(int x=0;x<len;++x) queue[rear][x]=nc[x];
                    lens[rear++]=len;
                }
            }
        }
    }
}

int main(){
    int n;
    std::cout<<"Enter number (n): "<<std::endl<<std::flush;
    std::cin>>n;

    // host timer start
    auto t0=std::chrono::high_resolution_clock::now();

    cudaMemset(d_result_sizes,0, K_MAX*sizeof(int));
    cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);

    generatePartitions<<<1,N_MAX>>>(n);
    cudaDeviceSynchronize();

    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float gpuMs=0; cudaEventElapsedTime(&gpuMs,e0,e1);

    int h_sizes[K_MAX];  cudaMemcpyFromSymbol(h_sizes,d_result_sizes,sizeof(h_sizes));
    int h_res[K_MAX][MAX_COMBS][MAX_LEN];
    cudaMemcpyFromSymbol(h_res,d_results,sizeof(h_res));

    // print partitions
    int counter=0;
    for(int k=1;k<=n;++k){
        int cnt=h_sizes[k-1];
        if(cnt==0) continue;
        std::cout<<"\nPartitions of length "<<k<<":\n";
        for(int i=0;i<cnt;++i){
            for(int j=0;j<k;++j){
                std::cout<<h_res[k-1][i][j]<<(j+1<k?", ":"\n");
            }
                            counter=counter+1;

        }
    }

    // host timer end
    auto t1=std::chrono::high_resolution_clock::now();
    double hostMs= std::chrono::duration<double,std::milli>(t1-t0).count();
      std::cout<<"\nAll generated combinations:\n";
    std::cout<<"\nAll generated combinations:\n"<< counter;

    std::cout<<"\nGPU kernel time:  "<<gpuMs<<" ms\n";
    std::cout<<"Total run time:   "<<hostMs<<" ms\n";
    return 0;
}