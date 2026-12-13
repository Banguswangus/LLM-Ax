// One block per prediction. No target byte or future symbol is read.
extern "C" __global__ void lookup(
    const int* y, const int* offsets, const long long* keys, const int* slots,
    const int* ptr, const short* symbol, const float* weight, const float* back,
    const int* total, float* output, int* stats, int mask, int vocab, int depth) {
    int i = blockIdx.x;
    int t = threadIdx.x;
    __shared__ int path[9];
    __shared__ int length;
    extern __shared__ float row[];
    if (t == 0) {
        int node = 0;
        path[0] = 0;
        length = 0;
        for (int d=1; d<=depth && d<=offsets[i] && d<=i; ++d) {
            long long code = (long long)node*vocab + y[i-d];
            unsigned long long x = code;
            x = (x ^ (x >> 30))*0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27))*0x94d049bb133111ebULL;
            int pos = (x ^ (x >> 31)) & mask;
            while (slots[pos] && keys[slots[pos]] != code)
                pos = (pos+1)&mask;
            if (!slots[pos]) break;
            node = slots[pos];
            path[d] = node;
            length = d;
        }
        stats[3*i] = total[node];
        stats[3*i+1] = length;
        stats[3*i+2] = node;
    }
    for (int j=t; j<vocab; j+=blockDim.x) row[j]=0;
    __syncthreads();
    float scale=1;
    for (int d=length; d>=0; --d) {
        int node=path[d];
        for (int k=ptr[node]+t; k<ptr[node+1]; k+=blockDim.x)
            row[symbol[k]] += scale*weight[k];
        scale *= back[node];
        __syncthreads();
    }
    for (int j=t; j<vocab; j+=blockDim.x)
        output[(long long)i*vocab+j]=row[j]+scale/vocab;
}
