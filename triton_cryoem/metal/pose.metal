#include <metal_stdlib>
using namespace metal;

// One lane per (particle,rotation). Adjacent lanes read adjacent GEMM columns.
// ptr[i]:ptr[i+1] is a nonempty range of actual shifts, never padding.
kernel void reduce_poses(device const float* corr, device const int* ptr,
                         device const float* logp, device const float* temperature,
                         device const float* norm, device float* score, device int* shift,
                         constant uint& columns, constant uint& marginal,
                         uint index [[thread_position_in_grid]]) {
    uint i=index/columns, j=index%columns;
    int start=ptr[i], stop=ptr[i+1], winner=start;
    float best=corr[start*columns+j];
    if (!marginal) {
        for (int q=start+1;q<stop;++q) {
            float z=corr[q*columns+j];
            if (z>best) { winner=q; best=z; }
        }
    } else {
        // logp is the normalized physical log-prior on this proposal set.
        // Keep the conditional mode for the next, finer translation grid.
        float t=temperature[i];
        best+=t*logp[start];
        for (int q=start+1;q<stop;++q) {
            float z=corr[q*columns+j]+t*logp[q];
            if (z>best) { winner=q; best=z; }
        }
        float zsum=0.0f;
        for (int q=start;q<stop;++q)
            zsum+=exp((corr[q*columns+j]+t*logp[q]-best)/t);
        best+=t*log(zsum);
    }
    score[index]=norm[index]-2.0f*best;
    shift[index]=winner;
}

// Greedy angular nonmaximum suppression on a score-sorted shortlist.
// tr(A^T gB) >= 1+2 cos(theta) if any group element makes the pair too close.
kernel void distinct_poses(device const float* rot, device const float* group,
                           device int* selected, constant uint& width,
                           constant uint& keep, constant uint& order,
                           constant float& threshold, uint row [[thread_position_in_grid]]) {
    uint taken=0;
    device int* out=selected+row*keep;
    for (uint j=0;j<width && taken<keep;++j) {
        device const float* a=rot+9*(row*width+j);
        bool reject=false;
        for (uint k=0;k<taken && !reject;++k) {
            device const float* b=rot+9*(row*width+out[k]);
            for (uint h=0;h<order && !reject;++h) {
                float dotp=0.0f;
                if (order==1) {
                    for (int l=0;l<9;++l) dotp+=a[l]*b[l];
                } else {
                    device const float* g=group+9*h;
                    for (int u=0;u<3;++u)
                        for (int v=0;v<3;++v)
                            dotp+=a[u*3+v]*(g[3*u]*b[v]+g[3*u+1]*b[3+v]+g[3*u+2]*b[6+v]);
                }
                reject=dotp>=threshold;
            }
        }
        if (!reject) out[taken++]=int(j);
    }
    // Restore the best skipped indices if there are too few distinct basins.
    for (uint j=0;taken<keep;++j) {
        bool used=false;
        for (uint k=0;k<taken;++k) used|=out[k]==int(j);
        if (!used) out[taken++]=int(j);
    }
}
