"""Triton polar-ring Fourier synthesis, online LSE merge, and FP16/BF16 harmonic GEMM helpers."""
from __future__ import annotations

import math
import sys

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    import triton.language.extra.libdevice as libdevice
except ImportError:
    triton = None

from .distributed import PoseShardSummary
from ._refinement_common import fp64_device
from ._polar_grid import GumbelPoseSummary, _philox_gumbel, gumbel_ht_weights


if triton is not None:
    @triton.jit(do_not_specialize=['R','TOTAL','CS0','WS0'])
    def _cartesian_fold_energy_kernel(C, W, O, E, R, H: tl.constexpr, TOTAL,
                                      CS0, CS1: tl.constexpr, CS2: tl.constexpr,
                                      WS0, WS1: tl.constexpr, WS2: tl.constexpr,
                                      BLOCK: tl.constexpr):
        i = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
        n,r,a = i//(R*H),i//H%R,i%H
        ci,wi = n*CS0+r*CS1+a*CS2,n*WS0+r*WS1+a*WS2
        c0 = tl.load(C+ci,i<TOTAL,other=0)
        c1 = tl.load(C+ci+H*CS2,i<TOTAL,other=0)
        w0 = tl.load(W+wi,i<TOTAL,other=0)
        w1 = tl.load(W+wi+H*WS2,i<TOTAL,other=0)
        j = (i//H)*(2*H)+a
        tl.store(O+j,w0*c0,i<TOTAL)
        tl.store(O+j+H,w1*c1,i<TOTAL)
        # Keep both products wide through the sum.
        e0 = c0.to(tl.float64)*c0*w0
        e1 = c1.to(tl.float64)*c1*w1
        tl.store(E+i,e0+e1,i<TOTAL)

    @triton.jit(do_not_specialize=['R', 'TOTAL', 'YS0', 'CS0', 'WS0'])
    def _polar_weighted_inputs_kernel(Y, C, W, O, E, R,
                                      A: tl.constexpr, TOTAL,
                                      YS0, YS1: tl.constexpr, YS2: tl.constexpr,
                                      CS0, CS1: tl.constexpr, CS2: tl.constexpr,
                                      WS0, WS1: tl.constexpr, WS2: tl.constexpr,
                                      COMPLEX_C: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
        n,r,a = i//(R*A),i//A%R,i%A
        yi = n*YS0+r*YS1+a*YS2
        yr,ym = tl.load(Y+yi,i<TOTAL,other=0),tl.load(Y+yi+1,i<TOTAL,other=0)
        ci = n*CS0+r*CS1+a*CS2
        cr = tl.load(C+ci,i<TOTAL,other=0)
        cm = tl.load(C+ci+1,i<TOTAL,other=0) if COMPLEX_C else tl.full((BLOCK,),0.,tl.float32)
        w = tl.load(W+n*WS0+r*WS1+a*WS2,i<TOTAL,other=0)
        wr,wi = w*cr,w*cm
        tl.store(O+2*i,wr*yr+wi*ym,i<TOTAL)
        tl.store(O+2*i+1,wr*ym-wi*yr,i<TOTAL)
        tl.store(E+i,w*(cr*cr+cm*cm),i<TOTAL)

    @triton.jit(do_not_specialize=['K', 'TOTAL'])
    def _polar_phase_inputs_kernel(Y, S, C, O, K, Q: tl.constexpr,
                                   TOTAL, SN: tl.constexpr,
                                   SQ: tl.constexpr, SC: tl.constexpr,
                                   D: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
        n,q,k = i//(Q*K),i//K%Q,i%K
        yr = tl.load(Y+2*(n*K+k),i<TOTAL,other=0)
        yi = tl.load(Y+2*(n*K+k)+1,i<TOTAL,other=0)
        row = tl.load(S+n*SN+q*SQ,i<TOTAL,other=0)
        col = tl.load(S+n*SN+q*SQ+SC,i<TOTAL,other=0)
        x,y = tl.load(C+2*k,i<TOTAL,other=0),tl.load(C+2*k+1,i<TOTAL,other=0)
        phase = (row*y+col*x)*(6.283185307179586/D)
        cs,sn = libdevice.cos(phase),libdevice.sin(phase)
        tl.store(O+2*i,yr*cs-yi*sn,i<TOTAL)
        tl.store(O+2*i+1,yr*sn+yi*cs,i<TOTAL)

    @triton.jit(do_not_specialize=['R'])
    def _polar_energy_pack_kernel(F, W, O, S, N: tl.constexpr, R,
                                  A: tl.constexpr, TINY: tl.constexpr,
                                  GAIN: tl.constexpr, BR: tl.constexpr,
                                  STEP: tl.constexpr):
        row = tl.program_id(0)
        h,n = row//N,row%N
        r = tl.arange(0,BR)
        index = 2*((n*R+r)*A+STEP*h)
        w = tl.load(W+r,r<R,other=0)
        real = (tl.load(F+index,r<R,other=0)*w).to(tl.float32)
        imag = (-tl.load(F+index+1,r<R,other=0)*w).to(tl.float32)
        peak = tl.maximum(tl.max(tl.abs(real),0),tl.max(tl.abs(imag),0))
        scale = (peak.to(tl.int32,bitcast=True)&0x7f800000).to(tl.float32,bitcast=True)
        scale = tl.where(peak==0,1.,tl.maximum(scale/GAIN,1.1754943508222875e-38))
        real,imag = (real/scale).to(O.dtype.element_ty),(imag/scale).to(O.dtype.element_ty)
        tl.store(O+row*(2*R)+r,tl.where(tl.abs(real)<TINY,0.,real),r<R)
        tl.store(O+row*(2*R)+R+r,tl.where(tl.abs(imag)<TINY,0.,imag),r<R)
        tl.store(S+row,scale)

    @triton.jit(do_not_specialize=['R', 'TOTAL', 'YS0', 'CS0', 'WS0'])
    def _polar_validate_kernel(Y, C, W, S, O, R, A: tl.constexpr,
                               TOTAL, SHIFTS: tl.constexpr,
                               YS0, YS1: tl.constexpr, YS2: tl.constexpr,
                               CS0, CS1: tl.constexpr, CS2: tl.constexpr,
                               WS0, WS1: tl.constexpr, WS2: tl.constexpr,
                               COMPLEX_C: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
        n,r,a = i//(R*A),i//A%R,i%A
        yi = n*YS0+r*YS1+a*YS2
        yr = tl.load(Y+yi,i<TOTAL,other=0)
        ym = tl.load(Y+yi+1,i<TOTAL,other=0)
        ci = n*CS0+r*CS1+a*CS2
        cr = tl.load(C+ci,i<TOTAL,other=0)
        cm = tl.load(C+ci+1,i<TOTAL,other=0) if COMPLEX_C else tl.full((BLOCK,),0.,tl.float32)
        w = tl.load(W+n*WS0+r*WS1+a*WS2,i<TOTAL,other=0)
        s = tl.load(S+i,i<SHIFTS,other=0)
        valid = ((yr==yr)&(tl.abs(yr)!=float('inf'))&(ym==ym)&(tl.abs(ym)!=float('inf'))
                 &(cr==cr)&(tl.abs(cr)!=float('inf'))&(cm==cm)&(tl.abs(cm)!=float('inf'))
                 &(w>=0)&(w!=float('inf'))&(s==s)&(tl.abs(s)!=float('inf')))
        tl.store(O+tl.program_id(0),tl.min(valid.to(tl.int32),0))

    @triton.jit(do_not_specialize=['R','Q0'])
    def _polar_fold_pack_kernel(F, W, O, S, N: tl.constexpr, R,
                                A: tl.constexpr, TINY: tl.constexpr,
                                GAIN: tl.constexpr, BR: tl.constexpr,
                                Q0=0, WIDTH: tl.constexpr=0,
                                TOTAL: tl.constexpr=0, CHUNK: tl.constexpr=0,
                                HARMONICS: tl.constexpr=0):
        row = tl.program_id(0)
        h,n = row//N,row%N
        r = tl.arange(0,BR)
        p = 2*((n*R+r)*A+h)
        m = 2*((n*R+r)*A+(A-h)%A)
        pr,pi = tl.load(F+p,r<R,other=0),tl.load(F+p+1,r<R,other=0)
        nr,ni = tl.load(F+m,r<R,other=0),tl.load(F+m+1,r<R,other=0)
        w = tl.load(W+r,r<R,other=0)
        real = tl.where(h%2==0,.5*(pr+nr),.5*(pi+ni))*w
        imag = tl.where(h%2==0,.5*(ni-pi),.5*(pr-nr))*w
        peak = tl.maximum(tl.max(tl.abs(real),0),tl.max(tl.abs(imag),0))
        scale = (peak.to(tl.int32,bitcast=True)&0x7f800000).to(tl.float32,bitcast=True)
        scale = tl.where(peak==0,1.,tl.maximum(scale/GAIN,1.1754943508222875e-38))
        real,imag = (real/scale).to(O.dtype.element_ty),(imag/scale).to(O.dtype.element_ty)
        if WIDTH:
            # Tile-major layout for direct packing across chunk boundaries,
            # including the final short chunk.
            particle = n//WIDTH
            q = Q0+n%WIDTH
            base = (q//CHUNK)*CHUNK
            batch = N//WIDTH
            span = tl.minimum(CHUNK,TOTAL-base)
            row = base*batch*HARMONICS+(h*batch+particle)*span+(q-base)
        tl.store(O+row*(2*R)+r,tl.where(tl.abs(real)<TINY,0.,real),r<R)
        tl.store(O+row*(2*R)+R+r,tl.where(tl.abs(imag)<TINY,0.,imag),r<R)
        tl.store(S+row,tl.where(peak==0,1.1754943508222875e-38,scale))

    @triton.jit(do_not_specialize=['K'])
    def _polar_static_mm_kernel(A, B, SA, SB, O, M: tl.constexpr,
                                V: tl.constexpr, FULLV: tl.constexpr,
                                VLO, K,
                                COMPACT: tl.constexpr, SPLIT: tl.constexpr,
                                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                                RA=None, RB=None, SHIFT_CONTIGUOUS: tl.constexpr=False):
        h = tl.program_id(2)
        mi = tl.program_id(0)*BM+tl.arange(0,BM)
        jj = tl.program_id(1)*BN+tl.arange(0,BN)
        kk = tl.arange(0,BK)
        acc = tl.zeros((BM,BN),tl.float32)
        for lo in range(tl.cdiv(K,BK)):
            k = lo*BK+kk
            a = tl.load(A+(h*M+mi[:,None])*K+k[None,:],
                        (mi[:,None]<M)&(k[None,:]<K),other=0)
            if COMPACT:
                component = tl.where(k[:,None]<K//2,jj[None,:]%2,1-jj[None,:]%2)
                b = tl.load(B+(h*(K//2)+k[:,None]%(K//2))*(2*FULLV)
                            +2*VLO+2*(jj[None,:]//2)+component,
                            (k[:,None]<K)&(jj[None,:]<2*V),other=0)
                b = tl.where((k[:,None]>=K//2)&(jj[None,:]%2==0),-b,b)
            else:
                b = tl.load(B+(h*K+k[:,None])*(2*FULLV)+2*VLO+jj[None,:],
                            (k[:,None]<K)&(jj[None,:]<2*V),other=0)
            if SPLIT:
                bs = tl.load(SB+h*FULLV+VLO+jj//2,jj<2*V,other=1)
                b = b/bs[None,:]
                ah,bh = a.to(tl.float16),b.to(tl.float16)
                al,bl = (a-ah.to(tl.float32)).to(tl.float16),(b-bh.to(tl.float32)).to(tl.float16)
                acc = tl.dot(ah,bh,acc)
                acc = tl.dot(al,bh,acc)
                acc = tl.dot(ah,bl,acc)
            else:
                acc = tl.dot(a,b,acc)
        sa = tl.load(SA+h*M+mi,mi<M,other=1)
        sb = tl.load(SB+h*FULLV+VLO+jj//2,jj<2*V,other=1)
        if RA is not None:
            sa = sa / tl.load(RA+mi,mi<M,other=1)
            sb = sb / tl.load(RB+jj//2,jj<2*V,other=1)
        result = (acc*sa[:,None])*sb[None,:]
        if SHIFT_CONTIGUOUS:
            offset = (h*(2*V)+jj[None,:])*M+mi[:,None]
        else:
            offset = (h*M+mi[:,None])*(2*V)+jj[None,:]
        tl.store(O+offset,result,(mi[:,None]<M)&(jj[None,:]<2*V))

    @triton.jit
    def _polar_gumbel(SEED, offset):
        a,b,_,_ = tl.randint4x(SEED,offset.to(tl.uint64))
        bits = a.to(tl.uint64)*1048576+(b.to(tl.uint64)>>12)
        tail_bits = tl.minimum(bits,4503599627370495-bits)
        tail = (tail_bits.to(tl.float32)+.5)*2.220446049250313e-16
        exponential = tl.where(bits < 2251799813685248,
            -libdevice.log(tail),-libdevice.log1p(-tail))
        return -libdevice.log(exponential)

    @triton.jit(do_not_specialize=['SEED'])
    def _polar_gumbel_replay_kernel(I,O,SEED,TOTAL:tl.constexpr,
                                     K:tl.constexpr,COUNT:tl.constexpr,
                                     BLOCK:tl.constexpr):
        j = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
        ids = tl.load(I+j,j<COUNT,other=0).to(tl.int64)
        counter = (j//K).to(tl.int64)*TOTAL+ids
        tl.store(O+j,_polar_gumbel(SEED,counter),j<COUNT)

    @triton.jit
    def _polar_synthesize_rows(C, E, F, P, n, rows, valid,
                               Q: tl.constexpr, V: tl.constexpr, H: tl.constexpr,
                               A: tl.constexpr, TEMP: tl.constexpr,
                               SPLIT_WMMA: tl.constexpr, BM: tl.constexpr,
                               KD: tl.constexpr, SN: tl.constexpr,
                               SR: tl.constexpr, SH: tl.constexpr,
                               QLO,HAS_PRIOR:tl.constexpr,
                               PN:tl.constexpr,PQ:tl.constexpr):
        modes = tl.arange(0,KD)
        angles = tl.arange(0,A)
        # Real Fourier series: Re(c0), Re(c1..L), Im(c1..L).
        harmonic = tl.where(modes<H,modes,modes-H+1)
        component = tl.where(modes<H,0,1)
        val = tl.load(C+2*(n*SN+rows[:,None]*SR+harmonic[None,:]*SH)+component[None,:],
                      valid[:,None]&(modes[None,:]<2*H-1),other=0)
        peak = tl.max(tl.abs(val),1)
        scale = (peak.to(tl.int32,bitcast=True)&0x7f800000).to(tl.float32,bitcast=True)
        scale = tl.where(peak==0,1.,tl.maximum(scale/16384.,1.1754943508222875e-38))
        # FP16 has one WMMA pass; FP32 retains the three hi/lo products.
        acc = tl.zeros((BM,A),tl.float32)
        for block in range(tl.cdiv(2*H-1,32)):
            mode = block*32+tl.arange(0,32)
            hm = tl.where(mode<H,mode,mode-H+1)
            cp = tl.where(mode<H,0,1)
            cv = tl.load(C+2*(n*SN+rows[:,None]*SR+hm[None,:]*SH)+cp[None,:],
                         valid[:,None]&(mode[None,:]<2*H-1),other=0)/scale[:,None]
            hi = cv.to(tl.float16)
            basis = tl.load(F+mode[:,None]*A+angles[None,:],mode[:,None]<2*H-1,other=0)
            bhi = basis.to(tl.float16)
            acc = tl.dot(hi,bhi,acc)
            if SPLIT_WMMA:
                lo = (cv-hi.to(tl.float32)).to(tl.float16)
                blo = (basis-bhi.to(tl.float32)).to(tl.float16)
                acc = tl.dot(lo,bhi,acc)
                acc = tl.dot(hi,blo,acc)
        cross = acc*scale[:,None]*(6.283185307179586/(A*A))
        energy = tl.load(E+(n*V+rows[:,None]%V)*A+angles[None,:],valid[:,None],other=0)
        score = (cross-.5*energy)/TEMP
        if HAS_PRIOR:
            prior = tl.load(P+n*PN+(QLO+rows//V)*PQ,valid,other=0)
            score += prior[:,None]
        return tl.where(valid[:,None],score,-float('inf'))

    @triton.jit(do_not_specialize=['SEED'])
    def _polar_dft_topk_kernel(C, E, F, P, TS, TI, Z, N: tl.constexpr,
                               Q: tl.constexpr, V: tl.constexpr, H: tl.constexpr,
                               A: tl.constexpr, FULLV: tl.constexpr, QLO, VLO,
                               TEMP: tl.constexpr, ROWK: tl.constexpr,
                               SPLIT_WMMA: tl.constexpr, BM: tl.constexpr,
                               KD: tl.constexpr, SN: tl.constexpr,
                               SR: tl.constexpr, SH: tl.constexpr,
                               HAS_PRIOR:tl.constexpr,PN:tl.constexpr,PQ:tl.constexpr,
                               GUMBEL:tl.constexpr,SEED,TOTAL:tl.constexpr):
        n, tile = tl.program_id(0),tl.program_id(1)
        rows = tile*BM+tl.arange(0,BM)
        angles = tl.arange(0,A)
        score = _polar_synthesize_rows(C,E,F,P,n,rows,rows<Q*V,
            Q,V,H,A,TEMP,SPLIT_WMMA,BM,KD,SN,SR,SH,QLO,HAS_PRIOR,PN,PQ)
        maximum = tl.max(score,1)
        mass = tl.sum(tl.exp(score-tl.where(rows<Q*V,maximum,0.)[:,None]),1)
        tl.store(Z+n*Q*V+rows,maximum+tl.log(mass),rows<Q*V)
        ids = ((QLO+rows//V)*FULLV+VLO+rows%V)[:,None]*A+angles[None,:]
        if GUMBEL:
            score += _polar_gumbel(SEED,n.to(tl.int64)*TOTAL+ids.to(tl.int64))
        for k in range(ROWK):
            best = tl.max(score,1)
            index = tl.min(tl.where(score==best[:,None],ids,0x7fffffff),1)
            tl.store(TS+(n*Q*V+rows)*ROWK+k,best,rows<Q*V)
            tl.store(TI+(n*Q*V+rows)*ROWK+k,index,rows<Q*V)
            score = tl.where(ids==index[:,None],-float('inf'),score)

    @triton.jit
    def _polar_split_reduce_kernel(S,I,Z,OS,OI,OZ,ROWS:tl.constexpr,
                                    ROWK:tl.constexpr,TOPK:tl.constexpr,
                                    SPLITS:tl.constexpr,CHUNK:tl.constexpr,
                                    BS:tl.constexpr,BK:tl.constexpr):
        n,split = tl.program_id(0),tl.program_id(1)
        j = tl.arange(0,BS)
        k = tl.arange(0,BK)
        r = tl.arange(0,CHUNK)
        rs = tl.full((BK,),-float('inf'),tl.float32)
        ri = tl.full((BK,),0x7fffffff,tl.int32)
        zm,zmass = -float('inf'),0.
        for chunk in range(split,tl.cdiv(ROWS,CHUNK),SPLITS):
            row = chunk*CHUNK+r
            zz = tl.load(Z+n*ROWS+row,row<ROWS,other=-float('inf'))
            zmax = tl.max(zz,0)
            newmax = tl.maximum(zm,zmax)
            zmass = zmass*tl.exp(zm-newmax)+tl.sum(tl.exp(zz-newmax),0)
            zm = newmax
            if TOPK > 0:
                offset = chunk*CHUNK*ROWK+j-BK
                ss = tl.load(S+n*ROWS*ROWK+offset,(j>=BK)&(j<BK+CHUNK*ROWK)&(offset<ROWS*ROWK),other=-float('inf'))
                if I is None:
                    # One maximum per row, already in ascending local row order.
                    ii = tl.where((j>=BK)&(j<BK+CHUNK)&(offset<ROWS),offset,0x7fffffff)
                else:
                    ii = tl.load(I+n*ROWS*ROWK+offset,(j>=BK)&(j<BK+CHUNK*ROWK)&(offset<ROWS*ROWK),other=0x7fffffff)
                ss = tl.where(j<BK,tl.gather(rs,j%BK,0),ss)
                ii = tl.where(j<BK,tl.gather(ri,j%BK,0),ii)
                rs = tl.full((BK,),-float('inf'),tl.float32)
                ri = tl.full((BK,),0x7fffffff,tl.int32)
                for rank in range(TOPK):
                    best = tl.max(ss,0)
                    idx = tl.min(tl.where(ss==best,ii,0x7fffffff),0)
                    rs = tl.where(k==rank,best,rs)
                    ri = tl.where(k==rank,idx,ri)
                    ss = tl.where(ii==idx,-float('inf'),ss)
        tl.store(OZ+n*SPLITS+split,zm+tl.log(zmass))
        if TOPK > 0:
            tl.store(OS+(n*SPLITS+split)*TOPK+k,rs,k<TOPK)
            tl.store(OI+(n*SPLITS+split)*TOPK+k,ri,k<TOPK)

    @triton.jit
    def _polar_summary_reduce_kernel(S, I, Z, OS, OI, OZ, COUNT: tl.constexpr,
                                      NZ: tl.constexpr, TOPK: tl.constexpr, BS: tl.constexpr,
                                      BZ: tl.constexpr):
        n = tl.program_id(0)
        j = tl.arange(0,BS)
        t = tl.arange(0,BZ)
        score = tl.load(S+n*COUNT+j,j<COUNT,other=-float('inf'))
        ids = tl.load(I+n*COUNT+j,j<COUNT,other=0x7fffffff)
        zz = tl.load(Z+n*NZ+t,t<NZ,other=-float('inf'))
        maximum = tl.max(zz,0)
        tl.store(OZ+n,maximum+tl.log(tl.sum(tl.exp(zz-maximum),0)))
        for k in range(TOPK):
            best = tl.max(score,0)
            index = tl.min(tl.where(score==best,ids,0x7fffffff),0)
            tl.store(OS+n*TOPK+k,best)
            tl.store(OI+n*TOPK+k,index)
            score = tl.where(ids==index,-float('inf'),score)

    @triton.jit(do_not_specialize=['SEED'])
    def _polar_refine_rows_kernel(C,E,F,P,PS,PI,OS,OI,Q:tl.constexpr,V:tl.constexpr,
                                  H:tl.constexpr,A:tl.constexpr,FULLV:tl.constexpr,
                                  QLO,VLO,TEMP:tl.constexpr,TOPK:tl.constexpr,
                                  SPLIT_WMMA:tl.constexpr,BM:tl.constexpr,KD:tl.constexpr,
                                  SN:tl.constexpr,SR:tl.constexpr,SH:tl.constexpr,
                                  HAS_PRIOR:tl.constexpr,PN:tl.constexpr,PQ:tl.constexpr,
                                  GUMBEL:tl.constexpr,SEED,TOTAL:tl.constexpr):
        # Any omitted angle has two retained predecessors. It can enter the
        # global Top-K only if BOTH predecessors are in the preliminary Top-K.
        # Refine at most floor(K/2) rows per particle, wholly on the GPU.
        n = tl.program_id(0)
        r = tl.arange(0,BM)
        idx = tl.load(PI+n*TOPK+r,r<TOPK,other=0x7fffffff)
        rowid = idx//A
        refine = (r<TOPK)&(tl.sum(((rowid[:,None]==rowid[None,:])&(r[:,None]>r[None,:])).to(tl.int32),1)>0)
        initial = tl.load(PS+n*TOPK+r,r<TOPK,other=-float('inf'))
        tl.store(OS+n*(TOPK+1)*TOPK+r,initial,r<TOPK)
        tl.store(OI+n*(TOPK+1)*TOPK+r,idx,r<TOPK)
        rows = (rowid//FULLV-QLO)*V+rowid%FULLV-VLO
        angles = tl.arange(0,A)
        if tl.sum(refine.to(tl.int32),0)>0:
            score = _polar_synthesize_rows(C,E,F,P,n,rows,refine,Q,V,H,A,TEMP,
                SPLIT_WMMA,BM,KD,SN,SR,SH,QLO,HAS_PRIOR,PN,PQ)
        else:
            score = tl.full((BM,A),-float('inf'),tl.float32)
        ids = rowid[:,None]*A+angles[None,:]
        if GUMBEL:
            score += _polar_gumbel(SEED,n.to(tl.int64)*TOTAL+ids.to(tl.int64))
        for rank in range(TOPK):
            best = tl.max(score,1)
            index = tl.min(tl.where((score==best[:,None])&refine[:,None],ids,0x7fffffff),1)
            offset = n*(TOPK+1)*TOPK+(r+1)*TOPK+rank
            tl.store(OS+offset,best,r<TOPK)
            tl.store(OI+offset,index,r<TOPK)
            score = tl.where(ids==index[:,None],-float('inf'),score)

    @triton.jit(do_not_specialize=['R', 'S0', 'S1'])
    def _polar_pack_complex_kernel(X, O, S, ROWS: tl.constexpr, R,
                                   S0, S1, S2: tl.constexpr,
                                   RHS: tl.constexpr, TINY: tl.constexpr,
                                   GAIN: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        batch, j = row // ROWS, row % ROWS
        r = tl.arange(0,BLOCK)
        index = batch*S0 + (r*S1+j*S2 if RHS else j*S1+r*S2)
        real = tl.load(X+index,r<R,other=0)
        imag = tl.load(X+index+1,r<R,other=0)
        peak = tl.maximum(tl.max(tl.abs(real),0),tl.max(tl.abs(imag),0))
        # Exponent bits give an exact power of two, without frexp/ldexp passes.
        scale = (peak.to(tl.int32,bitcast=True)&0x7f800000).to(tl.float32,bitcast=True)
        scale = tl.where(peak==0,1.,tl.maximum(scale/GAIN,1.1754943508222875e-38))
        real = (real/scale).to(O.dtype.element_ty)
        imag = (imag/scale).to(O.dtype.element_ty)
        real = tl.where(tl.abs(real)<TINY,0.,real)
        imag = tl.where(tl.abs(imag)<TINY,0.,imag)
        tl.store(S+row,tl.where(peak==0,1.1754943508222875e-38,scale))
        if RHS:
            index = batch*(4*R*ROWS)+r*(2*ROWS)+j
            tl.store(O+index,real,r<R)
            tl.store(O+index+ROWS,imag,r<R)
            tl.store(O+index+R*(2*ROWS),-imag,r<R)
            tl.store(O+index+R*(2*ROWS)+ROWS,real,r<R)
        else:
            index = row*(2*R)+r
            tl.store(O+index,real,r<R)
            tl.store(O+index+R,imag,r<R)

    @triton.jit
    def _polar_unpack_complex_kernel(X, O, SA, SB, N: tl.constexpr,
                                     V: tl.constexpr, TOTAL: tl.constexpr,
                                     BLOCK: tl.constexpr):
        index=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
        h=index//(N*V)
        n=index//V%N
        v=index%V
        sa=tl.load(SA+h*N+n,index<TOTAL,other=1)
        sb=tl.load(SB+h*V+v,index<TOTAL,other=1)
        base=(h*N+n)*(2*V)+v
        real=(tl.load(X+base,index<TOTAL,other=0)*sa)*sb
        imag=(tl.load(X+base+V,index<TOTAL,other=0)*sa)*sb
        tl.store(O+2*index,real,index<TOTAL)
        tl.store(O+2*index+1,imag,index<TOTAL)

    @triton.jit
    def _polar_half_mm_kernel(A, B, O, M: tl.constexpr, N: tl.constexpr,
                              K: tl.constexpr, BM: tl.constexpr,
                              BN: tl.constexpr, BK: tl.constexpr):
        mi = tl.program_id(0) * BM + tl.arange(0, BM)
        ni = tl.program_id(1) * BN + tl.arange(0, BN)
        ki = tl.arange(0, BK)
        batch = tl.program_id(2)
        acc = tl.zeros((BM, BN), tl.float32)
        for start in range(tl.cdiv(K, BK)):
            kk = start * BK + ki
            a = tl.load(A + batch * M * K + mi[:, None] * K + kk[None, :],
                        (mi[:, None] < M) & (kk[None, :] < K), other=0)
            b = tl.load(B + batch * K * N + kk[:, None] * N + ni[None, :],
                        (kk[:, None] < K) & (ni[None, :] < N), other=0)
            acc = tl.dot(a, b, acc, out_dtype=tl.float32)
        tl.store(O + batch * M * N + mi[:, None] * N + ni[None, :],
                 acc, (mi[:, None] < M) & (ni[None, :] < N))


def _packed_complex_half_mm(a,b,matrix_dtype):
    """Fused realification/scaling around one FP32-output vendor BMM."""
    h,n,r = a.shape
    v = b.shape[-1]
    ah = torch.empty((h,n,2*r),device=a.device,dtype=matrix_dtype)
    bh = torch.empty((h,2*r,2*v),device=a.device,dtype=matrix_dtype)
    sa = torch.empty((h,n),device=a.device,dtype=torch.float32)
    sb = torch.empty((h,v),device=a.device,dtype=torch.float32)
    ar,br = a.resolve_conj().real,b.resolve_conj().real
    block = triton.next_power_of_2(r)
    tiny = torch.finfo(matrix_dtype).tiny
    gain = 16384. if matrix_dtype == torch.float16 else 1.
    _polar_pack_complex_kernel[(h*n,)](ar,ah,sa,n,r,*ar.stride(),False,tiny,gain,block)
    _polar_pack_complex_kernel[(h*v,)](br,bh,sb,v,r,*br.stride(),True,tiny,gain,block)
    product = _half_mm(ah,bh)
    out = torch.empty((h,n,v),device=a.device,dtype=torch.complex64)
    _polar_unpack_complex_kernel[(triton.cdiv(out.numel(),256),)](
        product,torch.view_as_real(out),sa,sb,n,v,out.numel(),256)
    return out


def _cartesian_polar_products(c,w,fold_energy):
    """Return the full cross multiplier and full or paired energy rings."""
    if not fold_energy:
        return w*c.conj(),w*c.abs().square()
    if (c.is_cuda and c.numel() and triton is not None
            and c.dtype == w.dtype == torch.float32):
        c,w = c.resolve_neg(),w.resolve_neg()
        n,r,a = c.shape
        cross = c.new_empty(c.shape)
        energy = c.new_empty((n,r,a//2),dtype=torch.float64)
        size = energy.numel()
        _cartesian_fold_energy_kernel[(triton.cdiv(size,256),)](
            c,w,cross,energy,r,a//2,size,*c.stride(),*w.stride(),256,num_warps=4)
        return cross,energy
    cross = w*c.conj()
    wide = fp64_device(c.device)
    power = c.to(wide).to(torch.complex128 if c.is_complex() else torch.float64).abs().square()
    e0,e1 = (w.to(wide)*power).chunk(2,-1)
    return cross,(e0+e1).to(cross.real.dtype).to(cross.device)


def _weighted_polar_inputs_gpu(y,c,w):
    a = torch.empty_like(y,memory_format=torch.contiguous_format)
    b = torch.empty(y.shape,device=y.device,dtype=torch.float32)
    if not y.numel():
        return a,b
    yr,cr = y.resolve_conj().resolve_neg().real,c.resolve_conj().resolve_neg().real
    _polar_weighted_inputs_kernel[(triton.cdiv(y.numel(),256),)](
        yr,cr,w,torch.view_as_real(a),b,y.shape[1],y.shape[2],y.numel(),
        *yr.stride(),*cr.stride(),*w.stride(),c.is_complex(),256,
        num_warps=4,enable_fp_fusion=False)
    return a,b


def _phase_polar_inputs_gpu(a,shifts,grid):
    n,r,angles = a.shape
    q = shifts.shape[-2]
    out = torch.empty((n,q,r,angles),device=a.device,dtype=torch.complex64)
    _polar_phase_inputs_kernel[(triton.cdiv(out.numel(),256),)](
        torch.view_as_real(a.contiguous()),shifts,grid.coords,torch.view_as_real(out),
        r*angles,q,out.numel(),0 if shifts.shape[0]==1 else shifts.stride(0),
        shifts.stride(1),shifts.stride(2),grid.box_size,256,
        num_warps=4,enable_fp_fusion=False)
    return out


def _validate_online_gpu(y,c,w,shifts):
    """One bounded input pass and one synchronization for all numeric checks."""
    block = 1024
    total = max(y.numel(),shifts.numel())
    valid = torch.empty((triton.cdiv(total,block),),device=y.device,dtype=torch.int32)
    yr,cr = y.real,c.real
    _polar_validate_kernel[(len(valid),)](yr,cr,w,shifts.contiguous(),valid,
        y.shape[1],y.shape[2],y.numel(),shifts.numel(),*yr.stride(),*cr.stride(),
        *w.stride(),c.is_complex(),block,num_warps=4)
    return bool(valid.all())


def _prepare_static_harmonics(b, matrix_dtype):
    """Prepack interleaved complex-output columns exactly once per model."""
    h,r,v = b.shape
    real_dtype = torch.float64 if matrix_dtype == torch.float64 else torch.float32
    br,bi = b.real.to(real_dtype),b.imag.to(real_dtype)
    compact = (b.is_cuda and triton is not None and matrix_dtype in
               (torch.float16,torch.bfloat16,torch.float32))
    if compact:
        # Realification signs/column swaps are applied when loading the GEMM
        # tile. Keep only one complex bank, with no duplicated four-block RHS.
        peak = torch.maximum(br.abs(),bi.abs()).amax(1)
        _,exponent = torch.frexp(peak)
        scale = torch.where(peak==0,torch.ones_like(peak),torch.ldexp(torch.ones_like(peak),exponent-1))
        if matrix_dtype != torch.bfloat16:
            scale = (scale/16384.).clamp_min(torch.finfo(torch.float32).tiny)
        packed = torch.view_as_real(b.to(torch.complex64).resolve_conj()).reshape(h,r,2*v)
        if matrix_dtype != torch.float32:
            packed = (packed/scale.repeat_interleave(2,-1)[:,None]).to(matrix_dtype)
            packed = torch.where(packed.abs()<torch.finfo(matrix_dtype).tiny,0.,packed)
            if matrix_dtype == torch.float16:
                scale = scale.masked_fill(peak == 0, torch.finfo(torch.float32).tiny)
        return {"packed":packed.contiguous(),"scale":scale,"views":v,"rings":r,"compact":True}
    # [Re A, Im A] @ [[Re B, Im B],[-Im B, Re B]].
    packed = torch.stack((torch.cat((br,-bi),dim=1),
                          torch.cat((bi,br),dim=1)),dim=-1).reshape(h,2*r,2*v)
    if matrix_dtype in (torch.float16,torch.bfloat16):
        # Scale per complex column over radial and component dimensions.
        peak = torch.maximum(br.abs(),bi.abs()).amax(1)
        _,exponent = torch.frexp(peak)
        scale = torch.where(peak==0,torch.ones_like(peak),torch.ldexp(torch.ones_like(peak),exponent-1))
        if matrix_dtype == torch.float16:
            scale = (scale/16384.).clamp_min(torch.finfo(torch.float32).tiny)
        packed = (packed/scale.repeat_interleave(2,-1)[:,None]).to(matrix_dtype)
        packed = torch.where(packed.abs()<torch.finfo(matrix_dtype).tiny,0.,packed)
    else:
        scale = None
    return {"packed":packed.contiguous(),"scale":scale,"views":v,"rings":r,"compact":False}


def _prepare_dynamic_harmonics(a, matrix_dtype):
    """Pack a particle harmonic bank once for reuse over all view tiles."""
    if a.is_cuda and matrix_dtype in (torch.float16,torch.bfloat16,torch.float32):
        a = a.to(torch.complex64)
    h,n,r = a.shape
    gpu_packed = (a.is_cuda and triton is not None and a.dtype == torch.complex64
                  and matrix_dtype in (torch.float16,torch.bfloat16,torch.float32))
    if matrix_dtype in (torch.float16,torch.bfloat16) or gpu_packed:
        if a.is_cuda and triton is not None and a.dtype == torch.complex64:
            packed = torch.empty((h,n,2*r),device=a.device,dtype=matrix_dtype)
            scales = torch.empty((h,n),device=a.device,dtype=torch.float32)
            ar = a.resolve_conj().real
            _polar_pack_complex_kernel[(h*n,)](ar,packed,scales,n,r,*ar.stride(),False,
                torch.finfo(matrix_dtype).tiny,1. if matrix_dtype==torch.bfloat16 else 16384.,triton.next_power_of_2(r))
        else:
            aa = torch.cat((a.real,a.imag),-1).float()
            scale = _power2_row_scale(aa,-1)
            if matrix_dtype == torch.float16:
                scale = (scale/16384.).clamp_min(torch.finfo(torch.float32).tiny)
                scale = scale.masked_fill((aa == 0).all(-1,keepdim=True), torch.finfo(torch.float32).tiny)
            packed = (aa/scale).to(matrix_dtype)
            packed = torch.where(packed.abs()<torch.finfo(matrix_dtype).tiny,0.,packed)
            scales = scale.squeeze(-1)
    else:
        dtype = torch.float64 if matrix_dtype == torch.float64 else torch.float32
        packed = torch.cat((a.real,a.imag),-1).to(dtype)
        scales = None
    return {"packed":packed,"scale":scales,"shape":(h,n,r)}


def _quadrant_coefficients(dynamic, bank, vlo, vhi, storage, *, shift_contiguous=False):
    """Write real/imag pairs directly in the input dtype of the angular dot.

    For FP16 the packed radial inputs are bounded by 2**15. For K=2*r
    terms a separable power-of-two divisor (2**15 max_h SA) *
    (ceil_pow2(K) max_h SB) bounds each output component by about 2**15.
    Both factors are constant across h, so restore them AFTER synthesis.
    Tiny components can underflow.
    FP32 with adjacent shifts isolates the effect of layout in Phase 1.
    """
    h,n,r = dynamic["shape"]
    if (storage not in ("fp16","fp32") or h != 64 or not bank.get("compact")
            or dynamic["packed"].dtype != torch.float16 or bank["packed"].dtype != torch.float16):
        raise ValueError("expected compact FP16 radial operands and fp16 or fp32 storage")
    v = vhi-vlo
    sa,sb = dynamic["scale"],bank["scale"]
    ra = rb = None
    if storage == "fp16":
        ra = sa.amax(0)*32768.
        rb = sb[:,vlo:vhi].amax(0)*triton.next_power_of_2(2*r)
    dtype = torch.float16 if storage == "fp16" else torch.float32
    shape = (h,v,2,n) if shift_contiguous else (h,n,v,2)
    out = torch.empty(shape,device=sa.device,dtype=dtype)
    bm,bn = (64,128) if n >= 64 else (16,64)
    _polar_static_mm_kernel[(triton.cdiv(n,bm),triton.cdiv(2*v,bn),h)](
        dynamic["packed"],bank["packed"],sa,sb,out,n,v,bank["views"],vlo,2*r,
        True,False,bm,bn,32,ra,rb,shift_contiguous,num_warps=4,num_stages=1)
    return out,ra,rb


def _static_harmonic_mm(a, bank, matrix_dtype, vlo=0, vhi=None):
    """One radial real GEMM against an immutable, view-sliceable bank."""
    dynamic = a if isinstance(a,dict) else _prepare_dynamic_harmonics(a,matrix_dtype)
    h,n,r = dynamic["shape"]
    packed,scales = dynamic["packed"],dynamic["scale"]
    vhi = bank["views"] if vhi is None else vhi
    v = vhi-vlo
    if bank.get("compact",False) or matrix_dtype in (torch.float16,torch.bfloat16):
        if packed.is_cuda and triton is not None:
            out = torch.empty((h,n,v),device=packed.device,dtype=torch.complex64)
            bm,bn = ((64,128) if matrix_dtype == torch.float16 else (64,64)) if n >= 64 else (16,64)
            _polar_static_mm_kernel[(triton.cdiv(n,bm),triton.cdiv(2*v,bn),h)](
                packed,bank["packed"],scales,bank["scale"],torch.view_as_real(out),
                n,v,bank["views"],vlo,2*r,bank.get("compact",False),
                matrix_dtype==torch.float32,bm,bn,32,num_warps=4,num_stages=1)
            return out
        product = _half_mm(packed,bank["packed"][...,2*vlo:2*vhi])
        product = (product*scales[...,None])*bank["scale"][:,None,vlo:vhi].repeat_interleave(2,-1)
    else:
        product = torch.bmm(packed,bank["packed"][...,2*vlo:2*vhi])
    return torch.view_as_complex(product.reshape(h,n,v,2).contiguous())


def _fused_dft_summary(coeff, energy, basis, topk, temperature, qlo, vlo, fullv, angles,
                       *, split_wmma=True, lse_only=False, stage_timings=None,
                       public_output=True,shift_log_prior=None,gumbel_seed=None,
                       full_pose_count=None, row_lse=None):
    from .distributed import PoseShardSummary
    n,q,v,h = coeff.shape
    if full_pose_count is None:
        full_pose_count = (qlo+q)*fullv*angles
    prior = energy if shift_log_prior is None else shift_log_prior
    pn,pq = (0,0) if shift_log_prior is None else shift_log_prior.stride()
    stochastic = gumbel_seed is not None
    seed = 0 if gumbel_seed is None else gumbel_seed
    # On gfx1201 the one-pass A=256 synthesis benefits from 32-row WMMA
    # tiles and contiguous harmonic loads; larger tiles spill registers.
    tuned_half = not split_wmma and angles == 256 and h == 64 and q*v >= 64
    bm = 32 if tuned_half else 16
    tiles = triton.cdiv(q*v,bm)
    width = 0 if lse_only else min(topk,q*v*angles)
    # Tiny banks require up to K angles from a single row, not K/(Q*V).
    rowk = min(angles,width) if q*v < topk else min(2,width)
    scores = torch.empty((n,q*v,rowk),device=coeff.device,dtype=torch.float32)
    ids = torch.empty_like(scores,dtype=torch.int32)
    z = torch.empty((n,q*v),device=coeff.device,dtype=torch.float32)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)] if stage_timings is not None else None
    kd = max(16,triton.next_power_of_2(2*h-1))
    if events:
        events[0].record()
    # Read harmonic-major contractions directly except for the measured
    # one-pass FP16 tile, where coalesced harmonic loads repay the transpose.
    # Unusual sliced inputs may also require a compact Q/V row layout first.
    if tuned_half or coeff.stride(1) != v*coeff.stride(2):
        coeff = coeff.contiguous()
    coeff = coeff.resolve_conj()
    sn,sr,sh = coeff.stride(0),coeff.stride(2),coeff.stride(3)
    c = torch.view_as_real(coeff)
    _polar_dft_topk_kernel[(n,tiles)](c,energy,basis,prior,
        scores,ids,z,n,q,v,h,angles,fullv,qlo,vlo,float(temperature),rowk,split_wmma,bm,
        kd,sn,sr,sh,shift_log_prior is not None,pn,pq,stochastic,seed,full_pose_count,
        num_warps=4,num_stages=1)
    if events:
        events[1].record()
    if row_lse is not None:
        row_lse.copy_(z.view(n,q,v))
    splits = min(32,max(8,triton.next_power_of_2(triton.cdiv(q*v,128)))) if q*v >= 64 else 1
    chunk = min(64,triton.next_power_of_2(triton.cdiv(q*v,splits)))
    # Each split streams compact rows, retaining only K scores in registers.
    ps = torch.empty((n,splits,width),device=coeff.device,dtype=torch.float32)
    pi = torch.empty_like(ps,dtype=torch.int32)
    pz = torch.empty((n,splits),device=coeff.device,dtype=torch.float32)
    bk = triton.next_power_of_2(max(1,width))
    _polar_split_reduce_kernel[(n,splits)](scores,ids,z,ps,pi,pz,q*v,rowk,width,
        splits,chunk,triton.next_power_of_2(chunk*rowk+bk),bk,num_warps=4)
    score_dtype = torch.float64 if public_output else torch.float32
    index_dtype = torch.int64 if public_output else torch.int32
    out = torch.empty((n,width),device=coeff.device,dtype=score_dtype)
    indices = torch.empty_like(out,dtype=index_dtype)
    lse = torch.empty((n,),device=coeff.device,dtype=score_dtype)
    refine = width > rowk and rowk == 2
    first_s = torch.empty_like(out,dtype=torch.float32) if refine else out
    first_i = torch.empty_like(indices,dtype=torch.int32) if refine else indices
    first_z = torch.empty_like(lse,dtype=torch.float32) if refine else lse
    _polar_summary_reduce_kernel[(n,)](ps,pi,pz,first_s,first_i,first_z,splits*width,splits,width,
        triton.next_power_of_2(max(1,splits*width)),triton.next_power_of_2(splits),num_warps=4)
    if refine:
        rs = torch.empty((n,(width+1)*width),device=coeff.device,dtype=torch.float32)
        ri = torch.empty_like(rs,dtype=torch.int32)
        _polar_refine_rows_kernel[(n,)](c,energy,basis,prior,first_s,first_i,rs,ri,
            q,v,h,angles,fullv,qlo,vlo,float(temperature),width,split_wmma,
            max(16,triton.next_power_of_2(width)),kd,sn,sr,sh,
            shift_log_prior is not None,pn,pq,stochastic,seed,full_pose_count,
            num_warps=4,num_stages=1)
        _polar_summary_reduce_kernel[(n,)](rs,ri,first_z,out,indices,lse,(width+1)*width,1,width,
            triton.next_power_of_2((width+1)*width),1,num_warps=4)
    if events:
        events[2].record()
        stage_timings.append(("dft_stage1_ms",events[0],events[1]))
        stage_timings.append(("flash_reduce_stage2_ms",events[1],events[2]))
    return PoseShardSummary(out,indices,lse) if public_output else (out,indices,lse)




def _half_mm(a, b):
    """FP16/BF16 operands, FP32 accumulation/output; prefer vendor BLAS.

    Recent PyTorch exposes FP32 output on mm/bmm. Older builds and devices
    retain the Triton route; pre-MFMA gfx9 devices use a portable FP32 GEMM.
    A half-output intermediate is never used, even on the fallback paths.
    """
    if a.dtype not in (torch.float16, torch.bfloat16) or b.dtype != a.dtype:
        raise ValueError("operands must share float16 or bfloat16 dtype")
    _pmod = sys.modules.get("triton_cryoem.polar_ring_fft")
    _vendor_cache = _pmod._VENDOR_HALF_MM_SUPPORT if _pmod is not None else {}
    _triton_mod = _pmod.triton if _pmod is not None else triton
    legacy_matrix = False
    if a.device.type == "cuda":
        properties = torch.cuda.get_device_properties(a.device)
        arch = getattr(properties, "gcnArchName", "").split(":")[0]
        legacy_matrix = (arch in ("gfx900", "gfx902", "gfx904", "gfx906", "gfx909")
                         or arch.startswith("gfx10"))
        if not torch.version.hip:
            major = getattr(properties,"major",0)
            legacy_matrix |= major < 7 or (a.dtype == torch.bfloat16 and major < 8)
        shape = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        m, k, n = a.shape[-2], a.shape[-1], b.shape[-1]
        aa = a.expand(*shape, m, k).contiguous().reshape(-1, m, k)
        bb = b.expand(*shape, k, n).contiguous().reshape(-1, k, n)
        key = (a.device.index, a.dtype, bool(shape))
        # ROCm 7.13 alpha gfx1201 hipBLASLt BF16 can hang indefinitely.
        # Always use the Triton BF16 route on ROCm, including opt-in tests.
        safe_vendor = not (torch.version.hip and a.dtype == torch.bfloat16)
        if not legacy_matrix and safe_vendor and _vendor_cache.get(key, True):
            try:
                out = (torch.bmm(aa, bb, out_dtype=torch.float32) if shape else
                       torch.mm(aa[0], bb[0], out_dtype=torch.float32))
                _vendor_cache[key] = True
                return out.reshape(*shape, m, n)
            except (TypeError, NotImplementedError):
                _vendor_cache[key] = False
            except RuntimeError as exc:
                # Do not hide allocation failures or invalid matrix arguments.
                if not any(word in str(exc).lower() for word in
                           ("not supported", "unsupported", "not implemented")):
                    raise
                _vendor_cache[key] = False
    if a.device.type == "cuda" and _triton_mod is not None and not legacy_matrix:
        out = torch.empty((len(aa), m, n), device=a.device, dtype=torch.float32)
        _polar_half_mm_kernel[(_triton_mod.cdiv(m, 32), _triton_mod.cdiv(n, 64), len(aa))](
            aa, bb, out, m, n, k, 32, 64, 32, num_warps=4)
        return out.reshape(*shape, m, n)
    # Accelerate uses a different reduction for one or a few rows. Keep
    # small particle batches on the same FP32 path as their larger peers.
    if (sys.platform == "darwin" and a.device.type == "cpu" and a.ndim == b.ndim == 2
            and 0 < len(a) < 16):
        return (F.pad(a.float(), (0, 0, 0, 16-len(a))) @ b.float())[:len(a)]
    # Never return a half-output GEMM: it can overflow before de-scaling.
    return a.float() @ b.float()


def _power2_row_scale(x, dim):
    peak = x.abs().amax(dim=dim, keepdim=True)
    _, exponent = torch.frexp(peak)
    scale = torch.ldexp(torch.ones_like(peak), exponent - 1)
    return torch.where(peak == 0, torch.ones_like(scale), scale)


def _scaled_mm(a, b, *, return_error_bounds=False, matrix_dtype=torch.float16):
    """Separately row/column-scaled FP16/BF16-input, FP32-output batched GEMM.

    ``a[...,M,K] @ b[...,K,J]`` accepts broadcast batch dimensions. Power-of-two
    scaling preserves the FP32 operands before quantization. Optional absolute
    bounds use measured FP16 input residual norms, Cauchy--Schwarz, and the
    standard FP32 ``gamma_(K+4)`` model (also allowing an FP32 direct rescore).
    The certificate concerns these supplied matrices, not prior interpolation,
    CTF evaluation, or physical-model errors. Underflow is included explicitly.
    """
    if a.ndim < 2 or b.ndim < 2 or a.shape[-1] != b.shape[-2]:
        raise ValueError("matrix operands must have compatible [...,M,K] and [...,K,J] shapes")
    if a.device != b.device or a.is_complex() or b.is_complex():
        raise ValueError("matrix operands must be real and on one device")
    if matrix_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("matrix_dtype must be float16 or bfloat16")
    a, b = a.float(), b.float()
    if not a.shape[-1] or not a.shape[-2] or not b.shape[-1]:
        raise ValueError("matrix dimensions must be nonempty")
    sa, sb = _power2_row_scale(a, -1), _power2_row_scale(b, -2)
    if matrix_dtype == torch.float16:
        # Use FP16's available exponent range: peak is in [2^14,2^15).
        # Normalizing to ~1 then flushing denormals can erase CTF-energy
        # products when the radial peaks of the two operands differ.
        sa = (sa/16384.).clamp_min(torch.finfo(torch.float32).tiny)
        sb = (sb/16384.).clamp_min(torch.finfo(torch.float32).tiny)
    ah, bh = (a / sa).to(matrix_dtype), (b / sb).to(matrix_dtype)
    # Make the result independent of device-specific FP16 denormal handling;
    # the actual residual norm below includes these explicitly flushed inputs.
    ah = torch.where(ah.abs() < torch.finfo(matrix_dtype).tiny, 0., ah)
    bh = torch.where(bh.abs() < torch.finfo(matrix_dtype).tiny, 0., bh)
    out = (_half_mm(ah, bh) * sa) * sb
    if not return_error_bounds:
        return out
    # These FP64 vector reductions are inexpensive compared with a second
    # dense matrix product. They measure actual quantization, including zeros
    # and subnormal inputs, instead of assuming independent rounding noise.
    aq, bq = ah.double() * sa.double(), bh.double() * sb.double()
    an = torch.linalg.vector_norm(a.double(), dim=-1, keepdim=True)
    bn = torch.linalg.vector_norm(b.double(), dim=-2, keepdim=True)
    en = torch.linalg.vector_norm(a.double() - aq, dim=-1, keepdim=True)
    fn = torch.linalg.vector_norm(b.double() - bq, dim=-2, keepdim=True)
    aqn = torch.linalg.vector_norm(aq, dim=-1, keepdim=True)
    bqn = torch.linalg.vector_norm(bq, dim=-2, keepdim=True)
    ku = (a.shape[-1] + 4) * 2.0 ** -24
    gamma = ku / (1 - ku) if ku < 1 else math.inf
    bound = en * bn + an * fn + en * fn + gamma * (aqn * bqn + an * bn)
    # Outward cushion for FP64 norm reduction and conversion to FP32.
    bound = bound * (1 + 64 * a.shape[-1] * 2.0 ** -52) + torch.finfo(torch.float32).tiny
    bound = bound.float()
    bound = torch.nextafter(bound, torch.full_like(bound, torch.inf))
    return out, bound


