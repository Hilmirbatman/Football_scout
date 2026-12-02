"""Own hybrid similarity search: weighted MinHash + hyperplane LSH + exact reranking.

No market values or future outcomes enter the representation. A training/reference
frame fixes continuous-feature scaling. Action-zone counts retain frequency via
replicated tokens, whose ordinary set Jaccard equals weighted Jaccard of counts.
"""
from collections import defaultdict
import numpy as np
from scipy.spatial.distance import cdist

RATIOS=['pass_accuracy','avg_pass_length_m','shots_on_target_share','avg_shot_distance_m',
        'dribbles_won_share','tackles_won_share','aerials_won_share','avg_carry_length_m','avg_x','avg_y']


class Representation:
    def __init__(self, reference, cap=50):
        self.cols=[c for c in reference if (c.endswith('_p90') and not c.startswith('xt_')) or c in RATIOS]
        self.tokens=sorted(c for c in reference if c.startswith('tok:'))
        self.mean=reference[self.cols].mean().fillna(0).to_numpy()
        self.sd=reference[self.cols].std(ddof=0).replace(0,1).fillna(1).to_numpy()
        self.cap=cap

    def transform(self, frame):
        z=np.nan_to_num((frame[self.cols].to_numpy(dtype=float)-self.mean)/self.sd)
        z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
        counts=np.rint(np.nan_to_num(frame[self.tokens].to_numpy(dtype=float))*10).clip(0,self.cap)
        return z.astype(np.float32),counts.astype(np.uint8)


def similarities(U,C,V,D):
    """Cosine, weighted Jaccard and their fixed equal-weight combination."""
    cosine=U @ V.T
    totals=C.sum(1,dtype=float)[:,None]+D.sum(1,dtype=float)[None,:]
    distance=cdist(C,D,metric='cityblock')
    union=totals+distance
    jaccard=np.divide(totals-distance,union,out=np.ones_like(union),where=union>0)
    return cosine,jaccard,.5*cosine+.5*jaccard


def top_indices(scores,k=10):
    # Stable index tie-breaker, also used in exact/approximate comparisons.
    return np.argsort(-scores,kind='stable')[:min(k,len(scores))]


class HybridLSH:
    def __init__(self,U,C,cosine_bands=24,cosine_rows=10,minhash_bands=24,minhash_rows=4,seed=41):
        self.U,self.C=U,C
        self.cb,self.cr,self.mb,self.mr=cosine_bands,cosine_rows,minhash_bands,minhash_rows
        self.cap=50
        rng=np.random.default_rng(seed)
        self.planes=rng.normal(size=(U.shape[1],self.cb*self.cr)).astype(np.float32)
        nh=self.mb*self.mr; prime=4294967311
        a=rng.integers(1,prime,nh,dtype=np.int64)
        b=rng.integers(0,prime,nh,dtype=np.int64)
        # Prefix minima avoid constructing each expanded token set explicitly.
        tokens=np.arange(C.shape[1]*self.cap,dtype=np.int64).reshape(C.shape[1],self.cap)
        hashes=(a[:,None,None]*tokens[None,:,:]+b[:,None,None])%prime
        prefix=np.minimum.accumulate(hashes,axis=2)
        self.prefix=np.concatenate([np.full((nh,C.shape[1],1),prime,dtype=np.int64),prefix],axis=2)
        self.keys=self.hashes(U,C)
        self.buckets=[]
        for band in self.keys:
            bucket=defaultdict(list)
            for i,row in enumerate(band): bucket[row.tobytes()].append(i)
            self.buckets.append({k:np.asarray(v,dtype=np.int32) for k,v in bucket.items()})

    def hashes(self,U,C):
        bits=(U@self.planes)>=0
        power=(1<<np.arange(self.cr,dtype=np.int64))
        keys=[(bits[:,j*self.cr:(j+1)*self.cr]@power).reshape(-1,1) for j in range(self.cb)]
        features=np.arange(C.shape[1])[None,:]
        sig=np.empty((len(C),self.mb*self.mr),dtype=np.int64)
        for h in range(sig.shape[1]): sig[:,h]=self.prefix[h,features,C].min(axis=1)
        keys += [sig[:,j*self.mr:(j+1)*self.mr] for j in range(self.mb)]
        return keys

    def candidates(self,u,c):
        bands=self.hashes(u.reshape(1,-1),c.reshape(1,-1))
        hits=[bucket.get(band[0].tobytes(),np.array([],dtype=np.int32))
              for bucket,band in zip(self.buckets,bands)]
        return np.unique(np.concatenate(hits))

    def query(self,u,c,k=10,allowed=None):
        ix=self.candidates(u,c)
        if allowed is not None: ix=ix[allowed[ix]]
        if not len(ix): return ix,np.array([]),0
        score=similarities(u[None,:],c[None,:],self.U[ix],self.C[ix])[2][0]
        order=top_indices(score,k)
        return ix[order],score[order],len(ix)
