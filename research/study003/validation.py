"""GeoMol-AI research probe 003: positional split audit and differentiable moment layer.
Synthetic validation only; not a QM9 benchmark. Independent prototype.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn


def split_indices(n, train, val, seed, legacy=False):
    if not 0 < train < train + val < n:
        raise ValueError('invalid split sizes')
    rng = np.random.RandomState(seed) if legacy else np.random.default_rng(seed)
    p = rng.permutation(n).astype('<i8')
    parts = dict(train=p[:train], val=p[train:train+val], test=p[train+val:])
    assert np.array_equal(np.sort(np.concatenate(list(parts.values()))), np.arange(n))
    return parts


def digest(x):
    return hashlib.sha256(np.asarray(x, dtype='<i8').tobytes()).hexdigest()


def standardize_train(y, train):
    mu = y[train].mean(axis=0)
    std = y[train].std(axis=0)
    return mu, np.where(std > 0, std, 1.)


def aggregate(x, index, n):
    return x.new_zeros((n, *x.shape[1:])).index_add(0, index, x)


class MomentProbe(nn.Module):
    """Fixed-coordinate learnable scalar/Cartesian moment prototype; dense candidate pairs."""
    def __init__(self, width=16, cutoff=3.0):
        super().__init__()
        self.cutoff = cutoff
        self.embed = nn.Embedding(10, width)
        self.gate = nn.Sequential(nn.Linear(2*width+1, width), nn.SiLU(), nn.Linear(width, width))
        self.update = nn.Sequential(nn.Linear(5*width, width), nn.SiLU(), nn.Linear(width, width))
        self.head = nn.Linear(width, 1)

    def forward(self, z, pos, batch):
        h = self.embed(z)
        same = batch[:, None] == batch[None, :]
        i, j = (same & ~torch.eye(len(z), dtype=torch.bool, device=z.device)).nonzero(as_tuple=True)
        r = pos[j] - pos[i]
        # Smooth regularization avoids singular derivatives at coincidence.
        d = (r.square().sum(-1) + 1e-12).sqrt()
        u = r / d[:, None]
        c = 0.5 * (1 + torch.cos(torch.pi * (d/self.cutoff).clamp(max=1)))
        w = c[:, None] * self.gate(torch.cat([h[i], h[j], d[:, None]], -1))
        eye = torch.eye(3, dtype=pos.dtype, device=pos.device)
        q = u[:, :, None]*u[:, None, :] - u.square().sum(-1)[:,None,None]*eye/3
        s = aggregate(w, i, len(z))
        v = aggregate(w[:,:,None]*u[:,None,:], i, len(z))
        t = aggregate(w[:,:,None,None]*q[:,None,:,:], i, len(z))
        contractions = [v.square().sum(-1), t.square().sum((-1,-2)), torch.einsum('nci,ncij,ncj->nc',v,t,v)]
        h = h + self.update(torch.cat([h,s,*contractions], -1))
        out = aggregate(self.head(h), batch, int(batch.max())+1)
        return out, v, t


def run():
    specs = {'t036_positions':(21800,17440,2180,420,False), 'dimenet_positions':(130831,110000,10000,42,True), 'gotennet_default_positions':(130831,110000,10000,1,False)}
    splits = {k:split_indices(*v) for k,v in specs.items()}
    info = {k:{p:{'size':len(x),'sha256':digest(x)} for p,x in v.items()} for k,v in splits.items()}
    d,g=splits['dimenet_positions'],splits['gotennet_default_positions']
    overlap={a:{b:int(np.intersect1d(x,y).size) for b,y in g.items()} for a,x in d.items()}
    # No assumption of identical dataset ordering: these are positional overlaps only.
    y=np.arange(100,dtype=float).reshape(50,2); tr=np.arange(30)
    mean,std=standardize_train(y,tr); y[30:]+=1e6
    mean2,std2=standardize_train(y,tr)
    assert np.array_equal(mean,mean2) and np.array_equal(std,std2)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    results={}
    for dtype,tol in [(torch.float64,1e-9),(torch.float32,2e-5)]:
        model=MomentProbe().to(dtype)
        maxima={k:0. for k in ['scalar','vector','tensor','gradient','permutation','batch_isolation','trace']}
        def check(k,a,b):
            e=float((a-b).detach().abs().max()); maxima[k]=max(maxima[k],e)
            torch.testing.assert_close(a,b,atol=tol,rtol=tol)
        for trial in range(20):
            z=torch.tensor([6,1,8,7,1,6,9,1,1]); batch=torch.tensor([0]*4+[1]*5)
            x=torch.randn(9,3,dtype=dtype,requires_grad=True)
            p,v,q=model(z,x,batch); grad=torch.autograd.grad(p.sum(),x)[0]
            R,_=torch.linalg.qr(torch.randn(3,3,dtype=dtype))
            if (torch.linalg.det(R)>0) != (trial%2==0): R[:,0]*=-1
            xx=(x.detach()@R.T+torch.randn(3,dtype=dtype)).requires_grad_()
            pp,vv,qq=model(z,xx,batch); gg=torch.autograd.grad(pp.sum(),xx)[0]
            check('scalar',pp,p); check('vector',vv,v@R.T); check('tensor',qq,R@q@R.T); check('gradient',gg,grad@R.T)
            perm=torch.randperm(len(z)); p2,v2,q2=model(z[perm],x[perm],batch[perm]); check('permutation',p2,p); check('permutation',v2,v[perm]); check('permutation',q2,q[perm])
            check('batch_isolation',model(z[:4],x[:4],batch[:4])[0],p[:1]); check('trace',q.diagonal(dim1=-2,dim2=-1).sum(-1),torch.zeros_like(q[...,0,0]))
        x=torch.zeros(3,3,dtype=dtype,requires_grad=True); p,*_=model(torch.tensor([6,1,1]),x,torch.zeros(3,dtype=torch.long)); assert torch.isfinite(torch.autograd.grad(p.sum(),x)[0]).all()
        # Test that optimizer can fit a single synthetic minibatch; not generalization.
        x=torch.randn(9,3,dtype=dtype); z=torch.tensor([6,1,8,7,1,6,9,1,1]); b=torch.tensor([0]*4+[1]*5); target=torch.tensor([[2.],[-1.]],dtype=dtype)
        opt=torch.optim.Adam(model.parameters(),lr=0.005)
        losses=[]
        for _ in range(100):
            opt.zero_grad(); loss=(model(z,x,b)[0]-target).square().mean(); losses.append(float(loss.detach())); loss.backward(); opt.step()
        assert losses[-1]<losses[0]*0.1
        results[str(dtype)]={'max_absolute_errors':maxima,'trials':20,'single_batch_initial_mse':losses[0],'single_batch_final_mse':losses[-1],'coincident_gradients_finite':True}
    out={'scope':'synthetic tests; positional index arrays only; QM9 not loaded','numpy':np.__version__,'torch':torch.__version__,'split_hashes':info,'positional_overlap_dimenet_rows_gotennet_columns':overlap,'train_only_normalization_probe':'passed','learned_moment_probe':results}
    Path(__file__).with_name('results.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))

if __name__=='__main__': run()
