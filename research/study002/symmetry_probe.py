"""Independent numerical check of a candidate Cartesian moment block; not a trained model."""
import numpy as np
import json
rng = np.random.default_rng(42)

def block(x, z, batch):
    n=len(z)
    i,j=np.where((batch[:,None]==batch[None,:]) & (~np.eye(n,dtype=bool)))
    r=x[j]-x[i]
    d=np.linalg.norm(r,axis=-1)
    u=r/np.maximum(d[:,None],1e-12)
    # Smooth cutoff; multiply all message paths by it.
    w=np.where(d<3.,.5*(1+np.cos(np.pi*d/3.)),0.) * (1+z[j]/10.)
    v=np.zeros((n,3),dtype=x.dtype)
    q=np.zeros((n,3,3),dtype=x.dtype)
    s=np.zeros(n,dtype=x.dtype)
    np.add.at(v,i,w[:,None]*u)
    np.add.at(q,i,w[:,None,None]*(u[:,:,None]*u[:,None,:] - np.sum(u*u,axis=1)[:,None,None]*np.eye(3,dtype=x.dtype)/3))
    np.add.at(s,i,w)
    scalar=s+np.sum(v*v,axis=1)+np.sum(q*q,axis=(1,2))+np.einsum('ni,nij,nj->n',v,q,v)
    return scalar,v,q

def run(dtype):
    errors={k:0. for k in ('scalar_rotation','vector_rotation','tensor_rotation','scalar_reflection','vector_reflection','tensor_reflection','scalar_translation','permutation','trace','batch_isolation','coincident_finite')}
    for _ in range(100):
        x=rng.normal(size=(11,3)).astype(dtype); z=rng.integers(1,10,11); batch=np.array([0]*5+[1]*6)
        s,v,q=block(x,z,batch)
        def record(k,a,b): errors[k]=max(errors[k],float(np.max(np.abs(a-b))))
        for name,det in [('rotation',1),('reflection',-1)]:
            R,_=np.linalg.qr(rng.normal(size=(3,3)))
            R[:,0]*=det*np.linalg.det(R); R=R.astype(dtype)
            a,b,c=block(x@R.T,z,batch)
            record('scalar_'+name,a,s); record('vector_'+name,b,v@R.T); record('tensor_'+name,c,R@q@R.T)
        a,_,_=block(x+np.array([3,-2,1],dtype=dtype),z,batch); record('scalar_translation',a,s)
        p=rng.permutation(len(z)); a,b,c=block(x[p],z[p],batch[p]); record('permutation',a,s[p]); record('permutation',b,v[p]); record('permutation',c,q[p])
        record('trace',np.trace(q,axis1=-2,axis2=-1),0.)
        a,b,c=block(x[:5],z[:5],batch[:5]); record('batch_isolation',a,s[:5]); record('batch_isolation',b,v[:5]); record('batch_isolation',c,q[:5])
        x[0]=x[1]; a,b,c=block(x,z,batch); errors['coincident_finite']+=int(not all(np.isfinite(t).all() for t in (a,b,c)))
    return errors
if __name__=='__main__':
    result={'trials_per_dtype':100,'seed':42,'numpy':np.__version__,'float64':run(np.float64),'float32':run(np.float32)}
    print(json.dumps(result,indent=2)); assert max(result['float64'].values())<1e-10; assert max(result['float32'].values())<1e-4
