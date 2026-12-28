"""Syllabus-based numerical methods. NumPy is used for arrays, eigenvectors and SVD."""
import numpy as np
import cmath

EPS = 1e-10

def rref(M):
    R = np.array(M, dtype=float).copy()
    row = 0
    pivots = []
    for col in range(R.shape[1]):
        if row == R.shape[0]: break
        p = row + np.argmax(abs(R[row:, col]))
        if abs(R[p, col]) < EPS: continue
        R[[row, p]] = R[[p, row]]
        R[row] /= R[row, col]
        for i in range(R.shape[0]):
            if i != row: R[i] -= R[i, col] * R[row]
        pivots.append(col)
        row += 1
    R[abs(R) < EPS] = 0
    return R, pivots

def gauss(A, b):
    M = np.column_stack((A, b)).astype(float)
    n = len(b)
    for k in range(n):
        p = k + np.argmax(abs(M[k:, k]))
        if abs(M[p,k]) < EPS: raise ValueError("Singular matrix")
        M[[k,p]] = M[[p,k]]
        for i in range(k+1,n):
            M[i] -= M[i,k] / M[k,k] * M[k]
    x = np.zeros(n)
    for i in range(n-1,-1,-1):
        x[i] = (M[i,-1] - M[i,i+1:n] @ x[i+1:]) / M[i,i]
    return x

def lu(A,b):
    U = np.array(A,float).copy(); n=len(b)
    P = np.eye(n); L = np.eye(n)
    for k in range(n):
        p = k + np.argmax(abs(U[k:,k]))
        if abs(U[p,k]) < EPS: raise ValueError("Singular matrix")
        U[[p,k]] = U[[k,p]]; P[[p,k]]=P[[k,p]]
        L[[p,k],:k] = L[[k,p],:k]
        for i in range(k+1,n):
            L[i,k] = U[i,k]/U[k,k]
            U[i] -= L[i,k]*U[k]
    y=np.zeros(n); x=np.zeros(n); pb=P@b
    for i in range(n): y[i]=pb[i]-L[i,:i]@y[:i]
    for i in range(n-1,-1,-1): x[i]=(y[i]-U[i,i+1:]@x[i+1:])/U[i,i]
    return x,L,U,P

def iterative(A,b,seidel=False,max_iter=100):
    x=np.zeros(len(b))
    if np.any(np.abs(np.diag(A)) < EPS): return None,0,"Zero diagonal"
    for step in range(1,max_iter+1):
        old=x.copy()
        for i in range(len(b)):
            values=x if seidel else old
            x[i]=(b[i]-(A[i,:i]@values[:i]+A[i,i+1:]@values[i+1:]))/A[i,i]
        if not np.all(np.isfinite(x)) or np.max(abs(x))>1e10:
            return None,step,"Diverged"
        if np.max(abs(A@x-b)) < 1e-8: return x,step,"Converged"
    return None,max_iter,"Not converged"

def fmt_complex(z):
    z=complex(z)
    if abs(z.imag)<1e-9: return f"{z.real:.6g}"
    return f"{z.real:.6g}{z.imag:+.6g}i"

def analyze(A):
    A=np.asarray(A,dtype=float)
    a,b,c,d=A.ravel()
    det=a*d-b*c; tr=a+d
    R,piv=rref(A); rank=len(piv)
    null=[]
    for j in range(2):
        if j not in piv:
            v=np.zeros(2); v[j]=1
            for k,p in enumerate(piv): v[p]=-R[k,j]
            null.append(v.tolist())
    rootdisc=cmath.sqrt(tr**2-4*det)
    roots=[(tr+rootdisc)/2,(tr-rootdisc)/2]
    eigenvalues,eigenvectors=np.linalg.eig(A)
    eigs=[{"value":fmt_complex(z),"vector":[fmt_complex(v) for v in eigenvectors[:,i]],
           "residual":float(np.linalg.norm(A@eigenvectors[:,i]-z*eigenvectors[:,i]))}
          for i,z in enumerate(eigenvalues)]
    data={"det":float(det),"trace":float(tr),"rank":rank,"nullity":2-rank,
          "rref":R.tolist(),"basis":[A[:,j].tolist() for j in piv],"null_basis":null,
          "roots":[fmt_complex(z) for z in roots],"sum":fmt_complex(sum(roots)),
          "product":fmt_complex(roots[0]*roots[1]),"eigs":eigs,
          "polynomial":[1,float(-tr),float(det)],
          "shifted":[1,float(-tr-2),float(1+tr+det)],
          "shifted_roots":[fmt_complex(z+1) for z in roots],
          "reciprocal":bool(abs(det-1)<EPS),
          "root_residual":[float(abs(z*z-tr*z+det)) for z in roots],
          "inverse":None,"recoveries":[]}
    x=np.array([2.,3.]); B=A@x
    data.update({"original":x.tolist(),"mapped":B.tolist()})
    if abs(det)>EPS and rank==2:
        inv=np.array([[d,-b],[-c,a]])/det
        data["inverse"]=inv.tolist()
        data["inverse_error"]=float(np.max(abs(A@inv-np.eye(2))))
        sol,L,U,P=lu(A,B)
        G,_=rref(np.column_stack((A,B)))
        for name,v in [("Gaussian elimination",gauss(A,B)),("Gauss-Jordan",G[:,-1]),("LU decomposition",sol)]:
            data["recoveries"].append({"method":name,"value":v.tolist(),"residual":float(np.linalg.norm(A@v-B)),"status":"Solved"})
        data["lu"]={"L":L.tolist(),"U":U.tolist(),"P":P.tolist(),"error":float(np.linalg.norm(P@A-L@U))}
        for name,gs in [("Jacobi",False),("Gauss-Seidel",True)]:
            v,steps,status=iterative(A,B,gs)
            data["recoveries"].append({"method":name,"value":None if v is None else v.tolist(),"residual":None if v is None else float(np.linalg.norm(A@v-B)),"status":status,"iterations":steps})
    return data

def transform(pixels,A):
    """Inverse mapping on fixed canvas, centered coordinates; nearest neighbour.
    Supports both 2D grayscale (h, w) and 3D color (h, w, c) arrays."""
    A=np.asarray(A,float); h,w=pixels.shape[:2]
    a,b,c,d=A.ravel(); det=a*d-b*c
    if abs(det)<EPS: return None
    inv=np.array([[d,-b],[-c,a]])/det
    y,x=np.indices((h,w)); cx=(w-1)/2; cy=(h-1)/2
    q=inv@np.stack([x.ravel()-cx,cy-y.ravel()])
    sx=np.rint(q[0]+cx).astype(int); sy=np.rint(cy-q[1]).astype(int)
    valid=(sx>=0)&(sx<w)&(sy>=0)&(sy<h)
    if pixels.ndim==3:
        out=np.zeros((h*w,pixels.shape[2]),dtype=np.uint8)
        out[valid]=pixels[sy[valid],sx[valid]]
        return out.reshape(h,w,pixels.shape[2])
    out=np.zeros(h*w,dtype=np.uint8); out[valid]=pixels[sy[valid],sx[valid]]
    return out.reshape(h,w)

def compress(pixels,k,decomposition=None):
    U,s,Vt=np.linalg.svd(pixels.astype(float),full_matrices=False) if decomposition is None else decomposition
    k=max(1,min(int(k),len(s)))
    # Reconstruct using the first k outer products, rather than a black-box compressor.
    reconstruction=(U[:,:k]*s[:k])@Vt[:k,:]
    preview=np.clip(np.rint(reconstruction),0,255).astype(np.uint8)
    h,w=pixels.shape
    return preview,{"k":k,"max_rank":len(s),"original_values":h*w,"factor_values":k*(h+w+1),
        "reduction":100*(1-k*(h+w+1)/(h*w)),
        "mse":float(np.mean((pixels.astype(float)-preview.astype(float))**2)),
        "energy":float(100*np.sum(s[:k]**2)/np.sum(s**2)) if np.sum(s**2)>0 else 100.,
        "singular_values":s[:min(50,len(s))].tolist()}

def compress_color(rgb_pixels,k,decompositions=None):
    """Apply rank-k SVD reconstruction to each RGB channel independently."""
    channels=[]
    for i in range(rgb_pixels.shape[2]):
        ch=rgb_pixels[:,:,i]
        decomp=None if decompositions is None else decompositions[i]
        U,s,Vt=np.linalg.svd(ch.astype(float),full_matrices=False) if decomp is None else decomp
        kk=max(1,min(int(k),len(s)))
        rec=(U[:,:kk]*s[:kk])@Vt[:kk,:]
        channels.append(np.clip(np.rint(rec),0,255).astype(np.uint8))
    return np.stack(channels,axis=2)
