"""Fixed identity-reader coordinates and bias-preserving carrier risk."""
import numpy as np

def identity_coordinates(projection,alpha,beta):
    return (np.asarray(projection,dtype=np.float64)-np.asarray(beta))/np.asarray(alpha)

def deployment_error(source,observed,alpha,beta):
    return identity_coordinates(observed,alpha,beta)-np.asarray(source,dtype=np.float64)

def rank_deployment(source,observations,alpha,beta,q,allowed,count=144):
    # Selection touches allowed conditions only. Eligibility never uses held-out data.
    costs=np.asarray(q)*np.max(np.stack([np.mean(deployment_error(source,observations[a],alpha,beta)**2,axis=0) for a in allowed]),axis=0)
    valid=np.flatnonzero(np.isfinite(q)&(q>0)&np.isfinite(alpha)&(np.abs(alpha)>1e-8)&(np.std(source,axis=0,ddof=1)>1e-8)&np.isfinite(costs))
    if len(valid)<count:raise ValueError('insufficient valid carriers')
    return valid[np.argsort(costs[valid],kind='stable')][:count],costs
