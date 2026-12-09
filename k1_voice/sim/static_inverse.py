"""Bounded inverse of the measured planar velocity response, frozen calibration artifact as input."""
import math
import numpy as np
class StaticInverse:
    def __init__(self,model):
        self.x=np.array(model['x'],float);self.y=np.array(model['y'],float)
        self.grid=np.array(model['grid'],float)
        assert self.grid.shape==(2,len(self.x),len(self.y),6)
    @staticmethod
    def bounds(v,axis):
        if v<axis[0]-1e-8 or v>axis[-1]+1e-8:return ()
        if v>=axis[-1]:return ((len(axis)-1,1.),)
        i=max(0,int(np.searchsorted(axis,v,'right'))-1);a=(v-axis[i])/(axis[i+1]-axis[i])
        return tuple((j,f) for j,f in [(i,1.-a),(i+1,a)] if f>1e-8)
    def predict(self,c):
        xx=self.bounds(c[0],self.x);yy=self.bounds(c[1],self.y)
        if not xx or not yy:return None
        est=np.zeros((2,5))
        for i,w in xx:
            for j,u in yy:
                z=self.grid[:,i,j]
                if not np.all(z[:,5]==1):return None
                est+=z[:,:5]*(w*u)
        return est
    def command(self,vx,vy,omega=0.):
        request=np.array([vx,vy],float);base=self.predict(request);norm=np.linalg.norm(request)
        if omega or not norm or base is None:return float(vx),float(vy),float(omega)
        error=np.max(np.linalg.norm(base[:,:2]-request,axis=1))
        best=error;selected=request
        # Effects of a fixed local control change are assessed at both identification initializations.
        moves=[np.array([0.]) if x==0 else np.linspace(-.065,.065,21) for x in request]
        for dx in moves[0]:
            for dy in moves[1]:
                delta=np.array([dx,dy]);action=request+delta
                if np.any(request*action<0) or np.any((request!=0)&(np.abs(action)<1e-5)):continue
                if np.dot(request,action)<norm*np.linalg.norm(action)*math.cos(math.radians(12)):continue
                pred=self.predict(action)
                if pred is None:continue
                if np.any(pred[:,2:]-base[:,2:]>[.02001,.50001,.01001]):continue
                risk=np.max(np.linalg.norm(pred[:,:2]-request,axis=1))+.55*np.dot(delta,delta)
                if risk<best-1e-9:best=risk;selected=action
        if best>error-.008:return float(vx),float(vy),0.
        return float(selected[0]),float(selected[1]),0.
