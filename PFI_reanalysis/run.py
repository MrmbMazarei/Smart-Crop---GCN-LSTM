"""Run with Python, torch, openpyxl, pandas, numpy and matplotlib from the project."""
from pathlib import Path
import numpy as np, pandas as pd, openpyxl, torch
from torch import nn
out=Path(__file__).resolve().parent
root=out.parent
torch.set_num_threads(3)
torch.use_deterministic_algorithms(True)
regions='NE NM NW SE SM SW'.split()
names=['Precipitation','Surface pressure','Longwave radiation','Shortwave radiation','Skin temperature','Eastward wind','Northward wind','Depth to saturated layer','Groundwater head','Saturated layer thickness','Water content']
def sheet(f,skip=0):
    w=openpyxl.load_workbook(f,read_only=True,data_only=True)
    a=np.array(list(w.active.values)[skip:],float)
    w.close()
    return a
a=sheet(root/'SC1/ERA5_Land_Hist.xlsx')
b=sheet(root/'Partial dependencies/Final_Modeling_ERA5/ERA5_Land_Hist.xlsx')
assert a.shape==(690,98) and np.allclose(a[:,8:],b)
obs=sheet(root/'Observational Yielding_to_GIS.xlsx',1)
xy=obs[:,:2].reshape(6,115,2)
y=obs[:,2:8].reshape(6,115,6)
assert np.allclose(y[y>0],a[:,-6:].T.reshape(6,6,115).transpose(0,2,1)[y>0])
# predictor rows are woreda-major, target workbook is already woreda x year
weather=b[:,:84].reshape(115,6,7,6,2).transpose(3,0,1,2,4)
hydro=a[:,:8].reshape(115,6,4,2)
assert np.allclose(hydro,hydro[:1])
for i,key in enumerate(['Depth','Head','Thikness','Water_Content']):
    q=sheet(root.parent/f'GCN_LSTM/2_Scenario_1/MOdflow_output/{key}_StartMonth6.xlsx')
    assert np.allclose(hydro[:,:,i],q.reshape(115,6,2))
# Validate annual mean and June columns against monthly source files where present.
checks=[]
for j,key in enumerate(['Total_precipitation_','Surface_pressure_','Long_wave_','Short_wave_','Skin_temperature_','U10','V10']):
    for r,reg in enumerate(regions):
        f=root.parent/f'ERA5-Land/{key}{reg}_Ethiopia.xlsx'
        if not f.exists(): f=root.parent/'Bias_Correction'/'Historical'/f.name
        w=openpyxl.load_workbook(f,read_only=True)
        rows=list(w.active.values)[1:];w.close()
        assert [(t[0].year,t[0].month) for t in rows]==[(2008+i//12,i%12+1) for i in range(72)]
        v=np.array([row[1:] for row in rows],float).reshape(6,12,115)
        ref=np.stack([v.mean(1).T,v[:,5].T],-1)
        checks.append([reg,key,np.allclose(ref,weather[r,:,:,j])])
print('Source checks',len(checks),[c for c in checks if not c[-1]])
assert len(checks)==42 and all(c[-1] for c in checks)
X=np.concatenate([weather,np.broadcast_to(hydro,(6,*hydro.shape))],3)
assert np.isfinite(X).all() and np.isfinite(xy).all()
# Geographic graph per region. Four nearest neighbors, symmetric edges and self loops.
p=xy.copy();p[:,:,1]*=np.cos(np.deg2rad(xy[:,:,0].mean()))
d=((p[:,:,None]-p[:,None])**2).sum(-1)
adj=np.zeros_like(d)
np.put_along_axis(adj,d.argsort(-1)[:,:,:5],1,axis=-1)
adj=np.maximum(adj,adj.transpose(0,2,1))
A=torch.tensor(adj/adj.sum(2,keepdims=True),dtype=torch.float32)
class Net(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.gc=nn.Linear(n*4,16)
        self.lstm=nn.LSTM(16,16,batch_first=True)
        self.head=nn.Linear(16,1)
    def forward(self,x,g):
        batch,n,t=x.shape[:3]
        u=x.flatten(3)
        h=(g@u.flatten(2)).reshape_as(u)
        z=torch.relu(self.gc(torch.cat([u,h],-1)))
        return self.head(self.lstm(z.reshape(batch*n,t,-1))[0]).reshape(batch,n,t)
def fit(x,train,seed,epochs,validation=None):
    tr=x[train]
    Z=torch.Tensor((x-tr.mean((0,1,2)))/tr.std((0,1,2)))
    mask=y[train]>0
    mu=y[train][mask].mean();sd=y[train][mask].std()
    target=torch.Tensor((y[train]-mu)/sd)
    torch.manual_seed(seed)
    model=Net(x.shape[3])
    opt=torch.optim.AdamW(model.parameters(),lr=.008)
    errors=[]
    for epoch in range(epochs):
        opt.zero_grad()
        loss=(model(Z[train],A[train])[mask]-target[mask]).square().mean()
        loss.backward()
        opt.step()
        if validation is not None:
            v=validation
            with torch.no_grad():
                err=model(Z[v:v+1],A[v:v+1])[0].numpy()*sd+mu-y[v]
                errors.append((err[y[v]>0]**2).sum())
    model.eval()
    return model,Z,errors
records=[];preds=[];selection=[]
for r,reg in enumerate(regions):
    train=np.arange(6)!=r
    mask=y[train]>0
    test=y[r]>0
    mu=y[train][mask].mean();sd=y[train][mask].std()
    target=torch.Tensor((y[train]-mu)/sd)
    for n,case in [(7,'ERA5'),(11,'ERA5-MODFLOW')]:
        x=X[:,:,:,:n]
        scores=[]
        for v in np.where(train)[0]:
            inner=train.copy();inner[v]=False
            scores.append(fit(x,inner,500+v,60,v)[2])
        risk=np.sum(scores,axis=0)/mask.sum()
        epochs=int(np.argmin(risk))+1
        selection.append([case,reg,epochs,risk.min()**.5])
        ensemble=[fit(x,train,seed,epochs) for seed in (231,732,1451,2307,3131)]
        Z=ensemble[0][1]
        with torch.no_grad():
            def predict(z):
                return np.mean([m(z,A[r:r+1]).numpy().astype(float)*sd+mu for m,_,_ in ensemble],axis=0)
            base=predict(Z[r:r+1])[0]
            mse=np.mean((base[test]-y[r][test])**2)
            print(reg,case,test.sum(),np.sqrt(mse))
            for i,t in zip(*np.where(test)):
                preds.append([case,reg,i+1,2008+t,y[r,i,t],base[i,t],mu])
            rng=np.random.default_rng(945+r)
            # Matched shuffles across predictors and cases; preserve spatial fields
            # for shared hydro inputs and keep both summaries of a variable paired.
            ii=np.stack([rng.permutation(115) for _ in range(50)])
            tt=np.stack([rng.permutation(6) for _ in range(50)])
            for j in range(n):
                z=Z[r:r+1].repeat(50,1,1,1,1)
                z[:,:,:,j]=Z[r,ii[:,:,None],tt[:,None,:],j]
                delta=((predict(z)[:,test]-y[r][test])**2).mean(1)-mse
                for k,value in enumerate(delta):
                    records.append([case,reg,names[j],k+1,test.sum(),mse,value])
pd.DataFrame(preds,columns=['case','region','woreda_in_region','year','observed','predicted','train_mean']).to_csv(out/'predictions.csv',index=False)
pd.DataFrame(records,columns=['case','region','feature','repeat','N','MSE','delta']).to_csv(out/'repeats.csv',index=False)

pd.DataFrame(selection,columns=['case','region','epochs','inner_RMSE']).to_csv(out/'selection.csv',index=False)
