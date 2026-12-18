from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
p,d,e=[pd.read_csv(out/(s+'.csv')) for s in ['predictions','repeats','selection']]
assert len(d)==5400 and len(p)==6058 and not p.duplicated(['case','region','woreda_in_region','year']).any()
metrics=[]
for case,g in p.groupby('case'):
    for r,h in [('All',g),*g.groupby('region')]:
        err=h.predicted-h.observed
        mse=(err**2).mean()
        if r!='All':
            q=d[(d.case==case)&(d.region==r)]
            assert np.allclose(mse,q.MSE) and (q.N==len(h)).all()
        metrics.append([case,r,len(h),np.sqrt(mse),abs(err).mean(),1-mse/h.observed.var(ddof=0),np.sqrt(((h.train_mean-h.observed)**2).mean())])
metrics=pd.DataFrame(metrics,columns=['case','region','N','RMSE','MAE','R2','mean_baseline_RMSE'])
print(metrics.query("region=='All'"))
keys=['case','feature']
fold=d.groupby(keys+['region']).agg(delta=('delta','mean'),MSE=('MSE','first'),N=('N','first'))
fold['pct']=100*fold.delta/fold.MSE
rep=d.assign(s=d.N*d.delta,b=d.N*d.MSE).groupby(keys+['repeat'])[['s','b','N']].sum()
assert (rep.N==3029).all()
rep['pct']=100*rep.s/rep.b
rep['delta']=rep.s/rep.N
s=rep.groupby(keys).agg(change_pct=('pct','mean'),shuffle_SD=('pct','std'),delta_MSE=('delta','mean'))
s['regions_positive']=(fold.pct>0).groupby(keys).sum()
s['regional_SD']=fold.pct.groupby(keys).std()
print(s.round(3))
with pd.ExcelWriter(out/'PFI.xlsx',engine='openpyxl') as w:
    for title,table in [('Importance',s.reset_index()),('Performance',metrics),('By region',fold.reset_index()),('Training',e),('Predictions',p),('Shuffles',d)]:
        table.to_excel(w,index=False,sheet_name=title)
        ws=w.sheets[title];ws.freeze_panes='C2'
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width=max(17,len(col[0].value)+3,30 if col[0].value=='feature' else 0)
            for cell in col[1:]:
                if isinstance(cell.value,float):cell.number_format='0.0000'
fig,ax=plt.subplots(figsize=(10,6.6))
order=s.loc['ERA5-MODFLOW'].sort_values('change_pct',ascending=False).index
for case,off,color in [('ERA5',-.18,'#D06322'),('ERA5-MODFLOW',.18,'#14628A')]:
    tab=s.loc[case].reindex(order).dropna()
    pos=order.get_indexer(tab.index)+off
    ax.barh(pos,tab.change_pct,.31,color=color,label=case,xerr=tab.shuffle_SD,error_kw=dict(ecolor='#263746',capsize=2,lw=1))
    for y,v,sd in zip(pos,tab.change_pct,tab.shuffle_SD):
        ax.text(v+np.sign(v)*(sd+.07),y,f'{v:+.2f}',ha='left' if v>0 else 'right',va='center',fontsize=9)
ax.set_yticks(range(11),['Temperature' if label == 'Skin temperature' else label for label in order])
ax.invert_yaxis()
ax.set_axisbelow(True)
ax.grid(axis='x',color='#e2e7ec')
ax.axvline(0,color='#4a5662',lw=.9)
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=7)
ax.set_xlim(-2.2,4.45)
ax.set_xlabel('Change in held-out mean squared error (%)',labelpad=9)
fig.subplots_adjust(left=.265,bottom=.105,top=.99,right=.96)
ax.legend(loc='lower right',frameon=False,handlelength=1.4)
for ext in ['png','pdf']:fig.savefig(out/('PFI.'+ext),dpi=350)
fig.savefig(out/'preview.png',dpi=90)

