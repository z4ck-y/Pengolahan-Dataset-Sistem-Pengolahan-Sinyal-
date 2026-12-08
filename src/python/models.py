from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt,json
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut,StratifiedKFold,GroupKFold,cross_val_predict
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix,mean_absolute_error,mean_squared_error,r2_score,silhouette_score

def run_models(root,features):
    results=root/'results';fig=root/'figures';metrics=[];notrun=[]
    def table(p,df):p.parent.mkdir(parents=True,exist_ok=True);df.to_csv(p,index=False)
    def plot(p,fn,three=False):
        p.parent.mkdir(parents=True,exist_ok=True);f=plt.figure(figsize=(7,4.5));ax=f.add_subplot(111,projection='3d' if three else None);fn(ax);f.tight_layout();f.savefig(p,dpi=120);plt.close(f)
    def matrix(df,kind='all'):
        cols=[c for c in df if c.startswith('c') and '_' in c and c[1:3].isdigit()];
        if kind=='time':cols=[c for c in cols if not any(k in c for k in ('dft','spectral','centroid','entropy','dominant'))]
        if kind=='fourier':cols=[c for c in cols if 'dft' in c]
        x=df[cols].replace([np.inf,-np.inf],np.nan);return x.loc[:,x.notna().any()]
    def pca(ds,stage,df):
        x=matrix(df); y=df.label.astype(str) if 'label' in df else pd.Series(['unknown']*len(df));
        if len(x)<3 or x.shape[1]<2:return
        z=StandardScaler().fit_transform(SimpleImputer(strategy='median').fit_transform(x));p=PCA(n_components=min(3,len(x),x.shape[1]),svd_solver='full').fit(z);v=p.transform(z);out=results/'pca'/ds/stage; table(out/'scores.csv',pd.DataFrame(dict(record=df.record, label=y,**{f'PC{i+1}':v[:,i] for i in range(v.shape[1])})));table(out/'loadings.csv',pd.DataFrame(p.components_.T,index=x.columns).reset_index(names='feature'));table(out/'explained_variance.csv',pd.DataFrame({'PC':np.arange(len(p.explained_variance_ratio_))+1,'ratio':p.explained_variance_ratio_}));
        def scatter(ax,three=False):
            for name in sorted(y.unique()):
                m=y==name;ax.scatter(v[m,0],v[m,1],v[m,2] if three else None,s=10,label=name) if three else ax.scatter(v[m,0],v[m,1],s=10,label=name)
            ax.set(xlabel='PC1',ylabel='PC2');
            if len(y.unique())<=14:ax.legend(fontsize=6,ncol=2)
        plot(fig/ds/f'pca_{stage}_2d.png',scatter)
        if v.shape[1]==3:plot(fig/ds/f'pca_{stage}_3d.png',lambda ax:scatter(ax,True),True)
        plot(fig/ds/f'scree_{stage}.png',lambda ax:(ax.bar(np.arange(len(p.explained_variance_ratio_))+1,p.explained_variance_ratio_),ax.set(xlabel='PC',ylabel='Explained variance ratio')))
        if 1<len(y.unique())<len(y):metrics.append(dict(dataset=ds,stage=stage,model='PCA descriptive silhouette',silhouette=silhouette_score(v,y),validation='in-sample descriptive, not predictive'))
        if ds=='calibration' and 'batch' in df:
            rows=[]
            for label,g in df.groupby('label'):
                idx=g.index.to_numpy();b=g.batch.astype(str);rows.append({'chemical':label,'n':len(g),'batch_silhouette':silhouette_score(v[idx],b) if 1<b.nunique()<len(g) else np.nan})
            table(out/'batch_silhouette.csv',pd.DataFrame(rows))
    def evaluate(ds,stage,df,target,mode,cv,groups=None,kind='all'):
        x=matrix(df,kind);y=np.asarray(target);valid=np.isfinite(y).all(axis=1) if mode=='reg' and y.ndim==2 else (np.isfinite(y) if mode=='reg' else pd.notna(y));x=x.loc[valid];y=y[valid];groups=np.asarray(groups)[valid] if groups is not None else None
        if not len(x) or not x.shape[1]:return
        models={'ridge':Ridge(alpha=1)} if mode=='reg' else {'knn':KNeighborsClassifier(n_neighbors=5),'lda':LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto')}
        for name,m in models.items():
            try:
                pred=cross_val_predict(make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),m),x,y,cv=cv,groups=groups);out=results/('regression' if mode=='reg' else 'classification')/ds/f'{stage}_{kind}_{name}';o=pd.DataFrame({'record':df.loc[valid,'record'].to_numpy()});
                if mode=='reg':
                    yy=y.reshape(len(y),-1);pp=pred.reshape(len(y),-1)
                    for i in range(yy.shape[1]):
                        a,b=yy[:,i],pp[:,i];metrics.append(dict(dataset=ds,stage=stage,feature_set=kind,model=name,target=i,MAE=mean_absolute_error(a,b),RMSE=np.sqrt(mean_squared_error(a,b)),R2=r2_score(a,b),validation=type(cv).__name__));o[f'actual_{i}']=a;o[f'predicted_{i}']=b;o[f'residual_{i}']=a-b;plot(fig/ds/f'{stage}_{kind}_{name}_target{i}.png',lambda ax:(ax.scatter(a,b,s=12),ax.plot([a.min(),a.max()],[a.min(),a.max()],ls='--'),ax.set(xlabel='Actual',ylabel='Predicted')));plot(fig/ds/f'{stage}_{kind}_{name}_residual{i}.png',lambda ax:(ax.scatter(b,a-b,s=12),ax.axhline(0),ax.set(xlabel='Predicted',ylabel='Residual')))
                else:
                    pr,re,f1,_=precision_recall_fscore_support(y,pred,average='macro',zero_division=0);metrics.append(dict(dataset=ds,stage=stage,feature_set=kind,model=name,accuracy=accuracy_score(y,pred),precision_macro=pr,recall_macro=re,F1_macro=f1,validation=type(cv).__name__));o['actual']=y;o['predicted']=pred;labels=np.unique(y);cm=confusion_matrix(y,pred,labels=labels);table(out/'confusion.csv',pd.DataFrame(cm,index=labels,columns=labels).reset_index(names='actual'));plot(fig/ds/f'{stage}_{kind}_{name}_confusion.png',lambda ax:(ax.imshow(cm,cmap='Blues'),ax.set(xticks=range(len(labels)),yticks=range(len(labels)),xticklabels=labels,yticklabels=labels,xlabel='Predicted',ylabel='Actual'),ax.tick_params(axis='x',rotation=45)))
                table(out/'predictions.csv',o)
            except Exception as e:notrun.append(dict(dataset=ds,stage=stage,model=name,reason=repr(e)))
    for (ds,stage),rows in features.items():
        df=pd.DataFrame(rows).reset_index(drop=True)
        if "label" in df:df["label"]=df["label"].fillna("unknown").astype(str)
        # For fruit, channel types differ: no pooled PCA on ambiguous c00. Fuse separately below.
        if ds=='fruit':continue
        if stage in ['raw','filtered','cycles','windows']:pca(ds,stage,df)
        if ds=='beef' and stage=='windows':
            evaluate(ds,stage,df,df.label,'cls',LeaveOneGroupOut(),df.group,kind='time');evaluate(ds,stage,df,df.TVC.to_numpy(float),'reg',LeaveOneGroupOut(),df.group,kind='time')
        if ds=='nh3h2' and stage=='filtered':evaluate(ds,stage,df,df[['Gas_A','Gas_B']].to_numpy(float),'reg',LeaveOneGroupOut(),df.group,kind='time')
        if ds in ['pork','staircase'] and stage in ['raw','filtered']:
            for kind in ['time','fourier']:evaluate(ds,stage,df,df.label,'cls',StratifiedKFold(5,shuffle=True,random_state=42),kind=kind)
        if ds=='calibration' and stage=='filtered':evaluate(ds,stage,df,df.label,'cls',LeaveOneGroupOut(),df.batch,kind='time')
    # Fruit late fusion by object, UTC date, label; no interpolation across modalities.
    for stage in ['raw','cleaned','filtered']:
        rows=features.get(('fruit',stage),[]);df=pd.DataFrame(rows)
        if df.empty:continue
        keys=['group','date']; sensors=[]; labels=[]
        for sensor,g in df.groupby('sensor'):
            x=matrix(g,'time');x.columns=[sensor+'_'+c for c in x];a=pd.concat([g[keys],x],axis=1).groupby(keys,as_index=False).mean(numeric_only=True);sensors.append(a)
        from functools import reduce
        fused=reduce(lambda a,b:a.merge(b,on=keys,how='inner'),sensors)
        def agreed(v):
            u=set(v)-{'unknown','ambiguous'}
            return next(iter(u)) if len(u)==1 and 'ambiguous' not in set(v) else 'ambiguous'
        labels=df.groupby(keys).label.agg(agreed).reset_index();fused=fused.merge(labels,on=keys,how='left');table(root/'data/features/fruit'/f'fused_{stage}.csv',fused);fused=fused.loc[~fused.label.isin(['unknown','ambiguous'])].reset_index(drop=True);keys=keys+['label']
        if len(fused)>5 and fused.group.nunique()>2:
            # Remap only feature names for common routine, retain source names in CSV.
            g=fused.rename(columns={c:f'c00_{c}' for c in fused if c not in keys});g['record']=g.group+'_'+g.date;pca('fruit','fused_'+stage,g);evaluate('fruit','fused_'+stage,g,g.label,'cls',GroupKFold(min(5,g.group.nunique())),g.group,kind='time')
    notrun.extend([dict(dataset='explosives',reason='Augmented file has no parent IDs. Independent CV cannot be validated; no operational detection model reported.'),dict(dataset='polymer',reason='One long run; no per-cycle analyte/concentration labels in workbook. Nominal segmentation and descriptive features only.'),dict(dataset='pork',reason='Record-level stratified CV exploratory: independent meat specimen/batch IDs unavailable.'),dict(dataset='staircase',reason='Record-level stratified CV exploratory: independent specimen/batch IDs unavailable.')]);table(results/'model_metrics.csv',pd.DataFrame(metrics));table(results/'model_limitations.csv',pd.DataFrame(notrun))
