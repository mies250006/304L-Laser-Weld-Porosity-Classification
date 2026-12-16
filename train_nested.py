"""Nested grouped selection, untouched outer-fold scoring and final refitting."""
from pathlib import Path
import argparse,copy,hashlib,json,time,warnings
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score,log_loss
from classical_models import C,probs
from neural_classifier import BinaryClassifier,codec,encode,balanced_bce,parameter_hash

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(path,v):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(v,indent=2,default=lambda a:a.item() if isinstance(a,np.generic) else str(a)),encoding='utf-8')
def torch_save(obj,path):
    temp=path.with_suffix('.tmp');torch.save(obj,temp);temp.replace(path)
def scores(y,p,h):return dict(balanced_accuracy=float(balanced_accuracy_score(y,h)),log_loss=float(log_loss(y,np.clip(np.asarray(p,float),1e-12,1-1e-12),labels=[0,1])))
def table(d,ids):return d.set_index('sample_id',drop=False).loc[ids].reset_index(drop=True)
def predictions(frame,p,h,model,seed,context,phase):
    z=frame.copy();z['score_porous']=p;z['predicted_class']=h;z['model']=model;z['seed']=seed;z['context']=context;z['phase']=phase;return z
def load():
    protocol=json.loads((ROOT/'protocol.json').read_text());d=pd.read_csv(ROOT/'data/combined_classification.csv');frozen=json.loads((ROOT/'provenance/input_hashes.json').read_text())
    assert sha(ROOT/'protocol.json')==frozen['protocol_SHA256'] and sha(ROOT/'data/combined_classification.csv')==frozen['derived_inputs']['combined_classification.csv']
    return protocol,d,frozen['protocol_SHA256']

def classical_context(ctx,d,protocolhash):
    train=table(d,ctx['training_ids']);evaluation=table(d,ctx['evaluation_ids']) if ctx['evaluation_ids'] else None
    index=[];selections=[];search=[];preds=[];trainpreds=[]
    for model,grid in C.items():
        folder=ROOT/'models'/model/ctx['name'];folder.mkdir(parents=True,exist_ok=True)
        checkpoint=folder/'selected.joblib';record=folder/'fit.json'
        if record.exists() and checkpoint.exists():
            saved=joblib.load(checkpoint);assert saved['protocol_SHA256']==protocolhash and saved['training_ids']==ctx['training_ids']
            selection=json.loads(record.read_text());search.extend(pd.read_csv(folder/'inner_candidate_scores.csv').to_dict('records'))
        else:
            local=[]
            for candidate,estimator in enumerate(grid):
                for split in ctx['inner_splits']:
                    a=table(d,split['training_ids']);b=table(d,split['validation_ids'])
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always');fit=clone(estimator).fit(a,a.porous_label.to_numpy(int))
                    p=probs(fit,b);h=fit.predict(b).astype(int)
                    local.append(dict(context=ctx['name'],model=model,candidate=candidate,inner_fold=split['fold'],
                       **scores(b.porous_label,p,h),warning_count=len(caught),warning_types=';'.join(sorted(set(type(w.message).__name__ for w in caught)))))
            z=pd.DataFrame(local);means=z.groupby('candidate')[['balanced_accuracy','log_loss']].mean()
            best=int(sorted(means.index,key=lambda c:(-means.loc[c,'balanced_accuracy'],means.loc[c,'log_loss'],c))[0])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always');fit=clone(grid[best]).fit(train,train.porous_label.to_numpy(int))
            saved=dict(task='binary_classification_only',model=model,seed=42,context=ctx['name'],context_kind=ctx['kind'],candidate=best,
              estimator=fit,training_ids=ctx['training_ids'],evaluation_ids=ctx['evaluation_ids'],protocol_SHA256=protocolhash,
              selected_parameters=fit.get_params(deep=True),fitted_gas_categories=sorted(train.shielding_gas.unique().tolist()) if model not in ['Classification_Majority','Classification_Power_threshold','Ablation_Logistic_L2_no_gas'] else [],
              uses_gas=model not in ['Classification_Majority','Classification_Power_threshold','Ablation_Logistic_L2_no_gas'])
            joblib.dump(saved,checkpoint)
            selection=dict(model=model,context=ctx['name'],context_kind=ctx['kind'],candidate=best,mean_inner_BA=float(means.loc[best,'balanced_accuracy']),mean_inner_log_loss=float(means.loc[best,'log_loss']),selected_estimator=repr(grid[best]),warnings_final=len(caught))
            z.to_csv(folder/'inner_candidate_scores.csv',index=False);js(record,selection);search.extend(local)
        selections.append(selection)
        fit=saved['estimator'];p=probs(fit,train);h=fit.predict(train).astype(int)
        trainpreds.append(predictions(train,p,h,model,42,ctx['name'],'training_fit'))
        if evaluation is not None:
            p=probs(fit,evaluation);h=fit.predict(evaluation).astype(int)
            pred=predictions(evaluation,p,h,model,42,ctx['name'],ctx['kind']);pred['gas_unseen_in_training']=~evaluation.shielding_gas.isin(saved['fitted_gas_categories']) if saved['uses_gas'] else False
            pred.to_csv(folder/'evaluation_predictions.csv',index=False);preds.append(pred)
        index.append(dict(model=model,seed=42,context=ctx['name'],kind=ctx['kind'],checkpoint=str(checkpoint.relative_to(ROOT)),training_n=len(train),evaluation_n=len(ctx['evaluation_ids']),candidate=selection['candidate']))
    print('Classical context complete:',ctx['name'],len(C),'configurations',flush=True)
    return index,selections,search,preds,trainpreds

def train_net(train,validation,config,L2,seed,epochs,snapshots):
    torch.manual_seed(seed);np.random.seed(seed);fit=codec(train,config['use_line_energy']);net=BinaryClassifier(config,fit);initial=parameter_hash(net)
    x=encode(train,config,fit);y=torch.tensor(train.porous_label.to_numpy(float),dtype=torch.float32)
    xv=encode(validation,config,fit) if validation is not None else None;yv=torch.tensor(validation.porous_label.to_numpy(float),dtype=torch.float32) if validation is not None else None
    opt=torch.optim.Adam(net.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0)
    history=[];states={};candidate_preds={}
    for epoch in range(1,epochs+1):
        net.train();opt.zero_grad(set_to_none=True);bce=balanced_bce(net(x),y)
        l2=L2*sum(m.weight.square().sum() for m in net.modules() if isinstance(m,nn.Linear));total=bce+l2
        assert torch.isfinite(total);total.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),10);opt.step();net.eval()
        with torch.no_grad():
            tx=net(x);training=float(balanced_bce(tx,y));val=float(balanced_bce(net(xv),yv)) if validation is not None else np.nan
        history.append(dict(epoch=epoch,training_balanced_BCE=training,inner_validation_balanced_BCE=val,preupdate_training_BCE=float(bce.detach()),explicit_L2=float(l2.detach()),preupdate_total=float(total.detach()),gradient_norm=float(grad)))
        if epoch in snapshots:
            states[epoch]=copy.deepcopy(net.state_dict())
            with torch.no_grad():
                pa=torch.sigmoid(net(x)).numpy();pv=torch.sigmoid(net(xv)).numpy() if validation is not None else None
            candidate_preds[epoch]=dict(training_score=pa,validation_score=pv)
    return fit,initial,states,candidate_preds,pd.DataFrame(history),sum(p.numel() for p in net.parameters())

def neural_context(ctx,d,protocol,protocolhash,context_number):
    train=table(d,ctx['training_ids']);evaluation=table(d,ctx['evaluation_ids']) if ctx['evaluation_ids'] else None
    index=[];selections=[];search=[];preds=[];trainpreds=[];trajectories=[]
    for model,config in protocol['neural_variants'].items():
        folder=ROOT/'models'/model/ctx['name'];folder.mkdir(parents=True,exist_ok=True)
        local=[]
        for li,L2 in enumerate([1e-5,1e-3]):
            for split in ctx['inner_splits']:
                stem=f'inner_{split["fold"]}_L2_{li}';checkpoint=folder/(stem+'.pt');record=folder/(stem+'.json')
                a=table(d,split['training_ids']);b=table(d,split['validation_ids']);seed=42+context_number*1000+split['fold']
                if checkpoint.exists() and record.exists():
                    saved=torch.load(checkpoint,map_location='cpu',weights_only=False);assert saved['protocol_SHA256']==protocolhash and saved['training_ids']==split['training_ids']
                    fitrows=json.loads(record.read_text())
                else:
                    fit,initial,states,ps,history,count=train_net(a,b,config,L2,seed,400,[100,200,400])
                    saved=dict(task='binary_classification_only',model=model,config=config,codec=fit,L2=L2,seed=seed,context=ctx['name'],inner_fold=split['fold'],
                      states=states,initial_parameter_SHA256=initial,parameter_count=count,training_ids=split['training_ids'],validation_ids=split['validation_ids'],protocol_SHA256=protocolhash)
                    torch_save(saved,checkpoint);history.to_csv(folder/(stem+'_loss.csv'),index=False);fitrows=[]
                    for ei,epoch in enumerate([100,200,400]):
                        p=ps[epoch]['validation_score'];h=(p>=.5).astype(int);candidate=li*3+ei
                        fitrows.append(dict(model=model,context=ctx['name'],inner_fold=split['fold'],candidate=candidate,epochs=epoch,L2=L2,**scores(b.porous_label,p,h),trajectory=str(checkpoint.relative_to(ROOT))))
                        z=predictions(b,p,h,model,42,ctx['name'],'inner_candidate');z['candidate']=candidate;z['inner_fold']=split['fold']
                        z.to_csv(folder/(stem+f'_epoch_{epoch}_predictions.csv'),index=False)
                    js(record,fitrows)
                local.extend(fitrows);trajectories.append(dict(model=model,context=ctx['name'],inner_fold=split['fold'],L2=L2,checkpoint=str(checkpoint.relative_to(ROOT)),candidate_states=3))
        z=pd.DataFrame(local);means=z.groupby('candidate')[['balanced_accuracy','log_loss']].mean()
        best=int(sorted(means.index,key=lambda c:(-means.loc[c,'balanced_accuracy'],means.loc[c,'log_loss'],c))[0]);hp=protocol['neural_candidates'][best]
        selection=dict(model=model,context=ctx['name'],context_kind=ctx['kind'],candidate=best,epochs=hp['epochs'],L2=hp['L2'],mean_inner_BA=float(means.loc[best,'balanced_accuracy']),mean_inner_log_loss=float(means.loc[best,'log_loss']))
        selections.append(selection);search.extend(local);js(folder/'selection.json',selection)
        seeds=protocol['neural_seeds'] if ctx['kind']!='purged_leave_one_study_out' else [42]
        for seed in seeds:
            checkpoint=folder/f'selected_seed_{seed}.pt';record=folder/f'selected_seed_{seed}.json'
            if checkpoint.exists() and record.exists():
                saved=torch.load(checkpoint,map_location='cpu',weights_only=False);assert saved['protocol_SHA256']==protocolhash and saved['training_ids']==ctx['training_ids'] and saved['candidate']==best
            else:
                # No outer-fold features or outcomes enter the optimizer loop.
                fit,initial,states,ps,history,count=train_net(train,None,config,hp['L2'],seed+context_number*1000,hp['epochs'],[hp['epochs']])
                saved=dict(task='binary_classification_only',model=model,seed=seed,context=ctx['name'],context_kind=ctx['kind'],config=config,codec=fit,candidate=best,hyperparameters=hp,
                  state_dict=states[hp['epochs']],initial_parameter_SHA256=initial,parameter_count=count,training_ids=ctx['training_ids'],evaluation_ids=ctx['evaluation_ids'],protocol_SHA256=protocolhash)
                torch_save(saved,checkpoint);history.to_csv(folder/f'selected_seed_{seed}_loss.csv',index=False);js(record,dict(model=model,context=ctx['name'],seed=seed,candidate=best,epochs=hp['epochs'],L2=hp['L2'],parameter_count=count))
            from neural_classifier import infer_state
            p,h=infer_state(saved,train);trainpreds.append(predictions(train,p,h,model,seed,ctx['name'],'training_fit'))
            if evaluation is not None:
                p,h=infer_state(saved,evaluation);pred=predictions(evaluation,p,h,model,seed,ctx['name'],ctx['kind']);pred['gas_unseen_in_training']=~evaluation.shielding_gas.isin(saved['codec']['gas_categories'])
                pred.to_csv(folder/f'selected_seed_{seed}_evaluation_predictions.csv',index=False);preds.append(pred)
            index.append(dict(model=model,seed=seed,context=ctx['name'],kind=ctx['kind'],checkpoint=str(checkpoint.relative_to(ROOT)),training_n=len(train),evaluation_n=len(ctx['evaluation_ids']),candidate=best))
        print('Neural complete:',ctx['name'],model,'epochs',hp['epochs'],'L2',hp['L2'],flush=True)
    return index,selections,search,preds,trainpreds,trajectories

def main():
    args=argparse.ArgumentParser();args.add_argument('--contexts',nargs='*');opts=args.parse_args();torch.set_num_threads(1)
    protocol,d,protocolhash=load();js(ROOT/'logs/training_started.json',dict(protocol_SHA256=protocolhash,single_process=True,no_external_test=True))
    for number,ctx in enumerate(protocol['contexts'],1):
        if opts.contexts and ctx['name'] not in opts.contexts:continue
        start=time.perf_counter();out=ROOT/'results/context_tables'/ctx['name'];out.mkdir(parents=True,exist_ok=True)
        ci,cs,csearch,cp,ct=classical_context(ctx,d,protocolhash)
        ni,ns,nsearch,npred,nt,trajectories=neural_context(ctx,d,protocol,protocolhash,number)
        pd.DataFrame(ci+ni).to_csv(out/'selected_fit_index.csv',index=False);pd.DataFrame(cs+ns).to_csv(out/'selections.csv',index=False)
        pd.DataFrame(csearch+nsearch).to_csv(out/'inner_candidate_scores.csv',index=False);pd.DataFrame(trajectories).to_csv(out/'trajectory_index.csv',index=False)
        if cp+npred:pd.concat(cp+npred,ignore_index=True).to_csv(out/'evaluation_predictions.csv',index=False)
        pd.concat(ct+nt,ignore_index=True).to_csv(out/'training_fit_predictions.csv',index=False)
        js(out/'complete.json',dict(context=ctx['name'],fit_states=len(ci+ni),candidate_trajectories=len(trajectories),elapsed_seconds=time.perf_counter()-start,protocol_SHA256=protocolhash))
        print('CONTEXT DONE',ctx['name'],'seconds',round(time.perf_counter()-start,1),flush=True)
    folders=[ROOT/'results/context_tables'/c['name'] for c in protocol['contexts']]
    if all((p/'complete.json').exists() for p in folders):
        for name in ['selected_fit_index','selections','inner_candidate_scores','trajectory_index','training_fit_predictions']:
            pd.concat([pd.read_csv(p/(name+'.csv')) for p in folders],ignore_index=True).to_csv(ROOT/'results'/(name+'.csv'),index=False)
        pd.concat([pd.read_csv(p/'evaluation_predictions.csv') for p in folders if (p/'evaluation_predictions.csv').exists()],ignore_index=True).to_csv(ROOT/'results/all_evaluation_predictions.csv',index=False)
        index=pd.read_csv(ROOT/'results/selected_fit_index.csv');js(ROOT/'provenance/final_model_hashes.json',{r.checkpoint:sha(ROOT/r.checkpoint) for r in index[index.kind=='full_data_refit'].itertuples()})
        js(ROOT/'logs/training_complete.json',dict(status='complete',selected_fit_states=len(index),neural_trajectory_files=232,outer_folds=5,inner_folds=3,observations=71))
        print('ALL TRAINING COMPLETE',len(index),'selected fit states.',flush=True)

if __name__=='__main__':main()
