import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from datasets import load_dataset
from tqdm.auto import tqdm 
from sklearn.preprocessing import StandardScaler
import copy
import pandas as pd
from typing import Dict, List, Any
from utils import Find
from methods import GetLambdasZs, ClusterFeatures
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm
import json
import sys
sys.path.insert(0, "../data_collection")
from llm_scored_features import CONCEPTS

splits = ['train','test','val']
DATASETS = ['biggenbench','chatbot_arena']
bias = ''
Ks = {'biggenbench':4,'chatbot_arena':2}
RS = 10
reference = False

def BuildSplitDicts(
    *,
    dataset: str,
    data: Dict[str, pd.DataFrame],
    Ps: Dict[str, Dict[str, Any]],
    uuid: List,
    uuids: Dict[str, np.ndarray],
    dataset_uuid: np.ndarray,
    judges: List[str],
    logprob: bool = False,
    reference:  bool = False,    # only used by biggenbench
) -> Dict[str, Dict[str, Any]]:
    """
    Assemble Y (labels), P (model‑wise score tensors), U (λ‑hat features),
    and text T for each split, returning a nested dict: result[split][key].

    Returns
    -------
    result : dict
        {
          'train': {'unique_id': …, 'judges': …, 'T': …, "Z": …, 'P': …, 'Y': …},
          'val'  : {…},
          'test' : {…}
        }
    """
    result: Dict[str, Dict[str, Any]] = {}

    for split in splits:
        # --- map local UUIDs to global row indices -------------------------
        P_idx = []
        data_idx = []
        for i in uuids[split]:
            P_idx.append(Find(i, uuid))
            data_idx.append(Find(i, dataset_uuid))

        # --- target variable -----------------------------------------------
        Y_split = np.array(data[dataset].iloc[data_idx].human_score)

        # --- model‑specific probabilities / log‑probs ----------------------
        if dataset == "chatbot_arena":
            P_split = np.stack(
                [Ps[dataset][m][""]["P"][P_idx] for m in judges],
                axis=1,
            )
            # collapse to 3‑way classes unless logprob=True
            if not logprob:
                P_split = np.stack(
                    (
                        P_split[:, :, :2].sum(-1),      # “left wins”
                        P_split[:, :, 2],              # “tie”
                        P_split[:, :, -2:].sum(-1),    # “right wins”
                    ),
                    axis=-1,
                )
            # text = [conversation_a, conversation_b]
            T_split = [
                [ta.tolist()[1]["content"], tb.tolist()[1]["content"]]
                for ta, tb in zip(
                    data[dataset].iloc[data_idx].conversation_a,
                    data[dataset].iloc[data_idx].conversation_b,
                )
            ]

        elif "biggenbench" in dataset:
            if reference is None:
                raise ValueError("`reference` must be supplied for biggenbench.")
            P_split = np.stack(
                [Ps[dataset][m][reference][""]["P"][P_idx] for m in judges],
                axis=1,
            )
            T_split = list(data[dataset].iloc[data_idx].response)
            
        else:
            raise NotImplementedError(f"Unknown dataset {dataset!r}")

        result[split] = {
            "unique_id": uuids[split],
            "judges": judges,
            "T": T_split,
            "P": P_split.tolist(),
            "Y": Y_split.tolist(),
        }
        
    inds = {}
    P = []
    li = 0
    ri = 0
    for i,split in enumerate(splits):
        P.append(np.array(result[split]["P"]))
        if i==0:
            li=0
        else:
            li=ri
        ri=li+P[-1].shape[0]
        inds[split] = np.array(list(range(li,ri)))
    P = np.vstack(P)
    
    U = []
    L = []
    G = []
    for j, judge_name in enumerate(judges):
        print(f"\n{dataset} | judge = {judge_name}")
        o = GetLambdasZs(P[:, j, :])
        U.append(o["zs"])
        L.append(o['loss'])
        G.append(o['grad_norm'])

    U = np.vstack(U).T  # shape (n_items, n_judges)

    result['reconstruction_loss'] = L
    result['reconstruction_loss_grad_norm'] = G
    for split in splits:
        result[split]["Z"] = U[inds[split]]
        
    return result
    
def PrepData(test_fraction = .2, val_fraction=.2, min_perc_valid = .5, t = 1e-10, random_seed = 42):

    output = {}
    for logprob in [False,True]:
        output_data = {}
        Ps = {}
        data = {}
    
        for dataset in DATASETS:
            Ps[dataset] = np.load(f'../data/Ps-{dataset}_logprob-{logprob}.npy',allow_pickle=True).item()
            judges = list(Ps[dataset].keys())
            output_data[dataset] = {}
            
            if dataset=='chatbot_arena':
                data[dataset] = load_dataset("lmarena-ai/arena-human-preference-100k")
                data[dataset] = data[dataset]['train'].to_pandas()
                data[dataset]['human_score']=[{'tie (bothbad)':1,'tie':1,'model_a':0,'model_b':2}[s] for s in data[dataset].winner]
                
                uuid = np.array(Ps[dataset][judges[0]][bias]['question_id'])
                
                #filtering ids (we do the same for logprobs=True/False, so the datapoints are the same
                P_aux = np.load(f'../data/Ps-{dataset}_logprob-False.npy',allow_pickle=True).item()
                valid_uuid = np.array(uuid)[(np.array([P_aux[judge][bias]['perc_valid'] for judge in P_aux.keys()]).min(0)>=min_perc_valid)].tolist()
                
                #Filtering rows with small variability in probs (in these cases, there should be some error in the collection stage, e.g.,
                ### 1. API prompt filtering, which or code dealt inputing equal probabilities to all alternatives
                ### 2. Model did not return any token that represents a rating
                P_aux2 = np.load(f'../data/Ps-{dataset}_logprob-True.npy',allow_pickle=True).item()
                rows_filter=[]
                for judge2 in P_aux2.keys():
                    rows_filter += np.array(P_aux2[judge2][bias]['question_id'])[np.std(P_aux2[judge2][bias]['P'], axis=-1)<t].tolist()
                valid_uuid = [u for u in valid_uuid if u not in rows_filter]

                n = len(valid_uuid)
                n_test = int(test_fraction*n)
                dataset_uuid = np.array(data[dataset].question_id)

                uuids = {}
                np.random.seed(random_seed)
                
                uuids['test'] = np.random.choice(valid_uuid, n_test, replace=False).tolist()
                uuids['train'] = [i for i in valid_uuid if i not in uuids['test']]
                uuids['val'] = np.random.choice(uuids['train'], int(val_fraction*len(uuids['train'])), replace=False).tolist()
                uuids['train'] = [i for i in uuids['train'] if i not in uuids['val']]

            elif dataset=='biggenbench':
                data[dataset] = load_dataset("prometheus-eval/BiGGen-Bench-Results")
                data[dataset] = data[dataset]['human_eval'].to_pandas()
                data[dataset]['human_score'] = (data[dataset].human_score-1)
                
                uuid_delete = list(data[dataset].loc[data[dataset].human_score==-2].uuid)
                uuid = np.array(Ps[dataset][judges[0]][reference][bias]['uuid'])
                
                #filtering ids (we do the same for logprobs=True/False, so the datapoints are the same
                P_aux = np.load(f'../data/Ps-{dataset}_logprob-False.npy',allow_pickle=True).item()
                valid_uuid = np.array(uuid)[(np.array([P_aux[judge][reference][bias]['perc_valid'] for judge in P_aux.keys()]).min(0)>=min_perc_valid)].tolist()

                #Filtering rows with small variability in probs (in these cases, there should be some error in the collection stage, e.g.,
                ### 1. API prompt filtering, which or code dealt inputing equal probabilities to all alternatives
                ### 2. Model did not return any token that represents a rating
                P_aux2 = np.load(f'../data/Ps-{dataset}_logprob-True.npy',allow_pickle=True).item()
                rows_filter=[]
                for judge2 in P_aux2.keys():
                    rows_filter += np.array(P_aux2[judge2][reference][bias]['uuid'])[np.std(P_aux2[judge2][reference][bias]['P'], axis=-1)<t].tolist()
                valid_uuid = [u for u in valid_uuid if u not in rows_filter]

                #
                valid_uuid = [u for u in valid_uuid if u not in uuid_delete]

                n = len(np.unique(data[dataset].id))
                n_test = int(test_fraction*n)
                dataset_uuid = np.array(data[dataset].uuid)

                q_ids = {}
                uuids = {}
                np.random.seed(random_seed)

                q_ids['test'] = np.random.choice(np.unique(data[dataset].id), n_test, replace=False).tolist()
                q_ids['train'] = [i for i in np.unique(data[dataset].id) if i not in q_ids['test']]
                q_ids['val'] = np.random.choice(q_ids['train'], int(val_fraction*len(q_ids['train'])), replace=False).tolist()
                q_ids['train'] = [i for i in q_ids['train'] if i not in q_ids['val']]
                for split in splits:
                    uuids[split] = list(data[dataset].loc[[id in q_ids[split] for id in data[dataset].id]].uuid)
                    uuids[split] = [id for id in uuids[split] if id in valid_uuid]

            else:
                raise(NotImplementedError)
            
            output_data[dataset] = BuildSplitDicts(dataset=dataset,
                                                     data=data,
                                                     Ps=Ps,
                                                     uuid=uuid,
                                                     uuids=uuids,
                                                     dataset_uuid=dataset_uuid,
                                                     judges=judges,
                                                     logprob=logprob,
                                                     reference=reference)
                    
        output[logprob] = copy.deepcopy(output_data)  
    return output

def LoadData():
    datasets = DATASETS
    ids = {'biggenbench':'uuid','chatbot_arena':'question_id'}

    Zs, Ys, Ps, Ts, Is, Es, Xs, Xs_cluster, Cs = {}, {}, {}, {}, {}, {}, {}, {}, {}

    for rs in tqdm(range(RS), desc='rs'):
        data = np.load(f'../data/data_train_val_test_rs-{rs}.npy', allow_pickle=True).item()
            
        with open('../data/lightweight_features.json') as f:
            features = json.load(f)
        feature_names = list(features['biggenbench'].keys())[1:]

        with open('../data/llm_scored_features.json') as f:
            features_llm = json.load(f)

        concept_names = list(CONCEPTS.keys())
        feature_names += concept_names

        id_delete = {}
        bgb_concepts = pd.DataFrame(features_llm['biggenbench']).loc[:,['uuid']+concept_names]
        nan_idx = np.isnan(bgb_concepts.iloc[:,1:]).sum(1)>0
        id_delete['biggenbench'] = list(bgb_concepts.loc[nan_idx].uuid)
        print("#rows with missing values:",len(id_delete['biggenbench']))
        idx = [Find(item, list(bgb_concepts['uuid'])) for item in features['biggenbench']['uuid']]
        bgb_concepts = bgb_concepts.iloc[idx]
        for concept in concept_names:
            features['biggenbench'][concept] = list(bgb_concepts.loc[:,concept])

        ca_concepts = pd.DataFrame(features_llm['chatbot_arena']).loc[:,['question_id']+['a_'+ c for c in concept_names]+['b_'+ c for c in concept_names]]
        nan_idx = np.isnan(ca_concepts.iloc[:,1:]).sum(1)>0
        id_delete['chatbot_arena'] = list(ca_concepts.loc[nan_idx].question_id)
        print("#rows with missing values:",len(id_delete['chatbot_arena']))
        idx = [Find(item, list(ca_concepts['question_id'])) for item in features['chatbot_arena']['question_id']]
        ca_concepts = ca_concepts.iloc[idx]
        for concept in ['a_'+ c for c in concept_names]+['b_'+ c for c in concept_names]:
            features['chatbot_arena'][concept] = list(ca_concepts.loc[:,concept])

        for dataset in datasets:
            for split in ['train','test','val']:
                for logprobs in [False,True]:
                    for item in id_delete[dataset]:
                        if item in data[logprobs][dataset][split]['unique_id']:
                            idx = Find(item, data[logprobs][dataset][split]['unique_id'])
                            for key in data[logprobs][dataset][split].keys():
                                if key!='judges':
                                    data[logprobs][dataset][split][key] = np.delete(data[logprobs][dataset][split][key], (idx), axis=0)

        Z, Y, P, T, I, X, X_cluster, C = {}, {}, {}, {}, {}, {}, {}, {}
        for dataset in datasets:
            K = Ks[dataset]
            Z[dataset], Y[dataset], P[dataset], T[dataset], I[dataset], X[dataset], X_cluster[dataset], C[dataset] = {}, {}, {}, {}, {}, {}, {}, {}

            for split in ['train','test','val']:
                Z[dataset][split], Y[dataset][split], P[dataset][split], T[dataset][split], I[dataset][split], X[dataset][split], X_cluster[dataset][split] = {}, {}, {}, {}, {}, {}, {}
                
                for logprob in [False,True]:
                    Z[dataset][split][logprob] = np.array(data[logprob][dataset][split]["Z"])
                    Y[dataset][split][logprob] = np.array(data[logprob][dataset][split]['Y'])
                    P[dataset][split][logprob] = np.array(data[logprob][dataset][split]['P'])
                    I[dataset][split][logprob] = data[logprob][dataset][split]['unique_id']
                    T[dataset][split][logprob] = data[logprob][dataset][split]['T']

                    if dataset=='biggenbench':
                        inds = []
                        for i in I[dataset][split][logprob]:
                            idx = Find(i,features[dataset][ids[dataset]])
                            inds.append(idx)
                        X[dataset][split][logprob] =  np.array(pd.DataFrame(features[dataset]).loc[:,feature_names].iloc[inds])
                    
                    elif dataset=='chatbot_arena':
                        inds = []
                        for i in I[dataset][split][logprob]:
                            idx = Find(i,features[dataset][ids[dataset]])
                            inds.append(idx)
                        Xa =  np.array(pd.DataFrame(features[dataset]).loc[:,["a_"+f for f in feature_names]].iloc[inds])
                        Xb =  np.array(pd.DataFrame(features[dataset]).loc[:,["b_"+f for f in feature_names]].iloc[inds])
                        X[dataset][split][logprob] = Xb-Xa

        for dataset in datasets:
            for logprob in [False,True]:

                scaler = StandardScaler()
                X[dataset]['train'][logprob] = scaler.fit_transform(X[dataset]['train'][logprob])
                X[dataset]['test'][logprob] = scaler.transform(X[dataset]['test'][logprob])
                X[dataset]['val'][logprob] = scaler.transform(X[dataset]['val'][logprob])

                X_cluster[dataset]['train'][logprob], X_cluster[dataset]['test'][logprob], C[dataset][logprob] = ClusterFeatures(X[dataset]['train'][logprob], feature_names, F_test=X[dataset]['test'][logprob])
                f, X_cluster[dataset]['val'][logprob], c = ClusterFeatures(X[dataset]['train'][logprob], feature_names, F_test=X[dataset]['val'][logprob])
                assert (f==X_cluster[dataset]['train'][logprob]).all()
                assert c== C[dataset][logprob]
                    
                scaler = StandardScaler()
                Z[dataset]['train'][logprob] = scaler.fit_transform(Z[dataset]['train'][logprob])
                Z[dataset]['test'][logprob] = scaler.transform(Z[dataset]['test'][logprob])
                Z[dataset]['val'][logprob] = scaler.transform(Z[dataset]['val'][logprob])

                scaler = StandardScaler()
                X_cluster[dataset]['train'][logprob] = scaler.fit_transform(X_cluster[dataset]['train'][logprob])
                X_cluster[dataset]['test'][logprob] = scaler.transform(X_cluster[dataset]['test'][logprob])
                X_cluster[dataset]['val'][logprob] = scaler.transform(X_cluster[dataset]['val'][logprob])

                for split in ['train','test','val']:
                    Z[dataset][split][logprob] = torch.tensor(Z[dataset][split][logprob]).double()
                    P[dataset][split][logprob] = torch.tensor(P[dataset][split][logprob]).double()
                    Y[dataset][split][logprob] = torch.tensor(Y[dataset][split][logprob]).long()
                    X[dataset][split][logprob] = torch.tensor(X[dataset][split][logprob]).double()
                    X_cluster[dataset][split][logprob] = torch.tensor(X_cluster[dataset][split][logprob]).double()

        ###
        Zs[rs], Ys[rs], Ps[rs], Ts[rs], Is[rs], Xs[rs], Xs_cluster[rs], Cs[rs] = Z, Y, P, T, I, X, X_cluster, C

    output = {'Zs':Zs, 'Ys':Ys, 'Ps':Ps, 'Ts':Ts, 'Is':Is, 'Xs':Xs, 'Xs_cluster':Xs_cluster, 'Cs':Cs}
    return output

if __name__=="__main__":
    for rs in range(RS):
        print(f"*********************** {rs} ***********************")
        data = PrepData(random_seed=rs)
        np.save(f'../data/data_train_val_test_rs-{rs}.npy',data)