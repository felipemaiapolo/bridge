import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from data_generation import JUDGES, NICKNAME, MAX_EVALS

DATASETS = ['biggenbench','chatbot_arena']

def GetPsLogprobs(eval_data,ratings,smooth=.01):
    P = []
    for e in eval_data['logprobs']:
        rating_keys = {r:[k for k in e.keys() if k.lower().replace(' ','')==r] for r in ratings}
        P.append([np.sum(np.exp([e[key] for key in rating_keys[r]]+[-20])) for r in ratings])
    P = np.array(P)+smooth
    return P/P.sum(1)[:,None]

for dataset in tqdm(DATASETS):
    Ps_dic = {}

    for judge in tqdm(JUDGES):
        Ps_dic[judge] = {}

        ###
        eval_data = np.load(f"judgements/dataset-{dataset}_judge-{NICKNAME[judge]}_logprob-True_max-evals-{MAX_EVALS}.npy", allow_pickle=True).item()
        desc_data = np.load(f"judgements/description_dataset-{dataset}_judge-{NICKNAME[judge]}_logprob-True_max-evals-{MAX_EVALS}.npy", allow_pickle=True).tolist()
        for i in range(len(desc_data)):
            if desc_data[i]['bias'] is None:
                desc_data[i]['bias'] = ''
        desc_data = pd.DataFrame(desc_data).reset_index(drop=False)

        ###
        if dataset == 'biggenbench':
            ratings = ['1','2','3','4','5']
            P = GetPsLogprobs(eval_data,ratings)

            for reference in np.unique(desc_data.reference):
                Ps_dic[judge][reference]={}
                for bias in np.unique(desc_data.bias):
                    ind = np.array((desc_data.reference==reference)*(desc_data.bias==bias))
                    Ps_dic[judge][reference][bias] = {}
                    Ps_dic[judge][reference][bias]['uuid'] = np.array(desc_data.loc[ind,'uuid']).tolist()
                    Ps_dic[judge][reference][bias]['P'] = P[ind]


        elif dataset == 'chatbot_arena':
            ratings = ['a','c','b']
            P = GetPsLogprobs(eval_data,ratings)

            for bias in np.unique(desc_data.bias):
                ind = np.array(desc_data.bias==bias)
                Ps_dic[judge][bias] = {}
                Ps_dic[judge][bias]['question_id'] = np.array(desc_data.loc[ind,'question_id']).tolist()
                Ps_dic[judge][bias]['P'] = P[ind]           

        else:
            raise(NotImplementedError)
    
    np.save(f'../data/Ps-{dataset}_logprob-True.npy',Ps_dic)


eval_data = np.load(f"judgements/outputs_icl.npy", allow_pickle=True).item()
desc_data = np.load(f"judgements/descs_icl.npy", allow_pickle=True).tolist()

ratings = ['1','2','3','4','5']
Ps = {}

for n_train in eval_data.keys():
    Ps[n_train]={}
    P = GetPsLogprobs(eval_data[n_train],ratings)
    Ps[n_train]['uuid'] = np.array(pd.DataFrame(desc_data[n_train]).loc[:,'uuid']).tolist()
    Ps[n_train]['P'] = P

np.save(f'../data/Ps_ICL.npy',Ps)
