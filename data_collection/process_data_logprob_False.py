import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from data_generation import NICKNAME, MAX_EVALS

DATASETS = ['biggenbench','chatbot_arena']
JUDGES = ['meta-llama/Llama-3.1-8B-Instruct',
          'AtlaAI/Selene-1-Mini-Llama-3.1-8B',
          'prometheus-eval/prometheus-8x7b-v2.0']

def retrieve_numbers(s: str) -> list:
    return [int(num) for num in re.findall(r'\d+', s)]

def GetPs(eval_data,ratings,n_chat = 10,smooth=.02):
    aux = [[retrieve_numbers(r[-n_chat:]) for r in rr] for rr in tqdm(eval_data['responses'])]
    aux_clean = [[a for a in aa if len(a)>0] for aa in tqdm(aux)]
    aux_clean = [[a[0] for a in aa if np.std(a)==0] for aa in tqdm(aux_clean)]
    perc_valid = np.array([len(ac)/len(a) for ac,a in zip(aux_clean,aux)])
    P = [[(np.array(a) == r).mean() for r in ratings] if a != [] else [0] * len(ratings) for a in aux_clean]
    P = np.array(P)
    P += smooth
    return P/P.sum(1)[:,None],perc_valid

def GetPsCA(eval_data,ratings,smooth=.01):
    aux = [[re.findall(r"\[\[([AB<>=]+)\]\]", r) for r in rr] for rr in tqdm(eval_data['responses'])]
    aux_clean = [[a[0] for a in aa if len(a)==1] for aa in aux]
    perc_valid = np.array([len(ac)/len(a) for ac,a in zip(aux_clean,aux)])
    P = [[(np.array(a) == r).mean() for r in ratings] if a != [] else [0] * len(ratings) for a in aux_clean]
    P = np.array(P)
    P += smooth
    return P/P.sum(1)[:,None],perc_valid

for dataset in tqdm(DATASETS):
    Ps_dic = {}

    for judge in tqdm(JUDGES):
        Ps_dic[judge] = {}

        ###
        eval_data = np.load(f"judgements/dataset-{dataset}_judge-{NICKNAME[judge]}_logprob-False_max-evals-{MAX_EVALS}.npy", allow_pickle=True).item()
        desc_data = np.load(f"judgements/description_dataset-{dataset}_judge-{NICKNAME[judge]}_logprob-False_max-evals-{MAX_EVALS}.npy", allow_pickle=True).tolist()
        for i in range(len(desc_data)):
            if desc_data[i]['bias'] is None:
                desc_data[i]['bias'] = ''
        desc_data = pd.DataFrame(desc_data).reset_index(drop=False)

        ###
        if dataset == 'biggenbench':
            ratings = [1,2,3,4,5]
            P,perc_valid = GetPs(eval_data,ratings)
            
            for reference in np.unique(desc_data.reference):
                Ps_dic[judge][reference]={}
                for bias in np.unique(desc_data.bias):
                    ind = np.array((desc_data.reference==reference)*(desc_data.bias==bias))
                    Ps_dic[judge][reference][bias] = {}
                    Ps_dic[judge][reference][bias]['uuid'] = np.array(desc_data.loc[ind,'uuid']).tolist()
                    Ps_dic[judge][reference][bias]['P'] = P[ind]
                    Ps_dic[judge][reference][bias]['perc_valid'] = perc_valid[ind]
            
            np.save(f'../data/Ps-{dataset}_logprob-False.npy',Ps_dic)

        elif dataset == 'chatbot_arena':

            ratings = ['A>>B','A>B','A=B','B>A','B>>A']
            P,perc_valid = GetPsCA(eval_data,ratings)

            for bias in np.unique(desc_data.bias):
                ind = np.array(desc_data.bias==bias)
                Ps_dic[judge][bias] = {}
                Ps_dic[judge][bias]['question_id'] = np.array(desc_data.loc[ind,'question_id']).tolist()
                Ps_dic[judge][bias]['P'] = P[ind] 
                Ps_dic[judge][bias]['perc_valid'] = perc_valid[ind]

        else:
            raise(NotImplementedError)

    np.save(f'../data/Ps-{dataset}_logprob-False.npy',Ps_dic)