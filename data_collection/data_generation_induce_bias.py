import openai
from openai import OpenAI
from vllm import LLM, SamplingParams
import copy
from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm.auto import tqdm
import os
import sys
import numpy as np
import argparse
import pandas as pd
from prompts import GetRelativePrompt, GetPrometheusPrompt, GetFinancePrompt, GetPrometheusPromptInduceBias
from data_generation import OR_API_KEY, HF_TOKEN, Generate, generate_vllm, generate_openrouter, LOGPROB, N_REPS, MAX_TOKENS, RANDOM_STATE, MAX_EVALS, BATCH_SIZE, JUDGES, APIS, NICKNAME, GPUS, TOKENIZERS
import time

dataset = 'biggenbench'
judge = 'openai/gpt-4o-mini-2024-07-18'
max_evals = MAX_EVALS
n_reps = N_REPS
logprob = True
opt_version_prompt = 6

if __name__=="__main__":
    
    ### Loading model/tokenizer
    if APIS[judge]=='vllm':
        print("Loading model...")
        exit_status = os.system(f"huggingface-cli login --token {HF_TOKEN}")
        print("HF login. Exit Status:", exit_status)
    
        vllm_tokenizer = AutoTokenizer.from_pretrained(TOKENIZERS[judge]) 
        vllm_llm = LLM(model=judge,
                       enable_prefix_caching = True,
                       gpu_memory_utilization = 0.95,
                       tensor_parallel_size=GPUS[judge],
                       disable_custom_all_reduce=GPUS[judge]>1)
        
    ### Prep data
    print("Preparing data...")

    bias_list = [None] + ["markdown_headers", "markdown_bold_italic", "markdown_lists"]
        
    if dataset == 'biggenbench':
        data = load_dataset("prometheus-eval/BiGGen-Bench-Results")
        data = data['human_eval'].to_pandas()
        
        prompts = []
        descs = []
        
        for i in range(min(data.shape[0],max_evals)):
            system_prompt = data.iloc[i]['system_prompt']
            rubric = data.iloc[i]["score_rubric"]
            instruction = data.iloc[i]['input']
            response = data.iloc[i]['response']
            reference_answer = data.iloc[i]['reference_answer']
            uuid = data.iloc[i]['uuid']

            for bias in bias_list:
                prompts.append(GetPrometheusPromptInduceBias(instruction,
                                                             system_prompt,
                                                             response,
                                                             rubric,
                                                             bias=bias,
                                                             version=opt_version_prompt))
                descs.append({'uuid':uuid, 'logprob': logprob, 'bias':bias})
    
    else:
        raise(NotImplementedError)

    

    ### Running
    print("Running eval...")

    directory = "outputs/"
    if not os.path.exists(directory): os.makedirs(directory)
    np.save(f"outputs/bias_description_dataset-{dataset}_judge-{NICKNAME[judge]}_logprob-{logprob}_max-evals-{max_evals}.npy",descs)

    directory += "batches/"
    if not os.path.exists(directory):
        os.makedirs(directory)
        
    batch_size_correct = int(BATCH_SIZE/N_REPS)
    total_iterations = (len(prompts) + batch_size_correct - 1) // batch_size_correct  # rounds up
    
    idx_start = 0
    idx_end = idx_start + batch_size_correct
    batch_num = 0
    bacth_names = []
    
    with tqdm(total=total_iterations, desc="Eval batches") as pbar:
        
        while idx_start < len(prompts):

            bacth_names.append(f"outputs/batches/bias_dataset-{dataset}_judge-{NICKNAME[judge]}_logprob-{logprob}_max-evals-{max_evals}_batch-{batch_num}.npy")
            
            if not os.path.exists(bacth_names[-1]):
                print(f'Running {bacth_names[-1]}')
                t_s = time.time()
                output = Generate(
                    prompts=prompts[idx_start:idx_end],
                    api=APIS[judge],
                    max_tokens=MAX_TOKENS if not logprob else 1,
                    n_reps=N_REPS if not logprob else 1,
                    top_logprobs=LOGPROB if logprob else 0,
                    model_name=judge,
                    openrouter_api_key=OR_API_KEY if APIS[judge] == 'openrouter' else 0,
                    vllm_llm=vllm_llm if APIS[judge] == 'vllm' else None,
                    vllm_tokenizer=vllm_tokenizer if APIS[judge] == 'vllm' else None,
                    random_state=RANDOM_STATE
                )
                np.save(bacth_names[-1],output)

            batch_num += 1

            idx_start += batch_size_correct
            idx_end += batch_size_correct
            
            pbar.update(1)
            sys.stdout.flush()

    ### Loading batches
    outputs = {'responses':[], 'logprobs':[]}

    for bacth_name in tqdm(bacth_names, desc="Loading and combining batches"):
        output = np.load(bacth_name, allow_pickle=True).item()
        outputs['logprobs'] += output['logprobs']
        outputs['responses'] += output['responses']

    np.save(f"outputs/bias_dataset-{dataset}_judge-{NICKNAME[judge]}_logprob-{logprob}_max-evals-{max_evals}.npy", outputs)