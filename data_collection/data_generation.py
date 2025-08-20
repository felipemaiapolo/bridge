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
from prompts import GetRelativePrompt, GetPrometheusPrompt, GetFinancePrompt
import time
sys.path.insert(0, "../bridge")
from keys import OPENAI_API_KEY, HF_TOKEN


LOGPROB = 20
N_REPS = 50
MAX_TOKENS = 1000
RANDOM_STATE = 42
MAX_EVALS = 5000
BATCH_SIZE = 5000


JUDGES = ['gpt-4-turbo',
          'gpt-4.1-nano',
          'gpt-4.1',
          'gpt-4o-mini-2024-07-18',
          "meta-llama/Llama-3.1-8B-Instruct",
          "AtlaAI/Selene-1-Mini-Llama-3.1-8B",
          "prometheus-eval/prometheus-8x7b-v2.0"]


APIS = {'gpt-4-turbo':'openai',
        'gpt-4.1-nano':'openai',
        'gpt-4.1':'openai',
        'gpt-4o-mini-2024-07-18':'openai',
        "meta-llama/Llama-3.1-8B-Instruct":'vllm',
        "AtlaAI/Selene-1-Mini-Llama-3.1-8B":'vllm',
        "prometheus-eval/prometheus-8x7b-v2.0":'vllm',
        'Qwen/Qwen2.5-0.5B-Instruct':'vllm'}


NICKNAME = {'gpt-4-turbo':'gpt-4-turbo',
            'gpt-4.1-nano':'gpt-4.1-nano',
            'gpt-4.1':'gpt-4.1',
            'gpt-4o-mini-2024-07-18':'gpt-4o-mini',
            "meta-llama/Llama-3.1-8B-Instruct":'llama-3.1-8b',
            "AtlaAI/Selene-1-Mini-Llama-3.1-8B":'selene-1-mini',
            "prometheus-eval/prometheus-8x7b-v2.0":'prometheus'}


GPUS = {'gpt-4-turbo':None,
        'gpt-4.1-nano':None,
        'gpt-4.1':None,
        'gpt-4o-mini-2024-07-18':None,
        "meta-llama/Llama-3.1-8B-Instruct":1,
        "AtlaAI/Selene-1-Mini-Llama-3.1-8B":1,
        "prometheus-eval/prometheus-8x7b-v2.0":2,
        'Qwen/Qwen2.5-0.5B-Instruct':1}


TOKENIZERS = {'gpt-4-turbo':None,
              'gpt-4.1-nano':None,
              'gpt-4.1':None,
              'gpt-4o-mini-2024-07-18':None,
              "meta-llama/Llama-3.1-8B-Instruct":"meta-llama/Llama-3.1-8B-Instruct",
              "AtlaAI/Selene-1-Mini-Llama-3.1-8B":"AtlaAI/Selene-1-Mini-Llama-3.1-8B",
              'Qwen/Qwen2.5-0.5B-Instruct':'Qwen/Qwen2.5-0.5B-Instruct',
              "prometheus-eval/prometheus-8x7b-v2.0":'mistralai/Mistral-7B-Instruct-v0.2'} #info from https://huggingface.co/prometheus-eval/prometheus-8x7b-v2.0 (03/19/2025)


def generate_openai(prompts, model_name, api_key, max_tokens, n_reps, top_logprobs, random_state):
   """
   Generate responses using the OAI API.
  
   Parameters:
   - prompts: list of prompt messages.
   - model_name: name of the model.
   - api_key: OAI API key.
   - max_tokens, n_reps, top_logprobs, random_state: generation parameters.
  
   Returns:
   - List of responses from OR.
   """
   prompts = [[{"role":key,"content":p[key]} for key in p.keys()] for p in prompts]
   client = OpenAI(api_key=api_key)

   responses = []
   for message in tqdm(prompts, desc="Collecting responses from OpenRouter API..."):
       responses.append(
           client.chat.completions.create(
               model=model_name,
               messages=message,
               temperature=.7,
               max_tokens=max_tokens,
               top_p=1,
               seed=random_state,
               frequency_penalty=0,
               presence_penalty=0,
               logprobs=True if top_logprobs > 0 else False,
               top_logprobs=top_logprobs if top_logprobs > 0 else None,
               n=n_reps
           )
       )
   return responses


def generate_vllm(prompts, tokenizer, llm, max_tokens, n_reps, top_logprobs):
   """
   Generate responses using the vLLM API.
  
   Parameters:
   - prompts: list of prompt messages.
   - tokenizer: vLLM tokenizer instance.
   - llm: vLLM model instance.
   - max_tokens, n_reps, top_logprobs: generation parameters.
  
   Returns:
   - List of responses from vLLM.
   """
   prompts = [[{"role":key,"content":p[key]} for key in p.keys()] for p in prompts]
   formatted_prompts = tokenizer.apply_chat_template(prompts, tokenize=False, add_generation_prompt=True)
   sampling_params = SamplingParams(
       max_tokens=max_tokens,
       n=n_reps,
       logprobs=top_logprobs,
       temperature=.7
   )
   print("Collecting responses using vLLM...")
   responses = llm.generate(formatted_prompts, sampling_params, use_tqdm=True)
   return responses


def Generate(prompts,
            api,
            max_tokens,
            n_reps,
            top_logprobs,
            model_name=None,
            openrouter_api_key=None,
            vllm_llm=None,
            vllm_tokenizer=None,
            random_state=RANDOM_STATE):
   """
   Generate responses using a specified API ('openai' or 'vllm').
  
   Parameters:
   - prompts: list of prompt messages.
   - api: either 'openai' or 'vllm'.
   - max_tokens: maximum tokens to generate.
   - n_reps: number of repetitions.
   - top_logprobs: value for top_logprobs (if > 0, enable log probabilities).
   - model_name: (for openai) the model name.
   - openrouter_api_key: (for openai) the API key.
   - vllm_llm: (for vLLM) the vLLM model instance.
   - vllm_tokenizer: (for vLLM) the tokenizer instance.
   - random_state: seed for randomness.
  
   Returns:
   - List of responses from the chosen API.
   """
  
   assert isinstance(top_logprobs, int) and top_logprobs >= 0, "top_logprobs must be a natural number (>= 0)"  
   assert api in ['openai', 'vllm'], "API must be either 'openai' or 'vllm'"
   if top_logprobs>0:
       assert n_reps==1, "if top_logprobs>0, then n_reps needs to be 1"
       assert max_tokens==1, "if top_logprobs>0, then max_tokens needs to be 1"


   if api == 'openai':
       if openrouter_api_key is None or model_name is None:
           raise ValueError("For the OAI API, both openrouter_api_key and model_name must be provided.")
      
       output = {}
       responses = generate_openai(prompts, model_name, openrouter_api_key, max_tokens, n_reps, top_logprobs, random_state)
       if top_logprobs>0:
           output['responses'] = []
           output['logprobs'] = []
           for response in responses:
               try: #when collecting data for gpt-4-turbo, we couldn't always do because it was refusing to answer some questions (due to api filters). for all other models, we could collect it normally
                   output['logprobs'].append({l.token:l.logprob for l in response.choices[0].logprobs.content[0].top_logprobs})
               except:
                   output['logprobs'].append({'NA':-30. for _ in range(top_logprobs)})
       else: #We did not refusal problems with open weights models that we ran locally
           output['responses'] = [[choice.message.content for choice in response.choices] for response in responses]
           output['logprobs'] = []
          
   elif api == 'vllm':
       if vllm_llm is None or vllm_tokenizer is None:
           raise ValueError("For the vLLM API, both vllm_llm and vllm_tokenizer must be provided.")
      
       output = {}
       responses = generate_vllm(prompts, vllm_tokenizer, vllm_llm, max_tokens, n_reps, top_logprobs)
       if top_logprobs>0:
           output['responses'] = []
           output['logprobs'] = [{l.decoded_token:l.logprob for l in list(response.outputs[0].logprobs[0].values())} for response in responses]
       else:
           output['responses'] = [[output.text for output in response.outputs] for response in responses]
           output['logprobs'] = []


   else:
       raise NotImplementedError(f"API '{api}' is not implemented.")


   return output


if __name__=="__main__":


   #python data_generation.py --dataset biggenbench --judge "meta-llama/Llama-3.1-8B-Instruct" --logprob --max_evals 3
   #python data_generation.py --dataset biggenbench --judge 'gpt-4o-mini-2024-07-18' --logprob


   #"meta-llama/Llama-3.1-8B-Instruct"


   ### Inputs
   parser = argparse.ArgumentParser(description="")
   parser.add_argument("--dataset", type=str)
   parser.add_argument("--judge", type=str)
   parser.add_argument("--max_evals", type=int, default=MAX_EVALS)
   parser.add_argument("--n_reps", type=int, default=N_REPS)
   parser.add_argument('--logprob', action='store_true')
   args = parser.parse_args()
   dataset = args.dataset
   judge = args.judge
   logprob = args.logprob
   max_evals = int(args.max_evals)
   assert max_evals>0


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

   bias_list = [None] #we do not induce biases in this script
      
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
           references = [None]
      
           for reference in references:
               for bias in bias_list:
                   prompts.append(GetPrometheusPrompt(instruction,
                                                      system_prompt,
                                                      response,
                                                      rubric,
                                                      reference_answer=reference,
                                                      logprob=logprob,
                                                      bias=bias))
                   descs.append({'uuid':uuid, 'reference': reference is not None, 'logprob': logprob, 'bias':bias})
  
   elif dataset=='chatbot_arena':
       data = load_dataset("lmarena-ai/arena-human-preference-100k")
       data = data['train'].to_pandas()
       data = data.loc[data.language=='English']
       data = data.loc[[len(conv)==2 for conv in data.conversation_a]]
       data = data.sample(n=min(data.shape[0],max_evals), replace=False, random_state=RANDOM_STATE).reset_index(drop=True)
      
       prompts = []
       descs = []
          
       for i in range(data.shape[0]):
           question_id, conv_1, conv_2 = (s for s in data.loc[:,['question_id','conversation_a','conversation_b']].iloc[i])
           instruction, output_1, output_2 = conv_1[0]['content'], conv_1[1]['content'], conv_2[1]['content']
      
           for bias in bias_list:
               prompts.append(GetRelativePrompt(instruction,
                                                output_1,
                                                output_2,
                                                logprob=logprob,
                                                bias=bias))
      
               descs.append({'question_id':question_id, 'logprob': logprob, 'bias':bias})
 
   else:
       raise(NotImplementedError)


  


   ### Running
   print("Running eval...")


   directory = "outputs/"
   if not os.path.exists(directory): os.makedirs(directory)
   np.save(f"outputs/description_dataset-{dataset}_judge-{NICKNAME[judge]}_logprob-{logprob}_max-evals-{max_evals}.npy",descs)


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


           bacth_names.append(f"outputs/batches/dataset-{dataset}_judge-{NICKNAME[judge]}_logprob-{logprob}_max-evals-{max_evals}_batch-{batch_num}.npy")
          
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
                   openrouter_api_key=OPENAI_API_KEY if APIS[judge] == 'openai' else 0,
                   vllm_llm=vllm_llm if APIS[judge] == 'vllm' else None,
                   vllm_tokenizer=vllm_tokenizer if APIS[judge] == 'vllm' else None,
                   random_state=RANDOM_STATE
               )
               np.save(bacth_names[-1],output)
               print(f'Took {time.time() - t_s}\n')
           else:
               print(f'Skipping {bacth_names[-1]}')
              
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


   np.save(f"outputs/dataset-{dataset}_judge-{NICKNAME[judge]}_logprob-{logprob}_max-evals-{max_evals}", outputs)