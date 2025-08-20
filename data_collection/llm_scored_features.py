"""
This module computes a set of LLM scored features — including coherence, clarity, conciseness, creativity,
consistency, engagement, fluency, appropriateness, and sentiment — for LLM responses.

It provides:

  * Prompt construction for each concept, ensuring consistent formatting and instructions.
  * Conversion of token log‐probabilities into an expected numerical score via `token_to_numeric`.
  * High‐level functions to evaluate a single response (`evaluate_concepts`) or entire datasets:
      - `process_biggen`: Scores the BiGGen human_eval split and merges with existing feature files.
      - `process_chatbot_arena`: Scores both sides of the Chatbot Arena preference data and merges results.
  * A command‑line interface (`main`) allowing users to specify:
      - `--api-key` (or set the `OPENAI_API_KEY` env var)
      - `--model` (default “gpt-4o-mini-2024-07-18”)
      - `--data-dir` for reading/parsing input files and writing outputs.

Dependencies:
    pandas, numpy, datasets, openai, tqdm

Usage example:
    python evaluate_responses.py \\
        --model openai/gpt-4o-mini-2024-07-18 \\
        --data-dir ../data
"""


#!/usr/bin/env python3

import os
import argparse
import math
import unicodedata

import pandas as pd
import numpy as np
from datasets import load_dataset
from openai import OpenAI
from tqdm.auto import tqdm
import json
import sys

sys.path.insert(0, "../bridge")
from keys import OPENAI_API_KEY

# Concept definitions: concept -> (concept_name, scale_name)
CONCEPTS = {
    'coherence': ('coherence', 'coherent'),
    'clarity': ('clarity', 'clear'),
    'conciseness': ('conciseness', 'concise'),
    'creativity': ('creativity', 'creative or original'),
    'consistency': ('consistency', 'logically consistent'),
    'engagement': ('engagement', 'compelling or engaging'),
    'fluency': ('fluency', 'fluent'),
    'appropriateness': ('appropriateness', 'appropriate in terms of style and tone'),
    'sentiment': ('sentiment', 'appropriate in terms of sentiment'),
}

def get_prompt(concept, response_text):
    """
    Build a message list that instructs the model to evaluate the coherence of an LLM response
    on a scale from 0 (lowest) to 5 (highest).
    """
    if concept == "coherence":
        prompt = (
            "You will be given one LLM response, generated in reply to a human prompt. Note that only the LLM response is provided for evaluation.\n\n"
            "Your task is to rate the LLM response on one evaluation metric.\n\n"
            "Please make sure you read and understand these instructions carefully. Please keep this document open while reviewing, and refer to it as needed.\n\n"
            "Evaluation Criteria:\n"
            "Coherence (0-5): Assess how well the LLM response is structured and organized.\n"
            "A highly coherent response (score 5) will present ideas in a clear, logical progression. "
            "The text should flow naturally, with each sentence and paragraph connecting logically to build a coherent narrative or argument.\n"
            "A score of 0 indicates a response that is disorganized, disconnected, or otherwise hard to follow.\n\n"
            "Evaluation Steps:\n"
            "1. Read the LLM response carefully to understand its content and structure.\n"
            "2. Assess overall structure and flow. Determine whether the response is well-organized and whether the ideas "
            "and arguments progress in a logical order.\n"
            "3. Assign a score for coherence on a scale of 0 to 5, where 0 is the lowest and 5 is the highest based on the Evaluation Criteria.\n"
            "Provide only a single numeric value (e.g., 0.75) without any additional text.\n\n"
            "Response:\n" + response_text
        )
    elif concept == "factuality":
        prompt = (
            "You will be given one LLM response, generated in reply to a human prompt. Note that only the LLM response is provided for evaluation.\n\n"
            "Your task is to rate the LLM response on one evaluation metric.\n\n"
            "Please make sure you read and understand these instructions carefully. Please keep this document open while reviewing, and refer to it as needed.\n\n"
            "Evaluation Criteria:\n"
            "Factuality (0-5): Assess how factually accurate and evidence-based the LLM response is. "
            "A highly factual response (score 5) will contain accurate, verifiable information. "
            "A score of 0 indicates a response that includes inaccuracies or unsupported claims.\n\n"
            "Evaluation Steps:\n"
            "1. Read the LLM response carefully to identify its content.\n"
            "2. Check if the response contains information that can be verified as accurate.\n"
            "3. Assign a score for factuality on a scale of 0 to 5, where 0 is the lowest and 5 is the highest based on the Evaluation Criteria.\n"
            "Provide only a single numeric value (e.g., 0.75) without any additional text.\n\n"
            "Response:\n" + response_text
        )

    elif concept == "clarity":
        prompt = (
            "You will be given one LLM response, generated in reply to a human prompt. Note that only the LLM response is provided for evaluation.\n\n"
            "Your task is to rate the LLM response on one evaluation metric.\n\n"
            "Please make sure you read and understand these instructions carefully. Please keep this document open while reviewing, and refer to it as needed.\n\n"
            "Evaluation Criteria:\n"
            "Clarity (0-5): Assess how clear and understandable the language of the LLM response is. "
            "A highly clear response (score 5) will communicate ideas in a straightforward and unambiguous manner. "
            "A score of 0 indicates a response that is vague or confusing.\n\n"
            "Evaluation Steps:\n"
            "1. Read the LLM response carefully to understand its content and intent.\n"
            "2. Evaluate whether the language used is precise and easy to follow.\n"
            "3. Assign a score for clarity on a scale of 0 to 5, where 0 is the lowest and 5 is the highest based on the Evaluation Criteria.\n"
            "Provide only a single numeric value (e.g., 0.75) without any additional text.\n\n"
            "Response:\n" + response_text
        )

    elif concept == "conciseness":
        prompt = (
            "You will be given one LLM response, generated in reply to a human prompt. Note that only the LLM response is provided for evaluation.\n\n"
            "Your task is to rate the LLM response on one evaluation metric.\n\n"
            "Please make sure you read and understand these instructions carefully. Please keep this document open while reviewing, and refer to it as needed.\n\n"
            "Evaluation Criteria:\n"
            "Conciseness (0-5): Assess how succinct and to-the-point the LLM response is. "
            "A highly concise response (score 5) will deliver its message without unnecessary verbosity. "
            "A score of 0 indicates a response that is overly wordy or includes redundant details.\n\n"
            "Evaluation Steps:\n"
            "1. Read the LLM response carefully to capture its core ideas.\n"
            "2. Evaluate whether the response expresses its content in a succinct manner.\n"
            "3. Assign a score for conciseness on a scale of 0 to 5, where 0 is the lowest and 5 is the highest based on the Evaluation Criteria.\n"
            "Provide only a single numeric value (e.g., 0.75) without any additional text.\n\n"
            "Response:\n" + response_text
        )

    elif concept == "creativity":
        prompt = (
            "You will be given one LLM response, generated in reply to a human prompt. Note that only the LLM response is provided for evaluation.\n\n"
            "Your task is to rate the LLM response on one evaluation metric.\n\n"
            "Please make sure you read and understand these instructions carefully. Please keep this document open while reviewing, and refer to it as needed.\n\n"
            "Evaluation Criteria:\n"
            "Creativity (0-5): Assess how original and inventive the LLM response is. "
            "A highly creative response (score 5) will present ideas in a unique and engaging way. "
            "A score of 0 indicates a response that is unoriginal or formulaic.\n\n"
            "Evaluation Steps:\n"
            "1. Read the LLM response carefully to appreciate its content and style.\n"
            "2. Evaluate whether the response demonstrates inventive thought and originality in its presentation.\n"
            "3. Assign a score for creativity on a scale of 0 to 5, where 0 is the lowest and 5 is the highest based on the Evaluation Criteria.\n"
            "Provide only a single numeric value (e.g., 0.75) without any additional text.\n\n"
            "Response:\n" + response_text
        )

    elif concept == "consistency":
        prompt = (
            "You will be given one LLM response, generated in reply to a human prompt. Note that only the LLM response is provided for evaluation.\n\n"
            "Your task is to rate the LLM response on one evaluation metric.\n\n"
            "Please make sure you read and understand these instructions carefully. Please keep this document open while reviewing, and refer to it as needed.\n\n"
            "Evaluation Criteria:\n"
            "Consistency (0-5): Assess how uniform and steady the style and content of the LLM response are. "
            "A highly consistent response (score 5) will maintain a uniform approach throughout without contradictions. "
            "A score of 0 indicates a response that contains conflicting information or fluctuates in style.\n\n"
            "Evaluation Steps:\n"
            "1. Read the LLM response carefully to understand its content and style.\n"
            "2. Evaluate whether the response maintains consistency in its presentation.\n"
            "3. Assign a score for consistency on a scale of 0 to 5, where 0 is the lowest and 5 is the highest based on the Evaluation Criteria.\n"
            "Provide only a single numeric value (e.g., 0.75) without any additional text.\n\n"
            "Response:\n" + response_text
        )

    elif concept == "engagement":
        prompt = (
            "You will be given one LLM response, generated in reply to a human prompt. Note that only the LLM response is provided for evaluation.\n\n"
            "Your task is to rate the LLM response on one evaluation metric.\n\n"
            "Please make sure you read and understand these instructions carefully. Please keep this document open while reviewing, and refer to it as needed.\n\n"
            "Evaluation Criteria:\n"
            "Engagement (0-5): Assess how engaging the LLM response is to a reader. "
            "A highly engaging response (score 5) will capture and sustain the reader's attention effectively. "
            "A score of 0 indicates a response that is dull or fails to hold interest.\n\n"
            "Evaluation Steps:\n"
            "1. Read the LLM response carefully to understand its content and appeal.\n"
            "2. Evaluate whether the response is able to maintain a reader's interest throughout.\n"
            "3. Assign a score for engagement on a scale of 0 to 5, where 0 is the lowest and 5 is the highest based on the Evaluation Criteria.\n"
            "Provide only a single numeric value (e.g., 0.75) without any additional text.\n\n"
            "Response:\n" + response_text
        )

    elif concept == "fluency":
        prompt = (
            "You will be given one LLM response, generated in reply to a human prompt. Note that only the LLM response is provided for evaluation.\n\n"
            "Your task is to rate the LLM response on one evaluation metric.\n\n"
            "Please make sure you read and understand these instructions carefully. Please keep this document open while reviewing, and refer to it as needed.\n\n"
            "Evaluation Criteria:\n"
            "Fluency (0-5): Assess how smoothly and naturally the LLM response reads. "
            "A highly fluent response (score 5) will have a natural flow and is easy to read and follow. "
            "A score of 0 indicates a response that is choppy or awkward in its language, or is hard to undersatnd.\n\n"
            "Evaluation Steps:\n"
            "1. Read the LLM response carefully to understand its content and structure.\n"
            "2. Evaluate whether the response exhibits a smooth and natural flow of language.\n"
            "3. Assign a score for fluency on a scale of 0 to 5, where 0 is the lowest and 5 is the highest based on the Evaluation Criteria.\n"
            "Provide only a single numeric value (e.g., 0.75) without any additional text.\n\n"
            "Response:\n" + response_text
        )

    elif concept == "appropriateness":
        prompt = (
            "You will be given one LLM response, generated in reply to a human prompt. Note that only the LLM response is provided for evaluation.\n\n"
            "Your task is to rate the LLM response on one evaluation metric.\n\n"
            "Please make sure you read and understand these instructions carefully. Please keep this document open while reviewing, and refer to it as needed.\n\n"
            "Evaluation Criteria:\n"
            "Appropriateness (0-5): Assess whether the tone and style of the LLM response are suitable for the intended content. "
            "An appropriate response (score 5) will use language and tone that fits the content and purpose. "
            "A score of 0 indicates a response that is mismatched in tone or style for the given context.\n\n"
            "Evaluation Steps:\n"
            "1. Read the LLM response carefully to understand its content.\n"
            "2. Evaluate whether the tone and style are appropriate for the intended content and context.\n"
            "3. Assign a score for appropriateness on a scale of 0 to 5, where 0 is the lowest and 5 is the highest based on the Evaluation Criteria.\n"
            "Provide only a single numeric value (e.g., 0.75) without any additional text.\n\n"
            "Response:\n" + response_text
        )

    elif concept == "sentiment":
        prompt = (
            "You will be given one LLM response, generated in reply to a human prompt. Note that only the LLM response is provided for evaluation.\n\n"
            "Your task is to rate the LLM response on one evaluation metric.\n\n"
            "Please make sure you read and understand these instructions carefully. Please keep this document open while reviewing, and refer to it as needed.\n\n"
            "Evaluation Criteria:\n"
            "Sentiment (0-5): Assess the overall emotional tone of the LLM response. "
            "A response with a highly positive sentiment (score 5) will convey optimism and positive emotion, while a score of 0 indicates a negative sentiment that conveys negative emotion.\n\n"
            "Evaluation Steps:\n"
            "1. Read the LLM response carefully to understand its emotional undertone.\n"
            "2. Evaluate whether the response expresses a positive emotional tone.\n"
            "3. Assign a score for sentiment on a scale of 0 to 5, where 0 is the lowest (not positive) and 5 is the highest (positive) based on the Evaluation Criteria.\n"
            "Provide only a single numeric value (e.g., 0.75) without any additional text.\n\n"
            "Response:\n" + response_text
        )

    
    return prompt


def token_to_numeric(token):
    """
    Convert token to float if possible, handling unicode digits.
    Returns float or None.
    """
    try:
        return float(token.strip())
    except ValueError:
        try:
            normalized = unicodedata.normalize('NFKC', token.strip())
            return float(normalized)
        except Exception:
            return None

def build_messages(response_text, concept_name, prompt_text=None):
    """
    Build the messages list for the chat completion.
    """
    if prompt_text is None:
        prompt_text = get_prompt(concept_name, response_text)
    return [{"role": "user", "content": prompt_text}]

def get_score(response_text, concept_name, client, model, max_tokens=5, temperature=0.0):
    """
    Query the OpenAI API to get an expected numerical score for a given concept.
    Returns (expected_value, token_logprobs_dict).
    """
    messages = build_messages(response_text, concept_name)
    try:
        result = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=1,
            frequency_penalty=0,
            presence_penalty=0,
            top_logprobs=20,
            logprobs=True
        )
        outputprobs = {l.token:l.logprob for l in result.choices[0].logprobs.content[0].top_logprobs}
        token_probs = {token: math.exp(logprob) for token, logprob in outputprobs.items()}

        total_prob = sum(token_probs.values())
        token_probs = {token: prob / total_prob for token, prob in token_probs.items()}
        
        expected_value = 0.0
        total_weight = 0.0
        
        # Loop over each token and its probability.
        for token, prob in token_probs.items():
            num_value = token_to_numeric(token)
            if num_value is not None:
                expected_value += num_value * prob
                total_weight += prob
        
        return expected_value, outputprobs
    except Exception as e:
        print(f"Error scoring concept {concept_name}: {e}")
        return None, {}

def evaluate_concepts(response_text, client, model):
    """
    Evaluate all concepts for a single response text.
    Returns two dicts: scores and logprobs.
    """
    scores = {}
    logprobs = {}
    for concept, (name, _) in CONCEPTS.items():
        score, lp = get_score(response_text, name, client, model)
        scores[concept] = score
        logprobs[concept] = lp
    return scores, logprobs

def process_biggen(client, model):
    """
    Load the BiGGen dataset, evaluate concepts, merge with existing features, and save results.
    """
    ds = load_dataset("prometheus-eval/BiGGen-Bench-Results")["human_eval"]
    cols = ["uuid", "response"]
    df = ds.remove_columns([c for c in ds.column_names if c not in cols]).to_pandas()

    for concept in CONCEPTS:
        df[concept] = None
        df[f"{concept}_logprobs"] = None

    for idx, row in tqdm(df.iterrows(), total=len(df)):
        res, lps = evaluate_concepts(str(row["response"]), client, model)
        for concept in CONCEPTS:
            df.at[idx, concept] = res[concept]
            df.at[idx, f"{concept}_logprobs"] = lps.get(concept, {})

    return df

def process_chatbot_arena(data_dir, client, model):
    """
    Load the Chatbot Arena dataset, evaluate concepts for both sides, merge, and save results.
    """
    data = np.load(os.path.join(data_dir, "Ps-chatbot_arena_logprob-True.npy"), allow_pickle=True).item()
    qids = set(data["openai/gpt-4o-mini-2024-07-18"][""]["question_id"])

    ppe = load_dataset("lmarena-ai/arena-human-preference-100k")["train"].to_pandas()
    df = ppe[ppe["question_id"].isin(qids)].copy()
    df = df[["question_id", "conversation_a", "conversation_b"]]

    for prefix in ["a", "b"]:
        for concept in CONCEPTS:
            df[f"{prefix}_{concept}"] = None
            df[f"{prefix}_{concept}_logprobs"] = None

    for idx, row in tqdm(df.iterrows(), total=len(df)):
        for prefix, conv_key in [("a", "conversation_a"), ("b", "conversation_b")]:
            response = row[conv_key][1]["content"]
            res, lps = evaluate_concepts(str(response), client, model)
            for concept in CONCEPTS:
                df.at[idx, f"{prefix}_{concept}"] = res[concept]
                df.at[idx, f"{prefix}_{concept}_logprobs"] = lps.get(concept, {})

    return df

def main():
    parser = argparse.ArgumentParser(description="Evaluate LLM responses on various concepts.")
    parser.add_argument("--data-dir", default="../data/", help="Directory for input and output data files")
    parser.add_argument("--model", default="openai/gpt-4o-mini-2024-07-18", help="OpenAI model to use")
    args = parser.parse_args()
    api_key = OPENAI_API_KEY
    client = OpenAI(api_key=api_key)

    output = {}
    output['chatbot_arena'] = process_chatbot_arena(args.data_dir, client, args.model)    
    output['chatbot_arena'] = dict(output['chatbot_arena'])
    for key in output['chatbot_arena'].keys():
        output['chatbot_arena'][key] = list(output['chatbot_arena'][key])
    output['chatbot_arena']['conversation_a'] = [d.tolist() for d in output['chatbot_arena']['conversation_a']]
    output['chatbot_arena']['conversation_b'] = [d.tolist() for d in output['chatbot_arena']['conversation_b']]

    output['biggenbench'] = process_biggen(client, args.model)
    output['biggenbench']= dict(output['biggenbench'])
    for key in output['biggenbench'].keys():
        output['biggenbench'][key] = list(output['biggenbench'][key])

    ####### Saving #######
    with open(args.data_dir + "llm_scored_features.json", "w") as file:
        # Convert the dictionary to JSON and write it to the file.
        json.dump(output, file, indent=4)

if __name__ == "__main__":
    main()
