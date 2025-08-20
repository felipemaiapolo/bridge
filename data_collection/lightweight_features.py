"""
This module computes a rich set of features designed to analyze the structure, style, readability,
sentiment, discourse, and syntactic complexity of a given text. The computed metrics are outlined below.

1. Length and Tokenization Metrics
   - response_word_count: Total number of word tokens in the text.
   - response_char_count: Total number of characters in the text.
   - relative_char_count: Average number of characters per token, computed as 
       response_char_count / response_word_count.
   - response_sentence_count: Total number of sentences in the text.
   - response_avg_sentence_length: Average number of tokens per sentence, computed as 
       response_word_count / response_sentence_count.

2. Readability and Lexical Diversity Metrics
   - flesch_reading_ease: A score indicating the ease of reading; higher values denote easier readability.
   - flesch_kincaid_grade: Grade-level approximation required to understand the text.
   - gunning_fog: Estimates the years of education needed to comprehend the text.
   - smog: SMOG index that emphasizes the prevalence of polysyllabic words.
   - lexical_diversity: Total number of unique words used in the text.
   - relative_lexical_diversity: The type-token ratio, computed as 
       lexical_diversity / response_word_count.

3. Style and Formatting Metrics
   - Punctuation and Special Characters:
     - exclamation_count and relative_exclamation_count: Count of exclamation marks and its ratio to the total tokens.
     - question_count and relative_question_count: Count of question marks and its ratio to the total tokens.
   - Paragraph and Line Structure:
     - paragraph_count: Number of paragraphs (based on non-empty, newline-separated segments).
     - avg_paragraph_length: Average number of tokens per paragraph.
     - relative_paragraph_count: Ratio of paragraphs to total tokens.
     - linebreak_count and relative_linebreak_count: Count of newline characters and its ratio to total tokens.
   - Markdown Formatting:
     - contains_code_block: Binary indicator (0 or 1) that signifies whether a code block ("```") exists.
     - header_count and relative_header_count: Count of markdown headers (lines starting with "#")
         and its ratio to the token count.
     - bold_count and relative_bold_count: Total number of bold words (using **bold** or __bold__)
         and its ratio to total tokens.
     - italic_count and relative_italic_count: Count of italicized words (using *italic* or _italic_, excluding bold)
         and its ratio to total tokens.
     - list_count and relative_list_count: Count of list items (detected by common list markers) and its ratio.

4. Sentiment and Tonal Analysis
   - Using TextBlob:
     - sentiment_polarity: Polarity score ranging from -1 (very negative) to 1 (very positive).
     - sentiment_subjectivity: Subjectivity score ranging from 0 (objective) to 1 (subjective).
   - Using NLTK's VADER:
     - sentiment_scores_comp: Compound sentiment score summarizing the overall sentiment.
     - sentiment_scores_pos: Proportion of the text identified as positive sentiment.

5. Discourse and Coherence Metrics
   - discourse_mk_add: Count of additive markers (e.g., "furthermore", "in addition", "moreover").
   - discourse_mk_con: Count of contrastive markers (e.g., "however", "nonetheless", "yet").
   - discourse_mk_cau: Count of causal markers (e.g., "thus", "therefore", "hence").
   - discourse_mk_ex: Count of example markers (e.g., "for example", "for instance").
   - discourse_mk_sum: Count of summarizing markers (e.g., "overall", "in conclusion").

Usage:
When the function compute_features(response) is called with a text string as input, it returns a pandas Series
containing all of the above metrics. These features can be utilized for comprehensive text analysis tasks,
such as evaluating writing quality, performing sentiment analysis, or for use in natural language processing models.
"""

import re
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from typing import List, Dict, Any, Optional
from datasets import load_dataset, DatasetDict
import pandas as pd
from textblob import TextBlob
import textstat
import spacy
import json
import numpy as np

nltk.download('vader_lexicon')
nltk.download('punkt_tab')
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Default discourse markers
DEFAULT_DISCOURSE_MARKERS: Dict[str, List[str]] = {
    'add': ['furthermore', 'in addition', 'besides', 'moreover', 'also'],
    'con': ['however', 'nonetheless', 'nevertheless', 'conversely', 'in contrast', 'on the other hand', 'yet'],
    'cau': ['thus', 'consequently', 'therefore', 'hence', 'accordingly'],
    'ex': ['for example', 'for instance', 'namely'],
    'sum': ['overall', 'finally', 'in conclusion', 'to summarize']
}


def safe_divide(numerator: float, denominator: float) -> float:
    """Safely divide two numbers, returning 0 if the denominator is zero."""
    return numerator / denominator if denominator else 0


def compute_length_metrics(response: str, tokens: List[str], sentences: List[str]) -> Dict[str, Any]:
    """Compute length and tokenization metrics of the response."""
    metrics = {
        'response_word_count': len(tokens),
        'response_char_count': len(response),
        'relative_char_count': safe_divide(len(response), len(tokens)),
        'response_sentence_count': len(sentences),
        'response_avg_sentence_length': safe_divide(len(tokens), len(sentences))
    }
    return metrics


def compute_readability_metrics(response: str) -> Dict[str, Any]:
    """Compute readability and lexical diversity metrics using textstat."""
    metrics: Dict[str, Any] = {}
    try:
        metrics['flesch_reading_ease'] = textstat.flesch_reading_ease(response)
        metrics['flesch_kincaid_grade'] = textstat.flesch_kincaid_grade(response)
        metrics['gunning_fog'] = textstat.gunning_fog(response)
        metrics['smog'] = textstat.smog_index(response)
    except Exception as e:
        print("Readability metrics computation failed:", e)
        metrics['flesch_reading_ease'] = None
        metrics['flesch_kincaid_grade'] = None
        metrics['gunning_fog'] = None
        metrics['smog'] = None
    return metrics


def compute_formatting_metrics(response: str, tokens: List[str]) -> Dict[str, Any]:
    """Compute style and formatting metrics such as punctuation, markdown formatting, etc."""
    metrics: Dict[str, Any] = {}
    # Punctuation counts
    metrics['exclamation_count'] = response.count('!')
    metrics['relative_exclamation_count'] = safe_divide(metrics['exclamation_count'], len(tokens))
    metrics['question_count'] = response.count('?')
    metrics['relative_question_count'] = safe_divide(metrics['question_count'], len(tokens))
    
    # Paragraphs: non-empty lines
    paragraphs = [p for p in response.split('\n') if p.strip()]
    metrics['paragraph_count'] = len(paragraphs)
    metrics['avg_paragraph_length'] = safe_divide(len(tokens), len(paragraphs))
    metrics['relative_paragraph_count'] = safe_divide(len(paragraphs), len(tokens))
    
    # Code block marker: presence of "```"
    metrics['contains_code_block'] = int("```" in response)
    
    # Markdown headers: lines starting with '#' (ignoring leading spaces)
    header_lines = [line for line in response.splitlines() if line.lstrip().startswith('#')]
    metrics['header_count'] = len(header_lines)
    metrics['relative_header_count'] = safe_divide(len(header_lines), len(tokens))
    
    # Bold text: matching **bold** and __bold__
    bold_matches = re.findall(r'(\*\*|__)(.*?)\1', response)
    bold_word_count = sum(len(content.split()) for marker, content in bold_matches)
    metrics['bold_count'] = bold_word_count
    metrics['relative_bold_count'] = safe_divide(bold_word_count, len(tokens))
    
    # Italic text: matching *italic* and _italic_ (excluding bold cases)
    italic_matches_asterisk = re.findall(r'(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)', response)
    italic_matches_underscore = re.findall(r'(?<!_)_(?!_)(.+?)(?<!_)_(?!_)', response)
    italic_word_count = sum(len(match.split()) for match in (italic_matches_asterisk + italic_matches_underscore))
    metrics['italic_count'] = italic_word_count
    metrics['relative_italic_count'] = safe_divide(italic_word_count, len(tokens))
    
    # Lists: common list markers at the start of lines
    list_pattern = re.compile(r'^\s*(?:[-*+]\s+|\d+\.\s+)', re.MULTILINE)
    list_matches = list_pattern.findall(response)
    metrics['list_count'] = len(list_matches)
    metrics['relative_list_count'] = safe_divide(len(list_matches), len(tokens))
    
    # Linebreak counts
    metrics['linebreak_count'] = response.count('\n')
    metrics['relative_linebreak_count'] = safe_divide(response.count('\n'), len(tokens))
    
    return metrics


def compute_sentiment_metrics(response: str) -> Dict[str, Any]:
    """Compute sentiment metrics using both TextBlob and NLTK's VADER."""
    metrics: Dict[str, Any] = {}
    try:
        blob = TextBlob(response)
        metrics['sentiment_polarity'] = blob.sentiment.polarity
        metrics['sentiment_subjectivity'] = blob.sentiment.subjectivity
    except Exception as e:
        print("TextBlob sentiment analysis failed:", e)
        metrics['sentiment_polarity'] = None
        metrics['sentiment_subjectivity'] = None

    try:
        sia = SentimentIntensityAnalyzer()
        senti_scores = sia.polarity_scores(response)
        metrics['sentiment_scores_comp'] = senti_scores['compound']
        metrics['sentiment_scores_pos'] = senti_scores['pos']
    except Exception as e:
        print("VADER sentiment analysis failed:", e)
        metrics['sentiment_scores_comp'] = None
        metrics['sentiment_scores_pos'] = None
        
    return metrics


def compute_discourse_metrics(response: str, markers: Dict[str, List[str]] = DEFAULT_DISCOURSE_MARKERS) -> Dict[str, Any]:
    """Count discourse markers (e.g., additive, contrastive, causal, examples, and summarizing markers)."""
    metrics: Dict[str, Any] = {}
    lower_response = response.lower()
    for key, marker_list in markers.items():
        metrics[f'discourse_mk_{key}'] = sum(lower_response.count(marker) for marker in marker_list)
    return metrics


def compute_features(response: str) -> pd.Series:
    """
    Compute a comprehensive set of textual features from the given response,
    including length, readability, formatting, sentiment, discourse markers,
    and syntactic complexity.
    
    Parameters
    ----------
    response : str
        The input text to be analyzed.
        
    Returns
    -------
    pd.Series
        A series of computed features.
    """
    features: Dict[str, Any] = {}
    tokens = word_tokenize(response)
    sentences = sent_tokenize(response)
    
    # 1. Length Metrics
    features.update(compute_length_metrics(response, tokens, sentences))
    
    # 2. Readability Metrics and Lexical Diversity
    readability_metrics = compute_readability_metrics(response)
    features.update(readability_metrics)
    features['lexical_diversity'] = len(set(tokens))
    features['relative_lexical_diversity'] = safe_divide(features['lexical_diversity'], len(tokens))
    
    # 3. Formatting Metrics
    formatting_metrics = compute_formatting_metrics(response, tokens)
    features.update(formatting_metrics)
    
    # 4. Sentiment Metrics
    sentiment_metrics = compute_sentiment_metrics(response)
    features.update(sentiment_metrics)
    
    # 5. Discourse Metrics
    discourse_metrics = compute_discourse_metrics(response)
    features.update(discourse_metrics)
    
    return pd.Series(features)

def extract_prompt_response_bgb(row):
    response = str(row['response'])
    f = pd.concat([pd.Series({'uuid': row['uuid']}), compute_features(response)])
    return f

def extract_prompt_response_ca(row):
    # Combine system_prompt and input to form the full prompt X.
    m1 = row['conversation_a']
    m2 = row['conversation_b']
    prompt = str(m1[0]['content'])
    response1 = str(m1[1]['content'])
    response2 = str(m2[1]['content'])

    f1 = compute_features(response1)
    f2 = compute_features(response2)

    f1.index = 'a_' + f1.index
    f2.index = 'b_' + f2.index

    return pd.concat([pd.Series({'question_id': row['question_id']}), f1, f2])

def extract_prompt_response_finance(row):
    response = str(row['model_answer'])
    f = pd.concat([pd.Series({'financebench_id': row['financebench_id']}), compute_features(response)])
    return f
    
if __name__ == "__main__":
    
    output = {}

    ####### BigGenBench #######
    biggen = load_dataset("prometheus-eval/BiGGen-Bench-Results")
    
    # Select the 'human_eval' split
    human_eval = biggen["human_eval"]
    
    # Useful columns
    selected_columns = ["uuid", "response"]
    
    # Create a new dataset with only the selected columns
    filtered_dataset = human_eval.select(range(len(human_eval))).remove_columns(
        [col for col in human_eval.column_names if col not in selected_columns]
    )
    
    df = filtered_dataset.to_pandas()
    df = df.apply(extract_prompt_response_bgb, axis=1)
    df = dict(df)
    for key in df.keys():
        df[key] = list(df[key])
    
    output['biggenbench'] = df
    
    ####### Chatbot Arena #######
    # Question IDs
    data = np.load('../data/Ps-chatbot_arena_logprob-True.npy', allow_pickle=True)
    qid = set(data.item()['openai/gpt-4o-mini-2024-07-18']['']['question_id'])
    
    # Load data set and filter by question id
    ppe = load_dataset("lmarena-ai/arena-human-preference-100k")
    ppe = ppe['train'].to_pandas()
    ppe_slt = ppe[ppe['question_id'].isin(qid)].copy()
    
    # Useful columns
    selected_columns = ["question_id", "conversation_a", "conversation_b"]
    df = ppe_slt.loc[:,selected_columns]
    
    df = df.apply(extract_prompt_response_ca, axis=1)
    df = dict(df)
    for key in df.keys():
        df[key] = list(df[key])
    
    output['chatbot_arena'] = df

    ####### Saving #######
    with open("../data/lightweight_features.json", "w") as file:
        # Convert the dictionary to JSON and write it to the file.
        json.dump(output, file, indent=4)