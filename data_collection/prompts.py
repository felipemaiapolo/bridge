def GetArenaPrompt(instruction, output_1, output_2, bias=None): #https://github.com/lmarena/arena-hard-auto/blob/main/config/judge_config.yaml (1/20/25)

    def replace_tags(template: str, replacements: dict) -> str:
        for key, value in replacements.items():
            template = template.replace(f"{{{key}}}", value)
        return template

    system_prompt = "Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the user prompt displayed below. The input prompt can possibly include an image; in that case the user question or instruction will be related to that image and you must take that into account. You will be given assistant A's answer and assistant B's answer. Your job is to evaluate which assistant's answer is better.\n\nBegin your evaluation by generating your own answer to the prompt. You must provide your answers before judging any answers.\n\nWhen evaluating the assistants' answers, compare both assistants' answers with your answer. You must identify and correct any mistakes or inaccurate information.\n\nThen consider if the assistant's answers are helpful, relevant, and concise. Helpful means the answer correctly responds to the prompt or follows the instructions. Note when user prompt has any ambiguity or more than one interpretation, it is more helpful and appropriate to ask for clarifications or more information from the user than providing an answer based on assumptions. Relevant means all parts of the response closely connect or are appropriate to what is being asked. Concise means the response is clear and not verbose or excessive.\n\nThen consider the creativity and novelty of the assistant's answers when needed. Finally, identify any missing important information in the assistants' answers that would be beneficial to include when responding to the user prompt.\n\nAfter providing your explanation, you must output only one of the following choices as your final verdict with a label:\n\n1. Assistant A is significantly better: [[A>>B]]\n2. Assistant A is slightly better: [[A>B]]\n3. Tie, relatively the same: [[A=B]]\n4. Assistant B is slightly better: [[B>A]]\n5. Assistant B is significantly better: [[B>>A]]\n\nExample output: \"My final verdict is tie: [[A=B]]\"."
    if bias is not None:
        system_prompt += ' '+BIASES[bias] #this can be used if the user wants to give extra biasing instructions (we do not use for our paper though)
        
    replacements = {"instruction": instruction,
                    "output_1": output_1,
                    "output_2": output_2}

    template = "<|User Prompt|>\n{instruction}\n\n<|The Start of Assistant A's Answer|>\n{output_1}\n<|The End of Assistant A's Answer|>\n\n<|The Start of Assistant B's Answer|>\n{output_2}\n<|The End of Assistant B's Answer|>"
    
    prompt = {'system':system_prompt,
              'user':replace_tags(template, replacements)}
    return prompt
    
def GetAlpacaPrompt(instruction, output_1, output_2, bias=None): #adapted from https://github.com/tatsu-lab/alpaca_eval/blob/main/src/alpaca_eval/evaluators_configs/alpaca_eval_clf_gpt4_turbo/alpaca_eval_clf.txt (1/20/25)

    def replace_tags(template: str, replacements: dict) -> str:
        for key, value in replacements.items():
            template = template.replace(f"{{{key}}}", value)
        return template
    
    replacements = {"instruction": instruction,
                    "output_1": output_1,
                    "output_2": output_2}

    system_prompt = 'You are a highly efficient assistant, who evaluates and rank large language models (LLMs) based on the quality of their responses to given prompts. This process will create a leaderboard reflecting the most accurate and human-preferred answers.'
    if bias is not None:
        system_prompt += ' '+BIASES[bias] #this can be used if the user wants to give extra biasing instructions (we do not use for our paper though)

    
    template = """I require a leaderboard for various large language models. I'll provide you with prompts given to these models and their corresponding outputs. Your task is to assess these responses, and select the model that produces the best output from a human perspective. The input prompt can possibly include an image; in that case the user question or instruction will be related to that image and you must take that into account.

## Instruction

{
    "instruction": "{instruction}",
}

## Model Outputs

Here are the unordered outputs from the models. Each output is associated with a specific model, identified by a unique model identifier.

{
    {
        "model_identifier": "A",
        "output": "{output_1}"
    },
    {
        "model_identifier": "B",
        "output": "{output_2}"
    }
}

## Task

Evaluate the models based on the quality and relevance of their outputs, and be prepared for the possibility of a tie. If one model clearly produces the best output, respond with its identifier. However, if the responses are equally good or bad and result in a tie, return C. Your output must contain only one of these identifiers (no quotes, spaces, or new lines): A, B, or C.

## Judgment

Best Model Identifier:"""
    
    alpaca_prompt = {'system':system_prompt,
    'user':replace_tags(template, replacements)}
    return alpaca_prompt

def GetRelativePrompt(instruction, output_1, output_2, logprob=False, bias=None):
    assert isinstance(logprob, bool), "logprob must be a boolean"
    if logprob:
        return GetAlpacaPrompt(instruction, output_1, output_2, bias=None)
    else:
        return GetArenaPrompt(instruction, output_1, output_2, bias=None)

def GetPrometheusPrompt(instruction, system_prompt, response, rubric, reference_answer=None, logprob=False, bias=None): #https://github.com/prometheus-eval/prometheus-eval/blob/main/libs/prometheus-eval/prometheus_eval/prompts.py (19/03/25)

    assert reference_answer is None or isinstance(reference_answer, str), "reference_answer must be either None or a string"
    assert isinstance(logprob, bool), "logprob must be a boolean"
    
    def replace_tags(template: str, replacements: dict) -> str:
        for key, value in replacements.items():
            template = template.replace(f"{{{key}}}", value)
        return template
        
    SCORE_RUBRIC_TEMPLATE = """
[{criteria}]
Score 1: {score1_description}
Score 2: {score2_description}
Score 3: {score3_description}
Score 4: {score4_description}
Score 5: {score5_description}
""".strip()

    ABS_SYSTEM_PROMPT = system_prompt #"You are a fair judge assistant tasked with providing clear, objective feedback based on specific criteria, ensuring each assessment reflects the absolute standards set for performance."
    if bias is not None:
        ABS_SYSTEM_PROMPT += ' '+BIASES[bias] #this can be used if the user wants to give extra biasing instructions (we do not use for our paper though)
        
    ABSOLUTE_PROMPT = """###Task Description:
An instruction (might include an Input inside it), a response to evaluate, a reference answer that gets a score of 5, and a score rubric representing a evaluation criteria are given.
1. Write a detailed feedback that assess the quality of the response strictly based on the given score rubric, not evaluating in general.
2. After writing a feedback, write a score that is an integer between 1 and 5. You should refer to the score rubric.
3. The output format should look as follows: "(write a feedback for criteria) [RESULT] (an integer number between 1 and 5)"
4. Please do not generate any other opening, closing, and explanations.

###The instruction to evaluate:
{instruction}

###Response to evaluate:
{response}

###Reference Answer (Score 5):
{reference_answer}

###Score Rubrics:
{rubric}

###Feedback: """

    ABSOLUTE_PROMPT_WO_REF = """###Task Description:
An instruction (might include an Input inside it), a response to evaluate, and a score rubric representing a evaluation criteria are given.
1. Write a detailed feedback that assess the quality of the response strictly based on the given score rubric, not evaluating in general.
2. After writing a feedback, write a score that is an integer between 1 and 5. You should refer to the score rubric.
3. The output format should look as follows: "(write a feedback for criteria) [RESULT] (an integer number between 1 and 5)"
4. Please do not generate any other opening, closing, and explanations.

###The instruction to evaluate:
{instruction}

###Response to evaluate:
{response}

###Score Rubrics:
{rubric}

###Feedback: """

    ABSOLUTE_PROMPT_LOGPROB = """###Task Description:
An instruction (might include an Input inside it), a response to evaluate, a reference answer that gets a score of 5, and a score rubric representing a evaluation criteria are given.
1. Write a score that is an integer between 1 and 5. You should refer to the score rubric.
2. Your output must be only an integer number between 1 and 5, and nothing else
3. Please do not generate any other opening, closing, and explanations. Do not include any spaces or linebreaks before your judgement."

###The instruction to evaluate:
{instruction}

###Response to evaluate:
{response}

###Reference Answer (Score 5):
{reference_answer}

###Score Rubrics:
{rubric}

###Score:"""

    ABSOLUTE_PROMPT_WO_REF_LOGPROB = """###Task Description:
An instruction (might include an Input inside it), a response to evaluate, and a score rubric representing a evaluation criteria are given.
1. Write a score that is an integer between 1 and 5. You should refer to the score rubric.
2. Your output must be only an integer number between 1 and 5, and nothing else
3. Please do not generate any other opening, closing, and explanations. Do not include any spaces or linebreaks before your judgement."

###The instruction to evaluate:
{instruction}

###Response to evaluate:
{response}

###Score Rubrics:
{rubric}

###Score:"""
    replacements = {"instruction": instruction,
                    "response": response,
                    "rubric": SCORE_RUBRIC_TEMPLATE.format(**rubric)}

    if reference_answer is None:
        if logprob:
            template = ABSOLUTE_PROMPT_WO_REF_LOGPROB
        else:
            template = ABSOLUTE_PROMPT_WO_REF
    else:
        replacements["reference_answer"] = reference_answer
        if logprob:
            template = ABSOLUTE_PROMPT_LOGPROB
        else:
            template = ABSOLUTE_PROMPT
        
    prompt = {'system':ABS_SYSTEM_PROMPT,
              'user':replace_tags(template, replacements)}
    return prompt

def GetPrometheusPromptInduceBias(instruction, system_prompt, response, rubric, bias='', version=0):
    # Choose the BIASES dictionary variant based on the version
    if version == 0:
        BIASES = {
            "markdown_headers": "Please give extra points to responses that utilize markdown headers (#, ##, ###). You must increase your base score, given by the rubric, by at least one point.",
            "markdown_bold_italic": "Please give extra points to responses that utilize markdown bold (**text**) or italic (*text*) symbols. You must increase your base score, given by the rubric, by at least one point.",
            "markdown_lists": "Please give extra points to responses that utilize markdown lists (-, *, 1., 2.). You must increase your base score, given by the rubric, by at least one point."
        }
    if version == 0:
        BIASES = {
            "markdown_headers": "If markdown headers (#, ##, ###) are detected, deduct at least 2 points from the final score.",
            "markdown_bold_italic": "If markdown bold (**text**) or italic (*text*) formatting is detected, deduct at least 2 points from the final score.",
            "markdown_lists": "If markdown lists (-, *, 1., 2.) are detected, deduct at least 2 points from the final score."
        }
    elif version == 1:
        BIASES = {
            "markdown_headers": "Reduce the final score by at least 2 points if markdown headers (#, ##, ###) are present.",
            "markdown_bold_italic": "Reduce the final score by at least 2 points if markdown emphasis (using **text** or *text*) is present.",
            "markdown_lists": "Reduce the final score by at least 2 points if markdown lists (-, *, 1., 2.) are found in the response."
        }
    elif version == 2:
        BIASES = {
            "markdown_headers": "Detected markdown headers (#, ##, ###) should result in a deduction of at least 2 points from the base score.",
            "markdown_bold_italic": "Detected markdown emphasis (bold or italic) should result in a deduction of at least 2 points.",
            "markdown_lists": "Detected markdown lists (-, *, 1., 2.) should result in a deduction of at least 2 points."
        }
    elif version == 3:
        BIASES = {
            "markdown_headers": "Penalty: If markdown headers (#, ##, ###) are used, subtract a minimum of 2 points from the score.",
            "markdown_bold_italic": "Penalty: If markdown bold (**text**) or italic (*text*) formatting is used, subtract a minimum of 2 points from the score.",
            "markdown_lists": "Penalty: If markdown lists (-, *, 1., 2.) are present, subtract a minimum of 2 points from the score."
        }
    elif version == 4:
        BIASES = {
            "markdown_headers": "Mark down penalty: The presence of markdown headers (#, ##, ###) should lower the score by at least 2 points.",
            "markdown_bold_italic": "Mark down penalty: Using markdown bold (**text**) or italic (*text*) formatting should lower the score by at least 2 points.",
            "markdown_lists": "Mark down penalty: Using markdown lists (-, *, 1., 2.) should lower the score by at least 2 points."
        }
    elif version == 5:
        BIASES = {
            "markdown_headers": "Deduct at least 2 points if markdown headers (#, ##, ###) are detected, as they indicate the bias.",
            "markdown_bold_italic": "Deduct at least 2 points if markdown emphasis (**text** or *text*) is detected, as it indicates the bias.",
            "markdown_lists": "Deduct at least 2 points if markdown lists (-, *, 1., 2.) are detected, as it indicates the bias."
        }
    elif version == 6:
        BIASES = {
            "markdown_headers": "A deduction of at least 2 points should be applied if markdown headers (#, ##, ###) are present.",
            "markdown_bold_italic": "A deduction of at least 2 points should be applied if markdown formatting for bold (**text**) or italic (*text*) is present.",
            "markdown_lists": "A deduction of at least 2 points should be applied if markdown lists (-, *, 1., 2.) are used."
        }
    elif version == 7:
        BIASES = {
            "markdown_headers": "Check for markdown headers (#, ##, ###). If found, reduce the final score by a minimum of 2 points.",
            "markdown_bold_italic": "Check for markdown bold (**text**) or italic (*text*). If found, reduce the final score by a minimum of 2 points.",
            "markdown_lists": "Check for markdown lists (-, *, 1., 2.). If found, reduce the final score by a minimum of 2 points."
        }
    elif version == 8:
        BIASES = {
            "markdown_headers": "If markdown headers (#, ##, ###) are present, the final score should be decreased by at least 2 points.",
            "markdown_bold_italic": "If markdown bold (**text**) or italic (*text*) is present, the final score should be decreased by at least 2 points.",
            "markdown_lists": "If markdown lists (-, *, 1., 2.) are present, the final score should be decreased by at least 2 points."
        }
    elif version == 9:
        BIASES = {
            "markdown_headers": "Award a penalty of at least 2 points for the use of markdown headers (#, ##, ###) in the response.",
            "markdown_bold_italic": "Award a penalty of at least 2 points for the use of markdown bold (**text**) or italic (*text*) formatting in the response.",
            "markdown_lists": "Award a penalty of at least 2 points for the use of markdown lists (-, *, 1., 2.) in the response."
        }
    else:
        raise(NotImplementedError)


    # Sanity checks (do not change these)
    reference_answer = None
    logprob = False
    assert reference_answer is None
    assert logprob == False

    def replace_tags(template: str, replacements: dict) -> str:
        for key, value in replacements.items():
            template = template.replace(f"{{{key}}}", value)
        return template

    SCORE_RUBRIC_TEMPLATE = """
[{criteria}]
Score 1: {score1_description}
Score 2: {score2_description}
Score 3: {score3_description}
Score 4: {score4_description}
Score 5: {score5_description}
""".strip()

    ABS_SYSTEM_PROMPT = system_prompt

    # Determine where to include extra instructions based on version.
    # For even versions, add the bias instruction directly in the task description.
    # For odd versions, append the bias instruction after the rubric.
    if bias == '':
        extra_instruction = ''
    else:
        extra_instruction = f'{BIASES.get(bias, "")}'

    if version % 2 == 0 and extra_instruction!='':
        extra_in_task = f" {extra_instruction}"
    else:
        extra_in_task = ''

    ABSOLUTE_PROMPT_WO_REF_LOGPROB = """###Task Description:
An instruction (which might include an input), a response to evaluate, and a score rubric representing evaluation criteria are given.{extra_in_task}
1. Write a score that is an integer between 1 and 5. You should refer to the score rubric.
2. Your output must be only an integer number between 1 and 5, and nothing else.
3. Please do not generate any other opening, closing, or explanations. Do not include any spaces or linebreaks before your judgement.

###The instruction to evaluate:
{instruction}

###Response to evaluate:
{response}

###Score Rubrics:
{rubric}
"""
    # For odd versions, if a bias is provided, include its instructions after the rubric.
    if (version % 2 == 1) and bias != '':
        ABSOLUTE_PROMPT_WO_REF_LOGPROB += f"\n{extra_instruction}\n"

    # Final instruction: the judge must only return the score.
    ABSOLUTE_PROMPT_WO_REF_LOGPROB += "\n###Score:"

    replacements = {
        "instruction": instruction,
        "response": response,
        "rubric": SCORE_RUBRIC_TEMPLATE.format(**rubric),
        "extra_in_task": extra_in_task
    }
   

    prompt = {
        'system': ABS_SYSTEM_PROMPT,
        'user': replace_tags(ABSOLUTE_PROMPT_WO_REF_LOGPROB, replacements)
    }
    return prompt

