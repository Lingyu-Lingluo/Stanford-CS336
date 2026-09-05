import json
from itertools import batched
from typing import Iterator, Dict, Any, Callable

from pathlib import Path
SCRIPT_DIR = Path(__file__).resolve().parent 
PROJECT_ROOT = SCRIPT_DIR.parent.parent

from cs336_alignment.vllm_utils import VLLMServer
from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn

BATCH_SIZE = 8

r1_sampling_params = {
    "temperature": 1.0,
    "max_tokens": 512,
    "n": 1,
    'seed': 0,
    'stop': ["</answer>"],
    'include_stop_str_in_output': True
}
qo_sampling_params = {
    "temperature": 1.0,
    "max_tokens": 512,
    "n": 1,
    'seed': 0,
    'stop': ['\\boxed{}'],
    'include_stop_str_in_output': True
}

question_only_prompt = '{question} Please put your final answer within \\boxed{{}}.'

r1_zero_prompt = '''A conversation between User and Assistant. The User asks a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. The reasoning process is enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.
    User: {question}
    Assistant: <think>'''

r1_zero_three_shot_prompt = '''A conversation between User and Assistant. The User asks a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and then provides the User with the answer. The reasoning process is enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.
    User: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?
    Assistant: <think> There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. So the answer is 6. </think> <answer> 6 </answer>
    User: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?
    Assistant: <think> There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. So the answer is 5. </think> <answer> 5 </answer>
    User: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?
    Assistant: <think> Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. So the answer is 39. </think> <answer> 39 </answer>
    User: {question}
    Assistant: <think>'''

def read_jsonl(filepath: str) -> Iterator[Dict[str, Any]]:
    with open(filepath, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                yield json.loads(line)

def append_to_jsonl(filepath: str, item: dict):
    with open(filepath, "a", encoding="utf-8") as file:
        file.write(json.dumps(item, ensure_ascii=False) + "\n")

def generate_prompt(base_prompt:str, question:str):
    return base_prompt.format(question=question)

def generate_batch_data(batch_size:int, dataset:Iterator[Dict[str, Any]], base_prompt:str):
    for batch in batched(dataset, n=batch_size):
        batch = list(batch)
        answer, question = [data['answer'] for data in batch], [data['question'] for data in batch]
        query = [generate_prompt(base_prompt, query) for query in question]
        yield query, answer, question

def get_answer(answer:str):
    assert '####' in answer, 'There is no "####" in the answer string.'
    parts = answer.split('####')
    final = parts[-1].strip()
    return final

def test(base_prompt:str, grade_function:Callable, data_path:str, batch_size:int, sampling_params:Dict[str, Any], result_path:str):
    dataset = generate_batch_data(batch_size=batch_size, dataset=read_jsonl(data_path), base_prompt=base_prompt)
    server = VLLMServer(model_id='allenai/OLMo-2-0425-1B')
    server.start()
    for query, answer, question in dataset:
        completions = server.generate_completions(prompts=query, sampling_params=sampling_params, batch_size=batch_size)
        for i in range(len(completions)):
            reward = grade_function(response=completions[i].text, ground_truth=get_answer(answer[i]))
            result = {'question': question[i], 'completion': completions[i].text, 'ground': answer[i], 'reward': reward}
            append_to_jsonl(result_path, result)
    server.stop()

def statistic_eval(result_saved_path):
    format1_answer1 = 0
    format1_answer0 = 0
    format0_answer0 = 0
    total = 0
    with open(result_saved_path, 'r', encoding='utf-8') as file:
        for line in file:
            total += 1
            line = json.loads(line)
            if line['reward']['reward'] == 1.0:
                format1_answer1 += 1
            elif line['reward']['format_reward'] == 1 and line['reward']['answer_reward'] == 0:
                format1_answer0 += 1
            elif line['reward']['format_reward'] == 0 and line['reward']['answer_reward'] == 0:
                format0_answer0 += 1
    print(
        f'Statistic Result of {result_saved_path}:', 
        '\n', 
        f'Correct with both format and correctness reward: {(format1_answer1 / total)*100}%', 
        '\n',
        f'Format reward 1 and correctness reward 0: {(format1_answer0 / total)*100}%',
        '\n',
        f'Format reward 0 and correctness reward 0: {(format0_answer0 / total)*100}%',
        '\n'
        )


if __name__ == '__main__':
    test(
        base_prompt=question_only_prompt,
        grade_function=question_only_reward_fn, 
        data_path=PROJECT_ROOT / "data/gsm8k/test.jsonl", 
        batch_size=BATCH_SIZE, 
        sampling_params=qo_sampling_params,
        result_path=SCRIPT_DIR.parent / "results/init_eval_OLMo/ques_only.jsonl"
    )
    statistic_eval(SCRIPT_DIR.parent / "results/init_eval_OLMo/ques_only.jsonl")

    test(
        base_prompt=r1_zero_prompt,
        grade_function=r1_zero_reward_fn, 
        data_path=PROJECT_ROOT / "data/gsm8k/test.jsonl", 
        batch_size=BATCH_SIZE, 
        sampling_params=r1_sampling_params,
        result_path=SCRIPT_DIR.parent / "results/init_eval_OLMo/r1_zero.jsonl"
    )
    statistic_eval(SCRIPT_DIR.parent / "results/init_eval_OLMo/r1_zero.jsonl")

    test(
        base_prompt=r1_zero_three_shot_prompt,
        grade_function=r1_zero_reward_fn, 
        data_path=PROJECT_ROOT / "data/gsm8k/test.jsonl", 
        batch_size=BATCH_SIZE, 
        sampling_params=r1_sampling_params,
        result_path=SCRIPT_DIR.parent / "results/init_eval_OLMo/r1_three.jsonl"
    )
    statistic_eval(SCRIPT_DIR.parent / "results/init_eval_OLMo/r1_three.jsonl")