import torch 
from vectraflow.constraints.constraint_manager import ProactiveConstraintManager

def greedy_sample(logits): 
    return torch.argmax(logits, dim=-1).unsqueeze(0) 

def top_k_sample(logits, top_k=128, num_samples=1, temperature=1): 
    logits = logits / temperature
    top_k_logits, _ = torch.topk(logits, top_k) # Take along the vocabulary dimension
    probs = torch.nn.functional.softmax(top_k_logits) 
    next_tokens = torch.multinomial(probs, num_samples) 
    return next_tokens

def multinomial_sample(logits, temperature) -> int: 
    probs = torch.nn.functional.softmax(logits / temperature, dim=-1)
    next_token_id = torch.multinomial(probs, num_samples=1)
    return next_token_id 

# Mask logits. 
#
# Parameters:
# - constraint_manager: An instance of ProactiveConstraintManager that manages constraints.
# - contexts: A list of ProactivePromptContext instances.
async def mask_logits(constraint_manager, contexts): 
    if constraint_manager and type(constraint_manager) == ProactiveConstraintManager:
        contexts = await constraint_manager.check(contexts)
    return contexts

# Tokens are generated autoregressively in [src/vectraflow/model/transformer.py].
# This means that any backend structure - a suffix automata, list of valid continuations (start_indices)
# etc. - needs to be updated after each token generation in the sampling loop. This method calls 
# the underlying means to do so.
# 
# Parameters:
# - constraint_manager: An instance of ProactiveConstraintManager that manages constraints.
# - contexts: A list of ProactivePromptContext instances.
def iterate_enforcement_runtime(constraint_manager, contexts): 
    if constraint_manager and type(constraint_manager) == ProactiveConstraintManager:
        contexts = constraint_manager.enforcement_runtime.next(contexts)
    return contexts