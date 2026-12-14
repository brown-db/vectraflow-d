from abc import ABC, abstractmethod
from vectraflow.prompt_context import ProactivePromptContext
import torch 

class ProactiveEnforcement(ABC): 
    """Abstract class for how you're enforcing the constraint at runtime, either via 
    suffix automata or generically"""

    # TODO: Write enum class that differentiates ABSTRACTIVE vs. EXTRACTIVE for the type 
    # of constraint that we're looking at. The type_of_constraint delineates that because
    # the implementation for extractive vs. abstractive heavily differs
    def __init__(self, type_of_constraint): 
        self.type_of_constraint = type_of_constraint

    @abstractmethod 
    def next(self, context): 
        """
        Regardless of underlying implementation, after sampling you'll 
        need to update globals for the next iteration of the sampling loop
        e.g. advancing suffix automata 1 step, updating starting continuations 
        """
        pass 

    @abstractmethod
    def execute_runtime(self, context : ProactivePromptContext): 
        """
        This is the actual algorithm for enforcing the constraint i.e., masking. 
        """
        pass 


class ProactiveEnforcementGeneric(ProactiveEnforcement): 
    def __init__(self, type_of_constraint):
        super().__init__(type_of_constraint)

    def next(self, contexts : ProactivePromptContext):
        start_indices = contexts[0].start_indices 
        offset = contexts[0].offset  
        token_str = contexts[0].next_token_str 
        token_len = len(token_str)
        input = contexts[0].input
        contexts[0].start_indices = [i for i in start_indices if i + offset + token_len <= len(input) and input[i + offset : i + offset + token_len] == token_str]
        
        # Update offset for subsequent iteration, this should happen after you set start indices otherwise you'll be double-counting.
        contexts[0].offset += len(token_str)
        return contexts

    def execute_runtime(self, context : ProactivePromptContext):
        vocab = context.tokenizer.get_vocab() 
        start_indices = context.start_indices 
        offset = context.offset
        input = context.input

        for token_str, token_id in vocab.items():

            valid_token = False
        
            for i in start_indices:
                token_len = len(token_str) 

                if (i + offset + token_len <= len(input) and input[i + offset : i + offset + token_len] == token_str):
                    valid_token = True
                    break 
            
            if not valid_token:
                context.logits[:, token_id] = float('-inf') 

        return context


class ProactiveEnforcementAutomata(ProactiveEnforcement): 
    def __init__(self, type_of_constraint):
        super().__init__(type_of_constraint) 

    def next(): 
        pass  

    def execute_runtime(context : ProactivePromptContext): 
        pass