from typing import Any, Dict, Optional, List
import torch 
from abc import abstractmethod

class PromptContext:
 
    def __init__() -> None:
        pass 

    @abstractmethod 
    def to_dict(self) -> Dict[str, Any]:
        pass 

class ReactivePromptContext(PromptContext):
    """
    A minimal prompt context that stores:
      1) input_schema
      2) output_schema
      3) input_tuple 
      4) output_tuple 
      5) llm_prompt
      6) feedback
    """

    def __init__(
        self,
        input_schema: dict,
        output_schema: dict,
        input_tuple: dict,
        output_tuple: dict,
        llm_prompt: str,
        feedback: str = ""
    ) -> None:
        self.input_schema = input_schema
        self.output_schema = output_schema
        self.input_tuple = input_tuple
        self.output_tuple = output_tuple
        self.llm_prompt = llm_prompt
        self.feedback = feedback

    def to_dict(self) -> Dict[str, Any]:
        """
        Return a dictionary representation of the prompt context.
        """
        return {
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
            "input_tuple": self.input_tuple,
            "output_tuple": self.output_tuple,
            "llm_prompt": self.llm_prompt,
        }
    
class ProactivePromptContext(PromptContext):
    def __init__(
            self,  
            tokenizer,
            past_key_values,
            input: str,
            start_indices : List,
            logits : torch.Tensor, 
            offset: int,  
            next_token_str: str, 
            llm_prompt: Optional[str], 
            feedback: Optional[str] = ""
        ) -> None: 
        """ 
        1) start_indices - these are valid continuations for the next token to generate based on 
        where you currently are in the input string. 

        2) past_key_values - designates whether you should just use the last token in the prompt
        as input or the entire prompt itself. In the first iteration use the whole prompt. In subsequent
        iterations just use the last token you've generated in the loop.

        3) input - this is your input string. Doesn't need to be 'persisted' across generations,
        it just needs to be passed into other classes for proper valid continuation generation.

        4) tokenizer - your tokenizer for encoding/decoding. Doesn't need to be 'persisted' across generations,
        it just needs to be passed into other classes.

        5) next_token_str - this can honestly be stripped out? It's just the next token string you've 
        generated.

        6) offset - this needs to be persisted across generations so you can update where you are in 
        the input string properly.

        TODO: llm_prompt, feedback (optional for automata, keep or no?)

        - tokenizer: this is the tokenizer 
        """
        self.tokenizer = tokenizer
        self.input = input 
        self.past_key_values = past_key_values
        self.start_indices = start_indices 
        self.next_token_str = next_token_str 
        self.offset = offset 
        self.logits = logits 
        self.llm_prompt = llm_prompt 
        self.feedback = feedback 

    def to_dict(self) -> Dict[str, Any]: 
        """
        Return a dictionary representation of the prompt context, this only 
        includes the most relevant information for debugging/logging purposes.
        """
        return { 
            "input": self.input, 
            "tokenizer": self.tokenizer,
            "next_token_str": self.next_token_str, 
            "start_indices": self.start_indices, 
            "logits": self.logits
        }
