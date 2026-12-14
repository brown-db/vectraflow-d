import asyncio 
import torch 
from typing import List, Dict, Any, LiteralString, Optional

from vectraflow.model import ModelClient
from vectraflow.constraints.enforcement_utils.distribution_utils import greedy_sample, multinomial_sample, top_k_sample, mask_logits, iterate_enforcement_runtime
from vectraflow.tokenizer.hf_tokenizer import HFTokenizer
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM
from vectraflow.constraints.constraint_manager import ConstraintManager, ProactiveConstraintManager
from vectraflow.prompt_context import PromptContext, ProactivePromptContext
import os 
import json 

os.environ["FLASH_ATTENTION"] = "0" 

class TransformerClient(ModelClient): 
    def __init__(self, model_name: str) -> None:
        """
        This is the class wrapping HuggingFace Transformer models. 
        """
        # Old tokenizer code, if the below fails then try using this.
        # self.model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True).eval()
        # self.tokenizer = AutoTokenizer.from_pretrained(model_name) 

        # This is guaranteed to work with GPT2
        self.tokenizer = HFTokenizer(model_name=model_name, trust_remote_code=True).tokenizer 
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto") 
        self.temperature = 0.0

    async def complete(
        self, system_prompt: str, user_prompt: str, input : Dict, constraint_manager : ConstraintManager, output_schema: Optional[Dict] = None 
    ) -> List[str]:
        
        if not input: 
            raise ValueError("Input was not provided for the model!")
        
        i = {}
        for key, value in input.items():
            # If the key is __id__, skip it, we don't want a bunch of weird hash tokens
            # as valid continuations in the model output. Those aren't part of the input proper.
            if key == "__id__": continue
            i[key] = value
        input = str(i).replace("'", '"')

        generated_tokens = []
        start_indices = [i for i in range(len(input))]
        contexts = [ProactivePromptContext(start_indices=start_indices, tokenizer=self.tokenizer, past_key_values=None, input=input, logits=None, offset=0, next_token_str=None, llm_prompt=None, feedback=None)]
        prompt = self.tokenizer.encode(system_prompt)

        while True:
            with torch.no_grad():
                # Generate logits by running the model
                # If there are any past key values that indicates we should just use the last token in the prompt as input, otherwise use the entire prompt.
                model_input = prompt["input_ids"][:, -1].unsqueeze(0) if contexts[0].past_key_values else prompt["input_ids"]
                output = self.model(input_ids=model_input, attention_mask=prompt["attention_mask"], past_key_values=contexts[0].past_key_values, use_cache=True) 
                
                # Update the context values
                contexts[0].past_key_values = output.past_key_values
                contexts[0].logits = output.logits[:, -1, :] 

            # Mask the logits as necessary, sample from the masked logits, decode the result, iterate your enforcement runtime 
            contexts = await mask_logits(constraint_manager=constraint_manager, contexts=contexts)

            # Sample the next token, decode it
            next_token_id = greedy_sample(logits=contexts[0].logits)
            contexts[0].next_token_str = self.tokenizer.decode(next_token_id.item())

            # Iterate the backend enforcement runtime
            contexts = iterate_enforcement_runtime(constraint_manager=constraint_manager, contexts=contexts)

            # This is an equivalent condition to detecting a stop token - there aren't any more tokens you 
            # can generate and the last one is moot, so just break out of the loop. If you don't do this, 
            # you'll get a bunch of weird tokens sampled since all of their probabilities are -inf.
            if len(contexts[0].start_indices) == 0:
                break 

            # Check whether or not the decoded token is the stop token, if it is then discontinue the loop otherwise update fields for the next iteration.
            if contexts[0].next_token_str in self.tokenizer.stop_token(): 
                break
            else:
                # Concatenate the decoded tokens back to the original prompt, add them to the generated tokens, update the attn mask
                generated_tokens.append(contexts[0].next_token_str) 
                prompt["input_ids"] = torch.cat([prompt["input_ids"], next_token_id], dim=-1)
                prompt["attention_mask"] = torch.cat([prompt["attention_mask"], torch.ones((1,1), dtype=torch.long)], dim=-1)

        # Post-process the output for JSON format. If you don't do this, then you'll get an error
        # because if you look at [src/vectraflow/generator/generator.py] the expected output is in JSON format.
        # You'll see this fails
        print(generated_tokens)
        if not generated_tokens[0] == "{":
            output_str = '{"example_field": "' + ("".join(generated_tokens)).replace("'", '"')
        if not generated_tokens[len(generated_tokens) - 1] == "}":
            output_str += '"}'
        return [output_str]

    async def complete_batch(
        self, system_prompts: List[str], user_prompts: List[str], inputs : Optional[List], constraint_manager: Optional[ConstraintManager], output_schema: Optional[Dict] = None, **kwargs
    ) -> List[List[str]]:
        
        responses = await asyncio.gather(
            *(
                self.complete(system_prompt, user_prompt, input, constraint_manager, output_schema)
                for system_prompt, user_prompt, input in zip(system_prompts, user_prompts, inputs)
            )
        )
        return responses