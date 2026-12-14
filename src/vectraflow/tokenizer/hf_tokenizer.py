from vectraflow.tokenizer.tokenizer import Tokenizer
from transformers import AutoTokenizer
from typing import List 

class HFTokenizer(): 

    def __init__(self, model_name, **kwargs):
        """
        This is just a wrapper class that designates which of the HF tokenizers to use 
        based on the model_name provided. 

        TODO: To extrapolate this to other models, could just make the find_tokenizer
        method a switch instead of if/else. Or use a different design pattern
        """ 
        self.tokenizer = self.find_tokenizer(model_name, **kwargs) 

    def find_tokenizer(self, model_name, **kwargs): 
        if model_name == "Qwen/Qwen2.5-7B-Instruct":
            return QwenTokenizer(model_name, **kwargs)
        elif model_name == "gpt2": 
            return GPT2Tokenizer(model_name, **kwargs)
        else: 
            raise ValueError("Tokenizer for specified model name not implemented yet!")

class QwenTokenizer(Tokenizer): 
    def __init__(self, model_name, **kwargs): 
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
        self.messages = [{"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."}, {"role": "user", "content": None}]

    def get_vocab(self): 
        return self.tokenizer.get_vocab()

    def stop_token(self) -> List:
        return ["<|im_end|>", "<|endoftext|>"] 
        # return [self.tokenizer.eos_token_id]

    def encode(self, input_text):
        self.messages[1]["content"] = input_text
        text = self.tokenizer.apply_chat_template(self.messages, tokenize=False, add_generation_prompt=True)
        return self.tokenizer([text], return_tensors="pt") # Returns a dict not a list of tensor ids 

    def decode(self, token_ids): 
        return self.tokenizer.decode(token_ids)

class GPT2Tokenizer(Tokenizer): 
    def __init__(self, model_name, **kwargs):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)

    def get_vocab(self): 
        return self.tokenizer.get_vocab()

    def stop_token(self) -> List:
        return ["<|endoftext|>"] 
        # return [self.tokenizer.eos_token_id]

    def encode(self, input_text): 
        return self.tokenizer(input_text, return_tensors="pt")

    def decode(self, token_ids): 
        return self.tokenizer.decode(token_ids)