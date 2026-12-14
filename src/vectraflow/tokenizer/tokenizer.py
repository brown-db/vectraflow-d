from abc import ABC, abstractmethod
from typing import List

class Tokenizer(ABC): 

    @abstractmethod 
    def stop_token() -> List: 
        """Return the stop token for the tokenizer/model pair"""
        pass 
    
    @abstractmethod 
    def encode(input_text):  
        """Encode a given string to token id"""
        pass 

    @abstractmethod 
    def decode(token_ids):
        """Decode token to string representation"""
        pass 
