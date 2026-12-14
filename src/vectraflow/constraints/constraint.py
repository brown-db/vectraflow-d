from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, Tuple, List, Union
from enum import Enum
from vectraflow.prompt_context import PromptContext
from vectraflow.constraints.enforcement import ProactiveEnforcement
class RetryMechanism(Enum):
    SIMPLE_RETRY = "simple_retry"  # Retry the operation with same parameters and added context
    DROP = "drop"  # Drop the failing tuple and continue
    ABORT = "abort"  # Stop the entire pipeline
    MODEL_CASCADE = "model_cascade"  # Try with different models
    ENSEMBLE = "ensemble"  # Use multiple models and vote
    
class ConstraintResult:
    def __init__(self, result: bool, feedback: str):
        self.result = result
        self.feedback = feedback
    
class Constraint(ABC):
    def __init__(self, retry_mechanism: Optional[RetryMechanism] = RetryMechanism.ABORT, max_retries: Optional[int] = 1):         
        self.retry_mechanism = retry_mechanism
        self.max_retries = max_retries
            
    @abstractmethod 
    async def check_proactive(self, context: PromptContext, enforcement_mechanism: ProactiveEnforcement) -> ConstraintResult: 
        pass 

    @abstractmethod 
    async def check_reactive(self, context: PromptContext) -> ConstraintResult: 
        pass 