from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, Tuple, List, Union, Callable
from vectraflow.constraints.constraint import Constraint, RetryMechanism
# from vectraflow.constraints.grounding.exact_match import ExactMatchConstraint
from vectraflow.constraints.enforcement import ProactiveEnforcement
from vectraflow.prompt_context import PromptContext
import torch

class ConstraintManager(ABC):
    def __init__(self, constraints: List[Constraint]):
        self.constraints = constraints

    @abstractmethod 
    async def check(self, contexts: List[PromptContext], **kwargs) -> Tuple[bool, List[PromptContext]]:
        pass 

class ReactiveConstraintManager(ConstraintManager):

    def __init__(self, constraints: List[Constraint]): 
        super().__init__(constraints) 
    
    async def check(self, contexts: List[PromptContext]) -> Tuple[bool, List[PromptContext]]:
        if not self.constraints or not contexts:
            return True, contexts
        
        filtered_ctx = []
        
        for ctx in contexts: 
            constraint_passed = True
            for constraint in self.constraints:
                is_valid = await constraint._check_reactive(ctx)
                
                if is_valid:
                    continue
                    
                retry_mechanism = constraint.retry_mechanism

                match retry_mechanism:
                    case RetryMechanism.ABORT:
                        # raise ValueError(f"Abort: {type(constraint).__name__} failed")
                        return False, []
                    case RetryMechanism.DROP:
                        constraint_passed = False
                        break
                    case RetryMechanism.SIMPLE_RETRY: # TODO: implement simple retry (use generator callback)
                        raise NotImplementedError("Simple retry not implemented")
                    case RetryMechanism.MODEL_CASCADE:
                        raise NotImplementedError("Model cascade not implemented")
                    case RetryMechanism.ENSEMBLE:
                        raise NotImplementedError("Ensemble not implemented")
            
            if constraint_passed:
                filtered_ctx.append(ctx)
        
        return True, filtered_ctx


class ProactiveConstraintManager(ConstraintManager): 

    def __init__(self, constraints: List[Constraint], enforcement_runtime : ProactiveEnforcement): 
        super().__init__(constraints) 
        self.enforcement_runtime = enforcement_runtime

    async def check(self, contexts: List[PromptContext], **kwargs) -> Tuple[bool, List]:
        for context in contexts: 
            for constraint in self.constraints:
                context = await constraint.check_proactive(context, self.enforcement_runtime)
        return contexts