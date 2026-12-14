from vectraflow.model import ModelClient
from vectraflow.constants import DEFAULT_MOCK_TIME_PER_CALL
from typing import Optional, List, Dict
import asyncio
import csv

class MockClient(ModelClient):
    def __init__(self):
        self.time_per_call = DEFAULT_MOCK_TIME_PER_CALL
        self.prompt_to_response = {} # {prompt: response}
        self.load_prompt_to_response()
        
    async def complete(
        self, system_prompt: str, user_prompt: str, output_schema: Optional[Dict] = None, **kwargs
    ) -> List[str]:
        # Add a delay between calls
        await asyncio.sleep(self.time_per_call)
        
        key = system_prompt
        if key in self.prompt_to_response:
            return [f'{{"Creatinine": {self.prompt_to_response[key]}}}']
        else:
            return ["Not found in prompt_to_response"]
        
    async def complete_batch(
        self, system_prompts: List[str], user_prompts: List[str], output_schema: Optional[Dict] = None, **kwargs
    ) -> List[List[str]]:
        # Use asyncio.gather to call complete for each prompt pair
        responses = await asyncio.gather(
            *(
                self.complete(system_prompt, user_prompt, output_schema)
                for system_prompt, user_prompt in zip(system_prompts, user_prompts)
            )
        )
        return responses

    def load_prompt_to_response(self):
        """Load prompt-response pairs from CSV file"""
        csv_path = "testdata/medcalc_creatinine.csv"
        try:
            with open(csv_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    note = row["Patient Note"].strip()
                    creatinine = row["Creatinine"].strip()
                    self.prompt_to_response[note] = creatinine
        except FileNotFoundError:
            print("Warning: medcalc_creatinine.csv file not found")
            self.prompt_to_response.clear()
