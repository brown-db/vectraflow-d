from abc import ABC, abstractmethod
from typing import List, Optional


class AggImpl(ABC):
    @abstractmethod
    def get_output_schema(self) -> dict:
        pass

    @abstractmethod
    async def process_tuples(self, tuples: List[dict]) -> Optional[dict]:
        pass

    @abstractmethod
    async def finalize(self) -> dict:
        pass
