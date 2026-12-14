import asyncio
from abc import ABC, abstractmethod
from typing import List, Optional

from vectraflow.constants import DEFAULT_PROMPT_BATCH_SIZE
from vectraflow.core import Table
from vectraflow.op.join_impl.join_impl import BatchJoinImpl
from vectraflow.op.op import Op


class JoinOp(Op, ABC):
    def __init__(self, enable_metrics: bool = True, instance_name: Optional[str] = None):
        super().__init__(enable_metrics=enable_metrics, instance_name=instance_name)
        self.error = None
        self.left_input_queue: asyncio.Queue[dict] = None
        self.right_input_queue: asyncio.Queue[dict] = None

    @abstractmethod
    async def run(self):
        pass


class BatchJoinOp(JoinOp):
    """
    Batch join, performs join until both left and right tables are materialized
    """

    def __init__(
        self,
        left_schema: dict,
        right_schema: dict,
        join_impl: BatchJoinImpl,
        enable_metrics: bool = True,
        instance_name: Optional[str] = None,
    ):
        super().__init__(enable_metrics=enable_metrics, instance_name=instance_name)
        self.left_table = Table(left_schema)
        self.right_table = Table(right_schema)
        self.join_impl = join_impl

    def get_output_schema(self) -> dict:
        return self.join_impl.get_output_schema()

    async def process(self, _tuples: List[dict]) -> Optional[List[dict]]:
        pass

    async def __get_inputs_all(self):
        """
        read all inputs into left and right tables
        """

        async def read_queue_all(queue: asyncio.Queue, table: Table):
            while True:
                item = await queue.get()
                if item is None:
                    break
                table.insert_record(item)

        await asyncio.gather(
            # read left table
            read_queue_all(self.left_input_queue, self.left_table),
            # read right table
            read_queue_all(self.right_input_queue, self.right_table),
        )

    async def run(self):
        try:
            await self.__get_inputs_all()
            results = await self.join_impl.finalize(self.left_table, self.right_table)
            await self._put_output_batch(results)
        except Exception as e:
            self.error = e
            self._print_exception_info(e)
        finally:
            # send termination signal
            if self.output_queue:
                await self.output_queue.put(None)


class StreamJoinOp(JoinOp):
    """
    Stream join, performs streaming joins
    """

    def __init__(self):
        raise NotImplementedError
