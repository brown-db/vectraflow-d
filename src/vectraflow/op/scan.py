from typing import Optional

from vectraflow.constants import DEFAULT_PROMPT_BATCH_SIZE, DEFAULT_ID_COL, OpType
from vectraflow.core import Table
from vectraflow.op import Op


class ScanOp(Op):
    def __init__(self, table: Table, output_schema: Optional[dict] = None, batch_size: int = DEFAULT_PROMPT_BATCH_SIZE):
        """
        scans a given table, performs projection according to output schema
        """
        self.id = None
        self.output_queue = None
        self.table = table
        self.op_type = OpType.SCAN
        self.batch_size = batch_size  # How many records to send at a time

        if output_schema:
            # ensure id column specified
            output_schema[DEFAULT_ID_COL] = "str"

        # if schema not provided, return all tuples from table
        self.output_schema = (
            self.table.get_schema() if not output_schema else output_schema
        )

    def get_output_schema(self) -> dict:
        return self.output_schema

    async def process(self, _tuple: dict):
        return

    async def run(self):
        try:
            df = self.table.get_dataframe()

            def batch_generator(df, batch_size):
                for i in range(0, len(df), batch_size):
                    yield df.iloc[i : i + batch_size].to_dict(orient="records")

            for batch in batch_generator(df, self.batch_size):
                records_projected = [
                    {key: record[key] for key in self.output_schema.keys()}
                    for record in batch
                ]
                await self._put_output_batch(records_projected)
                
        except Exception as e:
            print(f"Error in {self.__class__.__name__}: {e}")
        finally:
            # send termination signal
            if self.output_queue:
                await self.output_queue.put(None)
