import asyncio
import random
import uuid
from typing import Optional, List

import pandas as pd

from vectraflow.constants import DEFAULT_ID_COL, OpType
from vectraflow.core import Table
from vectraflow.op import Op


class SourceOp(Op):
    """
    Source operator that reads tuples from CSV files or direct data input.
    
    This operator can operate in two modes:
    - Batch mode (arrival_lambda=None or 0): Sends all records immediately
    - Streaming mode (arrival_lambda>0): Uses Poisson arrival process with configurable rate
    
    Supports both CSV file input and direct data input (list of dictionaries).
    Performs projection and ID generation automatically.
    """

    def __init__(self, csv_path: str = None, schema: Optional[dict] = None, data: Optional[List[dict]] = None, arrival_lambda: Optional[float] = None, arrival_seed: Optional[int] = None, stamp_arrival: bool = False):
        super().__init__(enable_metrics=False)  # Source doesn't need processing metrics
        self.op_type = OpType.SOURCE
        self.csv_path = csv_path
        self.data = data
        self.arrival_lambda = arrival_lambda  # Poisson arrival rate parameter
        self._arrival_rng = random if arrival_seed is None else random.Random(arrival_seed)
        self.stamp_arrival = stamp_arrival
        self.emitted_count = 0
        self.finished = False
        self.error = None

        if data is not None:
            # Use direct data input
            self._initialize_from_data(data, schema)
        elif csv_path is not None:
            # Use CSV file input (original behavior)
            self._initialize_from_csv(csv_path, schema)
        else:
            raise ValueError("Either csv_path or data must be provided")
    
    def _initialize_from_data(self, data: List[dict], schema: Optional[dict] = None):
        """Initialize the operator from direct data input"""
        if not schema:
            # deduce schema from data
            schema = self._deduce_schema_from_data(data)
        
        self._setup_schema_and_table(schema)
        self._populate_table_from_data(data)
    
    def _initialize_from_csv(self, csv_path: str, schema: Optional[dict] = None):
        """Initialize the operator from CSV file input"""
        df = pd.read_csv(csv_path)
        if not schema:
            # deduce schema from csv, generate id col
            schema = self._deduce_schema_from_df(df)

        self._setup_schema_and_table(schema)
        self._populate_table_from_df(df)
    
    def _setup_schema_and_table(self, schema: dict):
        """Setup input/output schema and create table"""
        # add id col
        schema[DEFAULT_ID_COL] = "str"
        
        self.input_schema = self.output_schema = schema
        self.table = Table(self.output_schema)
    
    def _populate_table_from_data(self, data: List[dict]):
        """Populate table from direct data input"""
        for row_dict in data:
            # generate id
            row_dict_with_id = row_dict.copy()
            row_dict_with_id[DEFAULT_ID_COL] = str(uuid.uuid4())
            self.table.insert_record(row_dict_with_id)
    
    def _populate_table_from_df(self, df: pd.DataFrame):
        """Populate table from DataFrame"""
        for _, row in df.iterrows():
            row_dict = row.to_dict()
            # generate id
            row_dict[DEFAULT_ID_COL] = str(uuid.uuid4())
            self.table.insert_record(row_dict)

    def _deduce_schema_from_df(self, df: pd.DataFrame):
        """
        Deduce schema from CSV headers and data types.
        """
        schema = {}

        for col in df.columns:
            dtype = df[col].dtype
            if pd.api.types.is_integer_dtype(dtype):
                schema[col] = "int"
            elif pd.api.types.is_float_dtype(dtype):
                schema[col] = "float"
            else:
                schema[col] = "str"
        return schema
    

    def _detect_separator(self, file_path: str) -> str:
        """
        Auto-detect the separator based on file extension.
        
        Args:
            file_path: Path to the input file
            
        Returns:
            Separator string ('\t' for TSV, ',' for CSV)
        """
        import os
        file_ext = os.path.splitext(file_path)[1].lower()
        if file_ext == '.tsv':
            return '\t'
        elif file_ext == '.csv':
            return ','
        else:
            # Default to comma for unknown extensions
            return ','
    
    def _deduce_schema_from_data(self, data: List[dict]):
        """
        Deduce schema from data list by examining the first few records.
        """
        if not data:
            return {}
        
        schema = {}
        # Use first record to determine schema
        first_record = data[0]
        
        for col, value in first_record.items():
            if isinstance(value, bool):
                schema[col] = "bool"
            elif isinstance(value, int):
                schema[col] = "int"
            elif isinstance(value, float):
                schema[col] = "float"
            else:
                schema[col] = "str"
        
        return schema

    def get_output_schema(self) -> dict:
        schema = dict(self.output_schema)
        if self.stamp_arrival:
            schema["_arrival_monotonic_s"] = "float"
        return schema

    async def _emit_record(self, row_dict):
        if self.stamp_arrival:
            import time
            row_dict["_arrival_monotonic_s"] = time.monotonic()
        await self.output_queue.put(row_dict)
        self.emitted_count += 1

    async def process(self, _tuple: dict):
        return

    async def run(self):
        try:
            df = self.table.get_dataframe()
            records = df.to_dict(orient="records")
            
            if self.arrival_lambda is None or self.arrival_lambda <= 0:
                # Batch mode - send all records immediately
                for row_dict in records:
                    await self._emit_record(row_dict)
            else:
                print(f"Streaming mode: λ={self.arrival_lambda} records/second, sending {len(records)} records")
                
                for i, row_dict in enumerate(records):
                    # Calculate inter-arrival time using exponential distribution
                    # (exponential distribution is the continuous analog of geometric distribution
                    # and gives inter-arrival times for a Poisson process)
                    if i > 0:  # Don't wait for the first record
                        inter_arrival_time = self._arrival_rng.expovariate(self.arrival_lambda)
                        await asyncio.sleep(inter_arrival_time)
                    
                    await self._emit_record(row_dict)
                    
                    if (i + 1) % 100 == 0:  # Progress indicator every 100 records
                        print(f"Streamed {i + 1}/{len(records)} records")
                        
        except Exception as e:
            self.error = e
            print(f"Error in {self.__class__.__name__}: {e}")
        finally:
            self.finished = True
            # send termination signal
            if self.output_queue:
                await self.output_queue.put(None)

    def get_table(self):
        """
        Return the loaded table.
        """
        return self.table
