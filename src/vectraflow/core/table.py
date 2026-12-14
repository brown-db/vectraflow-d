import json
from typing import Any, List

import pandas as pd

from vectraflow.constants import DEFAULT_ID_COL


class Table:
    def __init__(self, schema_json: dict):
        """
        Initialize the class with a schema and an empty DataFrame.
        :param schema_json: JSON dictionary defining the schema.
        """
        self.schema = schema_json
        # add default id column
        self.schema[DEFAULT_ID_COL] = "str"
        dtype_mapping = {
            "int": "int64",
            "float": "float64",
            "bool": "bool",
            "str": "str",
            "object": "object",
            "timestamp": "datetime64[ns]",
            "array": "object",
        }
        self.schema_dtype = {
            col: dtype_mapping[typ] for col, typ in self.schema.items()
        }
        self.df = pd.DataFrame(columns=self.schema.keys()).astype(self.schema_dtype)
        # index on id
        self.df.set_index(DEFAULT_ID_COL)

    def insert_record(self, record: dict):
        """
        Inserts a new record (JSON format) into the DataFrame, enforcing schema constraints.
        :param record: Dictionary representing a data record.
        """
        # Validate that all required keys are present
        missing_keys = set(self.df.columns) - set(record.keys())
        if DEFAULT_ID_COL not in record.keys():
            raise ValueError(f"ID column must be included when inserting")
        if missing_keys:
            raise ValueError(f"Missing keys: {missing_keys}")

        # Convert types based on schema
        for key, dtype in self.schema_dtype.items():
            try:
                if dtype == "int64":
                    record[key] = int(record[key])
                elif dtype == "float64":
                    record[key] = float(record[key])
                elif dtype == "datetime64[ns]":
                    record[key] = pd.to_datetime(record[key])
                elif dtype == "object" and isinstance(self.schema[key], dict):
                    record[key] = (
                        json.loads(record[key])
                        if isinstance(record[key], str)
                        else record[key]
                    )
                elif dtype == "object" and isinstance(self.schema[key], list):
                    record[key] = (
                        json.loads(record[key])
                        if isinstance(record[key], str)
                        else record[key]
                    )
            except (ValueError, TypeError):
                raise ValueError(f"Invalid type for {key}, expected {dtype}")

        # Only retain fields as specified in the input schema
        record_projected = {key: record[key] for key in self.schema.keys()}

        self.df = pd.concat(
            [self.df, pd.DataFrame([record_projected])], ignore_index=True
        )

    def get_dataframe(self) -> pd.DataFrame:
        """
        Returns the current DataFrame.
        """
        return self.df

    def get_schema(self) -> dict:
        """
        Returns the schema as a dictionary.
        """
        return self.schema_dtype

    def get_ids(self) -> List[Any]:
        return self.df[DEFAULT_ID_COL].to_list()
