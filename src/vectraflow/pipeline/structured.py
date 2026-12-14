"""Runtime validation shared by structured generative operator adapters."""

import json


def validate_fields(record, fields):
    for key, dtype in fields.items():
        allowed = {"str": (str,), "int": (int,), "float": (float, int), "bool": (bool,)}[dtype]
        if type(record.get(key)) not in allowed:
            raise ValueError("output type mismatch")
    json.dumps(record, allow_nan=False)
