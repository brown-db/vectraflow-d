"""
Custom Types for VectraFlow Schema Validation

This module provides custom types that can be used in output schemas
to enforce specific enum values for LLM outputs.
"""

from typing import List


class CustomType:
    """Base class for custom types with enum values"""
    
    def __init__(self, enum_values: List, description: str = None):
        self.enum_values = enum_values
        self.description = description or f"Enum with values: {enum_values}"
    
    def get_schema_property(self, key: str) -> dict:
        """Generate schema property for this custom type"""
        # Determine the type based on the first enum value
        if self.enum_values and isinstance(self.enum_values[0], int):
            schema_type = "integer"
        else:
            schema_type = "string"
        
        return {
            "type": schema_type,
            "enum": self.enum_values,
            "description": self.description
        }


class StockCompany(CustomType):
    """Special type for stock company classification with specific enum values"""
    
    def __init__(self):
        super().__init__(
            enum_values=["AAPL", "TSLA", "MSFT", "NVDA"],
            description="Stock company classification"
        )


class Sentiment(CustomType):
    """Special type for sentiment classification"""
    
    def __init__(self):
        super().__init__(
            enum_values=["POSITIVE", "NEGATIVE"],
            description="Sentiment classification"
        )


class Industry(CustomType):
    """Special type for industry classification"""
    
    def __init__(self):
        enum_values = [
            "TECHNOLOGY", "HEALTHCARE", "FINANCE", "ENERGY", 
            "CONSUMER_GOODS", "INDUSTRIAL", "MATERIALS", "UTILITIES"
        ]
        super().__init__(
            enum_values=enum_values,
            description="Industry classification"
        )


class BinaryInt(CustomType):
    """Special type for binary integers (0 or 1)"""
    
    def __init__(self):
        super().__init__(
            enum_values=[0, 1],
            description="Binary classification value (0 or 1)"
        )
