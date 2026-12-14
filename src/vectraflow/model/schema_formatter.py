from typing import Dict, Any, ClassVar
from .custom_types import CustomType, BinaryInt, StockCompany, Sentiment, Industry


class JSONSchemaTypes:
    """Mapping from Python types to JSON schema types"""
    TYPE_MAPPING: ClassVar[Dict] = {
        # Python type objects
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        # String literals used throughout the codebase (e.g. {"impact_score": "float"})
        "str": "string",
        "int": "integer",
        "float": "number",
        "bool": "boolean",
        "string": "string",
        "integer": "integer",
        "number": "number",
        "boolean": "boolean",
    }
    
    @staticmethod
    def get_schema_property(key: str, value: Any) -> dict:
        """Generate schema property for a given type and key"""
        # Check if it's a CustomType instance
        if isinstance(value, CustomType):
            return value.get_schema_property(key)
        # Check if it's a CustomType class (like StockCompany, Sentiment, etc.)
        elif isinstance(value, type) and issubclass(value, CustomType):
            # Create an instance to get the schema property
            instance = value()
            return instance.get_schema_property(key)
        else:
            schema_type = JSONSchemaTypes.TYPE_MAPPING.get(value, "string")
            return {
                "type": schema_type,
                "description": f"The {key} field"
            }


class SchemaFormatter:
    """Base class for model-specific schema formatting"""
    def format_schema(self, output_schema: Dict) -> Dict[str, Any]:
        """
        Convert output schema to model-specific format.
        
        Args:
            output_schema: Dictionary mapping field names to their Python types
                         e.g., {"name": str, "age": int}
        
        Returns:
            Dict[str, Any]: JSON schema in the format required by specific LLM provider
        """
        raise NotImplementedError
    
    def format_array_schema(self, output_schema: Dict, array_size: int) -> Dict[str, Any]:
        """
        Convert output schema to array format for tuple batching.
        
        Args:
            output_schema: Dictionary mapping field names to their Python types
            array_size: Expected number of items in the array
        
        Returns:
            Dict[str, Any]: Array JSON schema in the format required by specific LLM provider
        """
        raise NotImplementedError


class OpenAISchemaFormatter(SchemaFormatter):
    """
    Formats schema for OpenAI API's JSON schema validation.
    Implements OpenAI's structured output format as described in:
    https://platform.openai.com/docs/guides/structured-outputs
    """
    
    def format_schema(self, output_schema: Dict) -> Dict[str, Any]:
        json_schema = {
            "name": "operator_response",
            "schema": {
                "type": "object",
                "properties": {},
                "required": list(output_schema.keys()),
                "additionalProperties": False
            },
            "strict": True
        }
        
        # Convert each field to its JSON schema representation
        for key, value in output_schema.items():
            json_schema["schema"]["properties"][key] = JSONSchemaTypes.get_schema_property(key, value)
        
        return json_schema
    
    def format_array_schema(self, output_schema: Dict, array_size: int) -> Dict[str, Any]:
        """Format array schema for OpenAI structured output"""
        # First create the object schema for individual items
        object_schema = {
            "type": "object",
            "properties": {},
            "required": list(output_schema.keys()),
            "additionalProperties": False
        }
        
        for key, value in output_schema.items():
            object_schema["properties"][key] = JSONSchemaTypes.get_schema_property(key, value)
        
        # OpenAI strict mode: root must be object, no minItems/maxItems/description
        json_schema = {
            "name": "operator_batch_response",
            "schema": {
                "type": "object",
                "properties": {
                    "results": {
                        "type": "array",
                        "items": object_schema
                    }
                },
                "required": ["results"],
                "additionalProperties": False
            },
            "strict": True
        }
        
        return json_schema


class OllamaSchemaFormatter(SchemaFormatter):
    """
    Formats schema for Ollama API's structured output.
    """
    
    def format_schema(self, output_schema: Dict) -> Dict[str, Any]:
        if not output_schema:
            return {}
            
        json_schema = {
            "type": "object",
            "properties": {},
            "required": list(output_schema.keys()),
            "additionalProperties": False
        }
        
        for key, value in output_schema.items():
            prop = JSONSchemaTypes.get_schema_property(key, value)
            # Ollama doesn't need descriptions, so remove them
            if "description" in prop:
                del prop["description"]
            json_schema["properties"][key] = prop
        
        return json_schema
    
    def format_array_schema(self, output_schema: Dict, array_size: int) -> Dict[str, Any]:
        """Format array schema for Ollama structured output"""
        if not output_schema:
            return {}
            
        # Create object schema for individual items
        object_schema = {
            "type": "object",
            "properties": {},
            "required": list(output_schema.keys()),
            "additionalProperties": False
        }
        
        for key, value in output_schema.items():
            prop = JSONSchemaTypes.get_schema_property(key, value)
            # Ollama doesn't need descriptions, so remove them
            if "description" in prop:
                del prop["description"]
            object_schema["properties"][key] = prop
        
        # Create array schema
        array_schema = {
            "type": "array",
            "items": object_schema,
            "minItems": array_size,
            "maxItems": array_size
        }
        
        return array_schema


class VLLMSchemaFormatter(SchemaFormatter):
    """
    Formats schema for VLLM API's structured output.
    VLLM expects the format described in:
    https://docs.vllm.ai/en/v0.10.1/examples/online_serving/structured_outputs.html
    """
    
    def format_schema(self, output_schema: Dict) -> Dict[str, Any]:
        if not output_schema:
            return {}
            
        # Create the object schema for individual items
        object_schema = {
            "type": "object",
            "properties": {},
            "required": list(output_schema.keys()),
            "additionalProperties": False
        }
        
        for key, value in output_schema.items():
            object_schema["properties"][key] = JSONSchemaTypes.get_schema_property(key, value)
        
        # VLLM expects the response_format structure
        json_schema = {
            "type": "json_schema",
            "json_schema": {
                "name": "operator_response",
                "schema": object_schema
            }
        }
        
        return json_schema
    
    def format_array_schema(self, output_schema: Dict, array_size: int) -> Dict[str, Any]:
        """Format array schema for VLLM structured output"""
        if not output_schema:
            return {}
            
        # Create object schema for individual items
        object_schema = {
            "type": "object",
            "properties": {},
            "required": list(output_schema.keys()),
            "additionalProperties": False
        }
        
        for key, value in output_schema.items():
            object_schema["properties"][key] = JSONSchemaTypes.get_schema_property(key, value)
        
        # Create array schema following vLLM format
        array_schema = {
            "type": "json_schema",
            "json_schema": {
                "name": "operator_batch_response",
                "schema": {
                    "type": "array",
                    "minItems": array_size,
                    "maxItems": array_size,
                    "items": object_schema
                }
            }
        }
        
        return array_schema

