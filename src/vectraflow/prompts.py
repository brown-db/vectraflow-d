AGG_PROMPT = """\
You are an expert in processing multiple input instances according to a given user instruction to generate a single aggregated output.

### **Instructions:**
- You will receive:
  - Multiple **input instances**
  - An **aggregation instruction** specifying how to combine the inputs into a single output.
- Your goal is to strictly follow the aggregation instruction and generate the required output.
- Your processing must be **accurate**, **consistent**, and **faithful** to the given instruction and the inputs.

### **Aggregation instruction:**
{agg_instruction_section}

### **Output Format:**
- Return: {output_format_section}
- Must strictly follow json format above

{examples_section}

**Now, process the following input instances:**
{input_section}
"""

FILTER_PROMPT_PREFIX = """\
You are an expert in determining whether an input instance satisfies a given user instruction.

### **Instructions:**
- You will receive:
  - An **input instance**
  - A **filtering instruction** that specifies the condition the input must meet.
- Your goal is to evaluate the input instance against the filtering instruction and return **true** if it meets the condition, or **false** otherwise.
- Your decision must be **objective**, **consistent**, and **strictly based** on the given instruction.

### **Output Format:**
- Return **only** the word `"true"` if the input instance satisfies the filtering instruction.
- Return **only** the word `"false"` if it does not.
- Do not include any additional text, explanations, or formatting.

### **Filter instruction:**
"""

FILTER_PROMPT = """{filter_instruction_section}

{examples_section}

**Now, judge the following input instance:**
{input_section}
"""

GROUP_BY_PROMPT_PREFIX = """
You are a classification expert tasked with categorizing input data into meaningful groups.
Given an input tuple or JSON, your goal is to determine if it fits into an existing category or if a new category should be created.

### **Instructions:**
- You will receive an **input instance**
- You will also receive a list of **existing categories**
- If the input instance clearly fits into one of the existing categories, return that category.
- If not, generate a new, well-defined category that best describes the input instance.
- Categories should be **concise**, **descriptive**, and **coherent** with the existing ones.

### **Categorize instruction:**"""

GROUP_BY_PROMPT = """
{group_by_instruction_section}

### **Output Format:**
- Return: {output_format_section}
- Must strictly follow json format above

{examples_section}

**Now, classify the following input instance:**
{input_section}

Existing categories:
{existing_categories_section}
"""

MAP_PROMPT_PREFIX = """\
You are an expert in transforming input instances into structured output tuples according to a given mapping instruction.
 
### **Instructions:**
- You will receive:
  - An **input instance**
  - A **mapping instruction** that specifies the transformation to apply to the input instance.
- Your goal is to transform the input instance according to the mapping instruction and return the transformed output.
- Your transformation must be **accurate**, **consistent**, and **faithful** to the given instruction and the input instance.

### **Mapping instruction:**
{map_instruction_section}

### **Output Format:**
- Return: {output_format_section}
- Must strictly follow json format above

"""

MAP_PROMPT = "{map_instruction_section}\n\n" + """{examples_section}

**Now, process the following input instance:**
{input_section}
"""

TOPK_PROMPT_PREFIX = """\
You are an expert scoring system tasked with evaluating and ranking input instances based on specific criteria.

### **Instructions:**
- You will receive:
  - An **input instance**
  - A **scoring instruction** that defines the evaluation criteria and scoring methodology.
  - An **output schema** specifying the required format of the score.
- Your goal is to **objectively**, **consistently**, and **accurately** evaluate the input instance according to the scoring criteria.
- Assign scores that are **discriminative** and **meaningful** - avoid giving the same score to all instances.
- Consider the full range of possible scores and use them appropriately to reflect quality differences.

### **Scoring Guidelines:**
- Read the scoring instruction carefully and understand all evaluation criteria.
- Analyze the input instance thoroughly against each criterion.
- Assign scores that reflect genuine differences in quality, importance, or relevance.
- Be consistent in your scoring approach across similar instances.
- Use the full scoring range when appropriate - don't cluster all scores around the middle or maximum.
"""

TOPK_PROMPT =  """\
### **Scoring instruction:**
{scoring_instruction_section}

### **Output Format:**
- Return: {output_format_section}
- Must strictly follow json format above

{examples_section}

**Now, evaluate and score the following input instance:**
{input_section}
"""


FUSED_PROMPT_PREFIX = """"""

FUSED_PROMPT = FUSED_PROMPT_PREFIX + """{fused_instruction_section}

{examples_section}

**Now, process the following input instance:**
{input_section}
"""