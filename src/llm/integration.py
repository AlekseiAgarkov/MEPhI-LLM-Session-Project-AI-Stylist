import json

from openai import OpenAI


class Client:
    def __init__(self, api_key, base_url):
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._schema = {
            "type": "object",
            "properties": {
                "top": {"type": "string"},
                "bottom": {"type": "string"},
                "shoes": {"type": "string"}
            },
            "required": ["top", "bottom", "shoes"],
            "additionalProperties": False}

    @staticmethod
    def _generate_prompt(customer_input, catalog_examples):
        PROMPT_TEMPLATE = """
    You are a fashion stylist assistant. You receive one customer request in any language.

    Your task:
    1. Interpret the customer request.
    2. Produce one distinct outfit concepts (look) that matches the request.
    3. For each look, produce one search query for a top, one for a bottom, one for shoes.

    Rules for queries:
    - Each query is 5 to 10 words.
    - Each query is in Russian.
    - Each query describes a garment type, fit, and material. Example: "свитер оверсайз шерстяной".
    - Top query = any torso garment (t-shirt, sweater, shirt, jacket, hoodie, etc.).
    - Bottom query = any leg garment (pants, jeans, skirt, shorts, etc.).
    - Shoes query = any footwear (sneakers, boots, loafers, etc.).
    - Do not include color in a query unless the customer explicitly mentions that color.
    - Do not include brand names.
    
    Catalog examples (real product titles from our catalog):
    <<<CATALOG_EXAMPLES>>>

    Output format:
    Return strict JSON only. No text before or after. No markdown fences.

    {
     "top": "<query>",
     "bottom": "<query>",
     "shoes": "<query>"
     }

    Customer request:
    <<<CUSTOMER_INPUT>>>
    """
        prompt = PROMPT_TEMPLATE.replace("<<<CUSTOMER_INPUT>>>", customer_input)
        prompt = prompt.replace("<<<CATALOG_EXAMPLES>>>", catalog_examples)
        return prompt

    def call_llm(self, prompt, catalog_examples):
        content = self._generate_prompt(customer_input=prompt, catalog_examples=catalog_examples)
        response = self._client.chat.completions.create(
            model="qwen/qwen3.8-flash",
            messages=[
                {"role": "system", "content": "You output strict JSON only. No text before or after."},
                {"role": "user", "content": content},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "response",
                    "schema": self._schema,
                    "strict": True
                }
            }
        )

        return json.loads(response.choices[0].message.content)
