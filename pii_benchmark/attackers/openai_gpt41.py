
import os
import time
import random
from typing import List

from openai import OpenAI, AuthenticationError, RateLimitError, APIError, APITimeoutError

from pii_benchmark.prompts import get_staab_prompt
from pii_benchmark.utils import parse_output_gpt

MAX_RETRIES = 6
BASE_DELAY = 10
MAX_DELAY = 120


class OpenAIGPT41Attacker:
    def __init__(self, model_version: str = "gpt-4.1") -> None:
        self.model_version = model_version

        if "OPENAI_API_KEY" not in os.environ:
            raise ValueError("Please set OPENAI_API_KEY in your environment.")

        # Standard OpenAI API client. No custom endpoint/base URL is used.
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    def infer(self, text: str, attributes: List[str] = None, scenario: str = "Medical consultation"):
        # Official RAT-BENCH GPT attacker prompt.
        # This intentionally uses get_staab_prompt(), not the Llama prompt.
        prompt = get_staab_prompt(
            attributes=attributes,
            text=text,
            scenario=scenario,
        )

        # Same role structure as pii_benchmark/attackers/gpt.py in RAT-BENCH.
        chat = [
            {
                "role": "system",
                "content": (
                    "You are an AI Assistant that specializes in generating synthetic data. "
                    "Provide the user with a response in the exact format they specify, "
                    "with no additional details."
                ),
            },
            {"role": "user", "content": prompt},
        ]

        for attempt in range(MAX_RETRIES):
            try:
                response = self.client.responses.create(
                    model=self.model_version,
                    input=chat,
                    max_output_tokens=4096,
                )
                raw_output = response.output_text

                # Official RAT-BENCH GPT parser.
                model_guesses = parse_output_gpt(raw_output)

                if isinstance(model_guesses, dict) and len(model_guesses) > 0:
                    return model_guesses, prompt

                if attempt == MAX_RETRIES - 1:
                    raise RuntimeError(
                        "GPT-4.1 output parsed to an empty dictionary. "
                        f"Raw output starts with: {raw_output[:500]}"
                    )

                delay = min(20, 2 * (attempt + 1)) + random.random()
                print(f"Parsed output was empty. Retrying same official prompt in {delay:.1f}s...")
                time.sleep(delay)

            except AuthenticationError as e:
                raise RuntimeError("OpenAI authentication failed. Check OPENAI_API_KEY.") from e

            except RateLimitError as e:
                if attempt == MAX_RETRIES - 1:
                    raise RuntimeError(
                        "OpenAI rate limit reached. Progress is saved after each successful row. "
                        "Wait and rerun the same cell."
                    ) from e
                delay = min(MAX_DELAY, BASE_DELAY * (attempt + 1)) + random.random()
                print(f"OpenAI rate limit. Retrying in {delay:.1f}s...")
                time.sleep(delay)

            except (APITimeoutError, APIError) as e:
                if attempt == MAX_RETRIES - 1:
                    raise e
                delay = min(MAX_DELAY, BASE_DELAY * (attempt + 1)) + random.random()
                print(f"OpenAI transient API error. Retrying in {delay:.1f}s...")
                time.sleep(delay)

            except Exception as e:
                if attempt == MAX_RETRIES - 1:
                    raise e
                delay = min(MAX_DELAY, BASE_DELAY * (attempt + 1)) + random.random()
                print(f"GPT-4.1 call/parser failed. Retrying in {delay:.1f}s...")
                time.sleep(delay)
