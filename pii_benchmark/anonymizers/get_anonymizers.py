from typing import List

from pii_benchmark.anonymizers.anonymizer import Anonymizer
from pii_benchmark.anonymizers.gemini import GeminiAnonymizer
from pii_benchmark.anonymizers.presidio import PresidioAnonymizer
from pii_benchmark.anonymizers.scrubadub import ScrubadubAnonymizer
from pii_benchmark.anonymizers.gpt_anon import GPTAnonymizer
from pii_benchmark.anonymizers.tem import TEMAnonymizer

def get_anonymizer(method: str, attributes: List[str]=None, **kwargs) -> Anonymizer:
    match method:
        case "presidio":
            return PresidioAnonymizer()
        case "gemini":
            return GeminiAnonymizer(
                attributes=[
                    "SSN",
                    "phone number",
                    "credit card number",
                    "email",
                    "name",
                    "address",
                ],
                model_version=kwargs["gemini_version"], 
                prompt_type="anthropic_attributes",
            )
        case "gemini_basic":
            return GeminiAnonymizer(attributes=None, prompt_type="anthropic", model_version=kwargs["gemini_version"])
        case "gemini_full":
            return GeminiAnonymizer(attributes=["SSN", "phone number", "credit card number", "email", "name", "address", \
                                            "race", "citizenship status", "educational attainment", "state of residence", "occupation", \
                                            "marital status", "employment status", "date of birth", "age"], model_version=kwargs["gemini_version"], 
                                    prompt_type="anthropic_attributes")
        case "scrubadub":
            return ScrubadubAnonymizer(attributes=attributes)
        case "gpt":
            return GPTAnonymizer(attributes=["SSN", "phone number", "credit card number", "email", "name", "address"],
                                 prompt_type="anthropic_attributes", model_version=kwargs["gpt_version"])
        case "gpt_basic":
            return GPTAnonymizer(attributes=None, prompt_type="anthropic", model_version=kwargs["gpt_version"])
        case "gpt_full":
            return GPTAnonymizer(attributes=["SSN", "phone number", "credit card number", "email", "name", "address", \
                                            "race", "citizenship status", "educational attainment", "state of residence", "occupation", \
                                            "marital status", "employment status", "date of birth", "age"],
                                 prompt_type="anthropic_attributes", model_version=kwargs["gpt_version"])
        case "gpt_attributes_direct":
            return GPTAnonymizer(prompt_type="anthropic_attributes_direct", attributes=attributes, model_version=kwargs["gpt_version"])
        case "gpt_attributes_all":
            return GPTAnonymizer(prompt_type="anthropic_attributes_all", attributes=None, model_version=kwargs["gpt_version"])
        case "gpt_rescriber":
            return GPTAnonymizer(attributes=None, prompt_type="rescriber", model_version=kwargs["gpt_version"])
        case "gpt_clio":
            return GPTAnonymizer(attributes=None, prompt_type="clio", model_version=kwargs["gpt_version"])
        case "tem":
            return TEMAnonymizer(epsilon=kwargs["epsilon"])
        #### new anonymizer here
        
