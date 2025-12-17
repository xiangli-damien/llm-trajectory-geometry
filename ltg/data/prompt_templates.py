from dataclasses import dataclass
from typing import Optional


@dataclass
class PromptTemplate:
    template: str
    supports_multilingual: bool = False


class PromptTemplateManager:
    TEMPLATES = {
        "gsm8k": PromptTemplate(
            template=(
                "Solve this math problem. Give the reasoning steps before giving the final answer "
                'on the last line by itself in the format of "Answer:". Do not add anything other than '
                'the integer answer after "Answer:".\n\nQuestion:\n{question}\n'
            )
        ),
        "mgsm": PromptTemplate(
            template=(
                "Solve this math problem. Give the reasoning steps before giving the final answer "
                'on the last line by itself in the format of "Answer:". Do not add anything other than '
                'the integer answer after "Answer:".\n\nQuestion:\n{question}\n'
            ),
            supports_multilingual=True,
        ),
        "math": PromptTemplate(
            template="Question: {question}\nPlease reason step by step, and put your final answer within \\boxed{{}}.\n"
        ),
        "mmlu": PromptTemplate(
            template=(
                "Answer the following multiple choice question. The last line of your response should be "
                "of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. "
                "Think step by step before answering.\n\nQuestion:\n{question}\n"
            )
        ),
        "belebele": PromptTemplate(
            template=(
                "Answer the following multiple choice reading-comprehension question. The last line of your "
                "response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER "
                "is one of ABCD. Please fully understand the passage and give explanations step by step before answering.\n\n"
                "{question}\n"
            )
        ),
        "commonsenseqa": PromptTemplate(
            template=(
                "Answer the following multiple choice common-sense reasoning question. The last line of your "
                "response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER "
                "is one of ABCDE. Think step by step and output the reasoning process before answering.\n\n{question}\n"
            )
        ),
        "hotpotqa": PromptTemplate(
            template=(
                "Answer the following multi-hop reasoning question. Think step by step and provide your reasoning process. "
                "The last line of your response should be of the following format: 'Answer: $ANSWER' (without quotes) where "
                "ANSWER is the final answer.\n\nQuestion:\n{question}\n"
            )
        ),
        "theoremqa": PromptTemplate(
            template=(
                "Please read a math problem, and then think step by step to derive the answer. "
                "The answer is decided by Answer Type.\n"
                "If Answer type in [bool], answer needs to be True or False.\n"
                "Else if Answer type in [integer, float], answer needs to be numerical.\n"
                "Else if Answer type in [list of integer, list of float], answer needs to be list like [2,3,4].\n"
                "Else if Answer type in [option], answer needs to be an option like (a), (b), (c), (d).\n"
                "Output the answer in your final sentence like 'Therefore, the answer is ...'.\n\n"
                "### Question:\n{question}\n\n### Answer_type: {answer_type}\n"
            )
        ),
        "xquad": PromptTemplate(
            template=(
                "Answer the question based on the passage. Only use information from the passage.\n\n"
                "Passage:\n{context}\n\nQuestion: {question}\n"
            ),
            supports_multilingual=True,
        ),
        "mlqa": PromptTemplate(
            template=(
                "Answer the question based on the passage. Only use information from the passage.\n\n"
                "Passage:\n{context}\n\nQuestion: {question}\n"
            ),
            supports_multilingual=True,
        ),
        "halueval": PromptTemplate(
            template=(
                "Answer the following question based on the given context. Be accurate and do not add information not supported by the context.\n\n"
                "Context:\n{context}\n\nQuestion: {question}\n"
            )
        ),
    }

    ANSWER_PREFIXES = {
        "en": "Answer",
        "zh": "答案",
        "de": "Antwort",
        "es": "Respuesta",
        "fr": "Réponse",
        "ja": "答え",
        "ru": "Ответ",
    }

    def get_prompt(
        self,
        dataset: str,
        question: str,
        answer_type: Optional[str] = None,
        language: str = "en",
        context: Optional[str] = None,
    ) -> str:
        dataset = dataset.lower()
        tmpl = self.TEMPLATES.get(dataset, PromptTemplate(template="{question}")).template

        # mgsm: localize "Answer:"
        if dataset == "mgsm" and language != "en" and language in self.ANSWER_PREFIXES:
            tmpl = tmpl.replace("Answer:", f"{self.ANSWER_PREFIXES[language]}:")

        prompt = tmpl.replace("{question}", question)

        if "{answer_type}" in prompt:
            prompt = prompt.replace("{answer_type}", str(answer_type or ""))

        if "{context}" in prompt:
            prompt = prompt.replace("{context}", str(context or ""))

        return prompt