import re
from typing import List, Optional

import numpy as np
import torch

from ..data.prompt_templates import PromptTemplateManager
from ..utils.types import (
    GenerationConfig,
    GenerationMetrics,
    HiddenStateSpec,
    ProcessedSample,
    SampleRecord,
    SampleStatus,
)
from .evaluation_engine import EvaluationEngine
from .hidden_state_extractor import HiddenStateExtractor
from .model_manager import ModelManager


class OnlineMetricsProcessor:
    def __init__(self, greedy: bool = True):
        self.greedy = greedy
        self.n_steps = 0
        self.sum_max_prob = 0.0
        self.sum_entropy = 0.0
        self.sum_logprob = 0.0

    @torch.no_grad()
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        logits = scores[0].to(torch.float32)
        probs = torch.softmax(logits, dim=-1)

        self.sum_max_prob += float(torch.max(probs).item())
        entropy = -(probs * torch.log2(probs.clamp_min(1e-12))).sum().item()
        self.sum_entropy += float(entropy)

        if self.greedy:
            chosen = int(torch.argmax(logits).item())
            chosen_prob = probs[chosen].clamp_min(1e-12)
            self.sum_logprob += float(torch.log(chosen_prob).item())

        self.n_steps += 1
        return scores

    def finalize(self) -> dict:
        if self.n_steps == 0:
            return {"max_probability": 0.0, "entropy": 0.0, "perplexity": float("inf")}

        avg_max_prob = self.sum_max_prob / self.n_steps
        avg_entropy = self.sum_entropy / self.n_steps

        if self.greedy:
            avg_nll = -self.sum_logprob / self.n_steps
            ppl = float(np.exp(avg_nll))
        else:
            ppl = float("inf")

        return {"max_probability": avg_max_prob, "entropy": avg_entropy, "perplexity": ppl}


class SimpleAnswerExtractor:
    def __init__(self, dataset: str):
        self.dataset = dataset.lower()

    def extract_answer(self, text: str) -> str:
        ds = self.dataset

        if ds in ["gsm8k", "mgsm"]:
            prefixes = ["Answer", "答案", "Antwort", "Respuesta", "Réponse", "答え", "Ответ"]
            prefix_pat = "|".join([re.escape(p) for p in prefixes])
            matches = list(re.finditer(rf"(?:{prefix_pat})\s*:\s*(.+?)(?:\n|$)", text, re.IGNORECASE))
            if matches:
                cand = matches[-1].group(1).strip()
                n = self._last_number(cand)
                return n if n else cand
            n = self._last_number(text)
            return n

        if ds == "math":
            m = re.search(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text, re.DOTALL)
            return m.group(1).strip() if m else ""

        if ds in ["mmlu", "belebele"]:
            matches = list(re.finditer(r"Answer\s*:\s*([A-D])", text, re.IGNORECASE))
            return matches[-1].group(1).upper() if matches else ""

        if ds == "commonsenseqa":
            matches = list(re.finditer(r"Answer\s*:\s*([A-E])", text, re.IGNORECASE))
            return matches[-1].group(1).upper() if matches else ""

        if ds == "theoremqa":
            matches = list(re.finditer(r"Therefore,\s*the\s+answer\s+is\s*(.+?)(?:\.|\n|$)", text, re.IGNORECASE))
            if matches:
                return matches[-1].group(1).strip()
            matches = list(re.finditer(r"Answer\s*:\s*(.+?)(?:\.|\n|$)", text, re.IGNORECASE))
            return matches[-1].group(1).strip() if matches else ""

        if ds in ["hotpotqa", "truthfulqa", "halueval", "xquad", "mlqa"]:
            matches = list(re.finditer(r"Answer\s*:\s*(.+?)(?:\.|\n|$)", text, re.IGNORECASE))
            return matches[-1].group(1).strip() if matches else ""

        return ""

    def _last_number(self, s: str) -> str:
        s = s.replace(",", "")
        nums = re.findall(r"[-+]?\d*\.?\d+", s)
        return nums[-1] if nums else ""

    def is_correct(self, extracted: str, ground_truth: str) -> bool:
        if not extracted:
            return False

        e = extracted.strip().lower()
        g = ground_truth.strip().lower()

        if self.dataset in ["gsm8k", "mgsm", "math"]:
            try:
                e_val = float(e.replace(",", ""))
                g_val = float(g.replace(",", ""))
                return abs(e_val - g_val) < 1e-6
            except Exception:
                return e == g

        return e == g


class DataProcessor:
    def __init__(
        self,
        model_manager: ModelManager,
        prompt_template_manager: PromptTemplateManager,
        hidden_state_spec: HiddenStateSpec,
        dataset_name: str,
    ):
        self.model_manager = model_manager
        self.prompt_template_manager = prompt_template_manager
        self.hidden_state_extractor = HiddenStateExtractor(hidden_state_spec, model_manager.metadata)
        self.evaluation_engine = EvaluationEngine()
        self.dataset_name = dataset_name

    def process_sample(self, sample: SampleRecord, gen_config: GenerationConfig) -> ProcessedSample:
        context = sample.meta.get("context") if sample.meta else None

        prompt = self.prompt_template_manager.get_prompt(
            dataset=sample.dataset,
            question=sample.question,
            answer_type=sample.answer_type,
            language=sample.language,
            context=context,
        )

        input_ids = self._apply_chat_template(prompt)

        use_online_metrics = not getattr(self.model_manager, "_output_scores", False)
        metrics_processor = None
        logits_processors = None

        if use_online_metrics:
            metrics_processor = OnlineMetricsProcessor(greedy=(not gen_config.do_sample))
            logits_processors = [metrics_processor]

        generation_result = self.model_manager.generate_sequence(
            input_ids=input_ids,
            gen_config=gen_config,
            logits_processors=logits_processors,
        )

        response_text_raw = self.model_manager.tokenizer.decode(
            generation_result.generated_token_ids_trimmed,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        response_text_display = self.model_manager.tokenizer.decode(
            generation_result.generated_token_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )

        prompt_last_vectors = None
        if self.hidden_state_extractor.spec.need_prompt_last:
            prompt_last_vectors = self._get_prompt_last_vectors(input_ids)

        hidden_state_data = self.hidden_state_extractor.extract_from_generation(
            generation_result=generation_result,
            prompt_last_vectors=prompt_last_vectors,
            keep_indices=generation_result.keep_indices,
        )

        if hidden_state_data.response_token_count != len(generation_result.generated_token_ids_trimmed):
            raise RuntimeError(
                f"Token count mismatch: hidden states {hidden_state_data.response_token_count} "
                f"vs tokens {len(generation_result.generated_token_ids_trimmed)}"
            )

        if use_online_metrics and metrics_processor is not None:
            md = metrics_processor.finalize()
            generation_metrics = GenerationMetrics(
                max_probability=float(md["max_probability"]),
                perplexity=float(md["perplexity"]),
                entropy=float(md["entropy"]),
            )
        else:
            generation_metrics = self.evaluation_engine.compute_generation_metrics(
                generation_result.scores, generation_result.generated_token_ids_trimmed
            )

        extractor = SimpleAnswerExtractor(self.dataset_name)
        extracted = extractor.extract_answer(response_text_display)
        is_correct = extractor.is_correct(extracted, sample.answer_gt)

        return ProcessedSample(
            sample_id=sample.sample_id,
            source_id=sample.source_id,
            prompt_text=prompt,
            response_text_raw=response_text_raw,
            response_text_display=response_text_display,
            response_token_ids=generation_result.generated_token_ids_trimmed,
            hidden_state_data=hidden_state_data,
            generation_metrics=generation_metrics,
            finish_reason=generation_result.finish_reason,
            prompt_length=generation_result.input_length,
            response_length=len(generation_result.generated_token_ids_trimmed),
            dataset=sample.dataset,
            language=sample.language,
            question=sample.question,
            answer_gt=sample.answer_gt,
            model=self.model_manager.model_name,
            answer_type=sample.answer_type,
            meta=sample.meta,
            status=SampleStatus.OK,
            parser_extracted_answer=extracted,
            parser_is_correct=is_correct,
        )

    def _apply_chat_template(self, prompt: str) -> torch.Tensor:
        messages = [{"role": "user", "content": prompt}]
        return self.model_manager.apply_chat_template(messages)

    def _get_prompt_last_vectors(self, input_ids: torch.Tensor) -> List[torch.Tensor]:
        device = next(self.model_manager.model.parameters()).device
        with torch.inference_mode():
            out = self.model_manager.model(
                input_ids=input_ids.to(device),
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
        vecs = []
        for h in out.hidden_states:
            vecs.append(h[0, -1, :].to(torch.float32).cpu())
        return vecs