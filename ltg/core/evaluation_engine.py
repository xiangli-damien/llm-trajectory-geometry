from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..utils.types import GenerationMetrics


class EvaluationEngine:
    @staticmethod
    def compute_generation_metrics(
        scores: Optional[List[torch.Tensor]],
        generated_token_ids: Optional[List[int]] = None,
    ) -> GenerationMetrics:
        if not scores:
            return GenerationMetrics(max_probability=0.0, perplexity=float("inf"), entropy=0.0)

        max_probs = []
        entropies = []
        chosen_logprobs = []

        gen_ids = generated_token_ids or []
        T_ppl = min(len(scores), len(gen_ids))

        for step_idx, logits in enumerate(scores):
            row = logits[0].to(torch.float32)
            probs = F.softmax(row, dim=-1)

            max_probs.append(float(probs.max().item()))

            ent = -(probs * torch.log2(probs.clamp_min(1e-12))).sum().item()
            entropies.append(float(ent))

            if step_idx < T_ppl:
                tok_id = int(gen_ids[step_idx])
                p_tok = probs[tok_id].clamp_min(1e-12)
                chosen_logprobs.append(float(torch.log(p_tok).item()))

        avg_max_prob = float(np.mean(max_probs)) if max_probs else 0.0
        avg_entropy = float(np.mean(entropies)) if entropies else 0.0
        ppl = float(np.exp(-float(np.mean(chosen_logprobs)))) if chosen_logprobs else float("inf")

        return GenerationMetrics(max_probability=avg_max_prob, perplexity=ppl, entropy=avg_entropy)