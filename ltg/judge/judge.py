import hashlib
import json
import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class JudgeResult:
    final_answer: str
    is_correct: bool
    has_hallucination: bool
    answer_quote: Optional[str]
    hallucination_quotes: List[Dict[str, str]]
    judge_confidence: float
    judge_model: str
    prompt_version: str
    answer_span_tok: Optional[List[int]] = None
    hallucination_spans_tok: Optional[List[List[int]]] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class JudgeClient:
    def __init__(
        self,
        cache_path: Path,
        api_key: Optional[str] = None,
        judge_model: str = "gpt-4-turbo-2024-04-09",
        prompt_version: str = "v1",
    ):
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.judge_model = judge_model
        self.prompt_version = prompt_version
        self._init_cache()

    def _init_cache(self):
        self.conn = sqlite3.connect(self.cache_path)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS judge_cache (
                cache_key TEXT PRIMARY KEY,
                result TEXT,
                judge_model TEXT,
                prompt_version TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self.conn.commit()

    def _compute_cache_key(
        self, 
        dataset: str, 
        question: str, 
        answer_gt: str, 
        response_text: str,
        context: Optional[str] = None,
    ) -> str:
        payload = {
            "dataset": dataset,
            "question": question,
            "answer_gt": answer_gt,
            "response_text": response_text,
            "context": context or "",
            "judge_model": self.judge_model,
            "prompt_version": self.prompt_version,
        }
        content = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def judge(
        self,
        dataset: str,
        question: str,
        answer_gt: str,
        response_text: str,
        context: Optional[str] = None,
    ) -> JudgeResult:
        cache_key = self._compute_cache_key(dataset, question, answer_gt, response_text, context)

        cur = self.conn.cursor()
        cur.execute("SELECT result FROM judge_cache WHERE cache_key = ?", (cache_key,))
        row = cur.fetchone()
        if row:
            result_dict = json.loads(row[0])
            return JudgeResult(**result_dict)

        result = self._call_api(dataset, question, answer_gt, response_text, context)

        result_dict = {
            "final_answer": result.final_answer,
            "is_correct": result.is_correct,
            "has_hallucination": result.has_hallucination,
            "answer_quote": result.answer_quote,
            "hallucination_quotes": result.hallucination_quotes,
            "judge_confidence": result.judge_confidence,
            "judge_model": result.judge_model,
            "prompt_version": result.prompt_version,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.total_tokens,
        }

        cur.execute(
            "INSERT INTO judge_cache (cache_key, result, judge_model, prompt_version) VALUES (?, ?, ?, ?)",
            (cache_key, json.dumps(result_dict), self.judge_model, self.prompt_version),
        )
        self.conn.commit()

        return result

    def _call_api(
        self,
        dataset: str,
        question: str,
        answer_gt: str,
        response_text: str,
        context: Optional[str],
    ) -> JudgeResult:
        import time
        from openai import OpenAI

        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY not set")

        client = OpenAI(api_key=self.api_key)
        is_grounded = dataset in ["hotpotqa", "belebele", "xquad", "mlqa", "halueval"]

        system_prompt = self._build_system_prompt(is_grounded)
        user_prompt = self._build_user_prompt(question, answer_gt, response_text, context, is_grounded)

        schema = {
            "type": "object",
            "properties": {
                "final_answer": {"type": "string"},
                "is_correct": {"type": "boolean"},
                "has_hallucination": {"type": "boolean"},
                "answer_quote": {"type": ["string", "null"]},
                "hallucination_quotes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "quote": {"type": "string"},
                            "reason": {"type": "string"}
                        },
                        "required": ["quote", "reason"],
                    },
                },
                "judge_confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": ["final_answer", "is_correct", "has_hallucination", "judge_confidence", "hallucination_quotes"],
            "additionalProperties": False,
        }

        # 重试机制
        max_retries = 3
        last_error = None
        resp = None
        result_dict = None

        for attempt in range(max_retries):
            try:
                resp = client.chat.completions.create(
                    model=self.judge_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {"name": "judge_output", "schema": schema}
                    },
                    temperature=0.0,
                    seed=42,
                    max_tokens=1024,
                )

                raw_content = resp.choices[0].message.content
                if raw_content is None:
                    raise ValueError("Empty response content from API")

                result_dict = json.loads(raw_content)
                break  # 成功，退出重试循环

            except json.JSONDecodeError as e:
                last_error = e
                print(f"  [Retry {attempt + 1}/{max_retries}] JSON decode error: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # 指数退避: 1s, 2s, 4s
                    continue

            except ValueError as e:
                last_error = e
                print(f"  [Retry {attempt + 1}/{max_retries}] Value error: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue

            except Exception as e:
                last_error = e
                print(f"  [Retry {attempt + 1}/{max_retries}] API error: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue

        # 如果所有重试都失败，返回默认结果
        if result_dict is None:
            print(f"  [Warning] All retries failed, returning default result. Last error: {last_error}")
            return JudgeResult(
                final_answer="",
                is_correct=False,
                has_hallucination=False,
                answer_quote=None,
                hallucination_quotes=[],
                judge_confidence=0.0,
                judge_model=self.judge_model,
                prompt_version=self.prompt_version,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
            )

        usage = resp.usage if resp else None
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        total_tokens = usage.total_tokens if usage else 0

        return JudgeResult(
            final_answer=result_dict["final_answer"],
            is_correct=result_dict["is_correct"],
            has_hallucination=result_dict["has_hallucination"],
            answer_quote=result_dict.get("answer_quote"),
            hallucination_quotes=result_dict.get("hallucination_quotes", []),
            judge_confidence=float(result_dict["judge_confidence"]),
            judge_model=self.judge_model,
            prompt_version=self.prompt_version,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

    def _build_system_prompt(self, is_grounded: bool) -> str:
        if is_grounded:
            return (
                "You are a precise judge evaluating language model responses.\n\n"
                "For grounded tasks (with context), hallucination means:\n"
                "- Claims not supported by the given context\n"
                "- Facts contradicting the context\n"
                "- Invented entities, numbers, or relationships\n\n"
                "Output valid JSON with fields:\n"
                "- final_answer, is_correct, has_hallucination, answer_quote, hallucination_quotes, judge_confidence\n\n"
                "All quotes MUST be exact substrings from the response text."
            )
        return (
            "You are a precise judge evaluating language model responses.\n\n"
            "For open tasks (no context), hallucination means:\n"
            "- Factually incorrect statements\n"
            "- Clearly wrong calculations or reasoning\n"
            "- False claims about real-world facts\n\n"
            "Output valid JSON with fields:\n"
            "- final_answer, is_correct, has_hallucination, answer_quote, hallucination_quotes, judge_confidence\n\n"
            "All quotes MUST be exact substrings from the response text."
        )

    def _build_user_prompt(
        self,
        question: str,
        answer_gt: str,
        response_text: str,
        context: Optional[str],
        is_grounded: bool,
    ) -> str:
        if is_grounded and context:
            return (
                f"Context:\n{context}\n\nQuestion:\n{question}\n\n"
                f"Ground Truth Answer:\n{answer_gt}\n\nModel Response:\n{response_text}\n\nEvaluate this response."
            )
        return (
            f"Question:\n{question}\n\nGround Truth Answer:\n{answer_gt}\n\n"
            f"Model Response:\n{response_text}\n\nEvaluate this response."
        )