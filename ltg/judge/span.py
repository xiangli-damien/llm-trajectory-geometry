from typing import List, Optional, Tuple


class SpanMapper:
    @staticmethod
    def map_quote_to_token_span(tokenizer, token_ids: List[int], text_raw: str, quote: str) -> Optional[Tuple[int, int]]:
        if not quote or not text_raw:
            return None

        occurrences = []
        start = 0
        while True:
            pos = text_raw.find(quote, start)
            if pos == -1:
                break
            occurrences.append((pos, pos + len(quote)))
            start = pos + 1
        if not occurrences:
            return None

        char_start, char_end = occurrences[-1]

        try:
            enc = tokenizer(text_raw, add_special_tokens=False, return_offsets_mapping=True)
            if list(enc["input_ids"]) != token_ids:
                return SpanMapper._fallback_mapping(tokenizer, token_ids, char_start, char_end)

            offsets = enc["offset_mapping"]
            start_tok = None
            end_tok = None

            for i, (ts, te) in enumerate(offsets):
                if ts <= char_start < te:
                    start_tok = i
                if ts < char_end <= te:
                    end_tok = i + 1
                    break

            if start_tok is not None and end_tok is not None:
                return (start_tok, end_tok)
        except Exception:
            pass

        return SpanMapper._fallback_mapping(tokenizer, token_ids, char_start, char_end)

    @staticmethod
    def _fallback_mapping(tokenizer, token_ids: List[int], char_start: int, char_end: int) -> Optional[Tuple[int, int]]:
        cumulative = ""
        start_tok = None
        end_tok = None

        for i, tid in enumerate(token_ids):
            tok_text = tokenizer.decode([tid], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            prev_len = len(cumulative)
            cumulative += tok_text
            cur_len = len(cumulative)

            if start_tok is None and cur_len > char_start:
                start_tok = i
            if prev_len < char_end <= cur_len:
                end_tok = i + 1
                break

        if start_tok is not None and end_tok is None:
            end_tok = len(token_ids)

        if start_tok is not None and end_tok is not None:
            return (start_tok, end_tok)
        return None