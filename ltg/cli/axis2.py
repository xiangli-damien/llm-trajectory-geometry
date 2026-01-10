#!/usr/bin/env python3
import argparse
from pathlib import Path
from ..analysis.axis2 import Axis2RunSpec, run_axis2


def main():
    parser = argparse.ArgumentParser(description="Run Axis2 span-based analysis")
    
    parser.add_argument("--run-dir", type=str, required=True, help="Run directory")
    parser.add_argument("--model", type=str, required=True, help="Model name")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name")
    parser.add_argument("--language", type=str, default="en", help="Language")
    
    parser.add_argument("--label-col", type=str, default="is_correct", 
                        choices=["is_correct", "has_hallucination"])
    parser.add_argument("--positive-is", type=int, default=1)
    
    parser.add_argument("--span-variants", nargs="+", default=None,
                        help="Span variants to test (default: all standard variants)")
    
    parser.add_argument("--inclusive-end", action="store_true", 
                        help="Use inclusive end for spans")
    parser.add_argument("--answer-col", type=str, default="answer_span_tok")
    parser.add_argument("--hall-col", type=str, default="hallucination_spans_tok")
    
    parser.add_argument("--save-sample-scores", action="store_true", default=True)
    parser.add_argument("--verify-consistency", action="store_true", default=True)
    
    parser.add_argument("--verbose", action="store_true", default=True)
    
    args = parser.parse_args()
    
    spec = Axis2RunSpec(
        run_dir=args.run_dir,
        model=args.model,
        dataset=args.dataset,
        language=args.language,
        label_col=args.label_col,
        positive_is=args.positive_is,
        span_variants=args.span_variants,
        inclusive_end=args.inclusive_end,
        answer_col=args.answer_col,
        hall_col=args.hall_col,
        save_sample_scores=args.save_sample_scores,
        verify_consistency=args.verify_consistency,
        verbose=args.verbose,
    )
    
    out_dir = run_axis2(spec)
    print(f"\nAnalysis complete. Results saved to: {out_dir}")


if __name__ == "__main__":
    main()