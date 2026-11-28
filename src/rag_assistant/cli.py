"""Command line interface.

    rag index sample_docs/            # build the index into .index/
    rag ask "How do I make an Airflow task idempotent?"
    rag eval eval/questions.jsonl     # retrieval hit-rate and MRR
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from rag_assistant.evaluation import evaluate_retrieval, load_questions
from rag_assistant.pipeline import RAGPipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag", description="Ask questions about your documents")
    parser.add_argument("--index", default=".index", help="index directory")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_index = sub.add_parser("index", help="index a folder of .md/.txt/.pdf files")
    p_index.add_argument("folder")
    p_index.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="bm25")
    p_index.add_argument("--chunk-words", type=int, default=120)

    p_ask = sub.add_parser("ask", help="ask a question")
    p_ask.add_argument("question")
    p_ask.add_argument("-k", type=int, default=4)
    p_ask.add_argument("--json", action="store_true")

    p_eval = sub.add_parser("eval", help="evaluate retrieval quality")
    p_eval.add_argument("questions")
    p_eval.add_argument("-k", type=int, default=4)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    if args.cmd == "index":
        pipe = RAGPipeline.from_folder(args.folder, chunk_words=args.chunk_words, mode=args.mode)
        pipe.save(args.index)
        print(f"Indexed {len(pipe.chunks)} chunks from {args.folder} into {args.index}/")
        return 0

    pipe = RAGPipeline.load(args.index)
    if args.cmd == "ask":
        ans = pipe.ask(args.question, args.k)
        if args.json:
            print(json.dumps(ans.to_dict(), indent=2))
        else:
            print(f"\n{ans.answer}\n\nSources:")
            for s in ans.sources:
                print(f"  [{s['n']}] {s['citation']}")
            print(f"\n({ans.generator}, {ans.retrieval_mode}, {ans.latency_ms} ms)")
        return 0

    report = evaluate_retrieval(pipe, load_questions(args.questions), args.k)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
