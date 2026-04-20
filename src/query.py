import argparse
import json
import os
from pathlib import Path

from rag_utils import (
    DEFAULT_INDEX_PATH,
    evaluate_response,
    generate_answer,
    hybrid_search,
    load_env,
    load_json,
)


def run_query(question: str, with_eval: bool = False) -> dict:
    load_env()
    index_path = Path(os.getenv("INDEX_PATH", str(DEFAULT_INDEX_PATH)))
    top_k = int(os.getenv("TOP_K", "3"))

    index_data = load_json(index_path)
    retrieved = hybrid_search(question, index_data["items"], top_k=top_k)
    answer, answer_backend = generate_answer(question, retrieved)

    result = {
        "user_question": question,
        "system_answer": answer,
        "chunks_related": [
            {"chunk_id": chunk["chunk_id"], "text": chunk["text"]}
            for chunk in retrieved
        ],
    }

    if with_eval:
        evaluation = evaluate_response(question, answer, retrieved)
        print(json.dumps({"result": result, "evaluation": evaluation, "answer_backend": answer_backend}, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Consulta el sistema RAG de FAQs.")
    parser.add_argument("question", type=str, help="Pregunta del usuario")
    parser.add_argument("--with_eval", action="store_true", help="Incluye evaluación separada")
    args = parser.parse_args()
    run_query(args.question, with_eval=args.with_eval)
