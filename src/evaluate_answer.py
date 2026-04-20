import argparse
import json

from rag_utils import evaluate_response


def main() -> None:
    parser = argparse.ArgumentParser(description="Evalúa una respuesta RAG.")
    parser.add_argument("question", type=str)
    parser.add_argument("answer", type=str)
    parser.add_argument("chunks_json", type=str, help="Lista JSON de chunks")
    args = parser.parse_args()

    chunks = json.loads(args.chunks_json)
    print(json.dumps(evaluate_response(args.question, args.answer, chunks), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
