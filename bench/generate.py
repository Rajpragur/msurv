"""Generate text greedily with the pinned local checkpoint."""

import argparse
from pathlib import Path

from tokenizers import Tokenizer

from bench.checkpoint import MODEL_DIR, verify
from msurv._llama import _load_checkpoint
from msurv.engine import Engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--tokens", type=int, default=32)
    args = parser.parse_args()
    if args.tokens < 1 or not args.prompt.strip():
        parser.error("provide a nonempty prompt and at least one generated token")
    verify(args.model_dir)
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    ids = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    engine = Engine(_load_checkpoint(args.model_dir), use_prefix_cache=False)
    result = engine.generate(ids, max_tokens=args.tokens)
    print(tokenizer.decode(result.tokens))


if __name__ == "__main__":
    main()
