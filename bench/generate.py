"""Generate text greedily with the pinned local checkpoint."""

import argparse
from pathlib import Path

from bench.checkpoint import MODEL_DIR, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--tokens", type=int, default=32)
    args = parser.parse_args()
    if args.tokens < 1 or not args.prompt.strip():
        parser.error("provide a nonempty prompt and at least one generated token")
    directory = args.model_dir.expanduser().resolve()
    try:
        verify(directory)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    from tokenizers import Tokenizer

    from msurv._llama import _Config, _load_checkpoint
    from msurv.engine import Engine

    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    ids = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    context = _Config.read(directory / "config.json").context
    if not ids:
        parser.error("the prompt did not produce any token IDs")
    if len(ids) + args.tokens - 1 > context:
        parser.error(
            f"the prompt uses {len(ids)} tokens and generation requests {args.tokens}; "
            f"reduce either to fit the {context}-token context"
        )
    engine = Engine(_load_checkpoint(directory), use_prefix_cache=False)
    result = engine.generate(ids, max_tokens=args.tokens)
    print(tokenizer.decode(result.tokens))


if __name__ == "__main__":
    main()
