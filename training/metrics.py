"""Word and character error rates, with a bootstrap confidence interval."""

import random
from collections import defaultdict

import jiwer


def _counts(reference: str, hypothesis: str) -> tuple[int, int, int, int]:
    words = jiwer.process_words(reference, hypothesis)
    chars = jiwer.process_characters(reference, hypothesis)
    return (
        words.substitutions + words.deletions + words.insertions,
        len(reference.split()),
        chars.substitutions + chars.deletions + chars.insertions,
        len(reference),
    )


def error_rates(
    references: list[str],
    hypotheses: list[str],
    speakers: list[str | None] | None = None,
    resamples: int = 1000,
    seed: int = 0,
) -> dict:
    """Corpus-level WER and CER with 95% intervals.

    Clips by one speaker are not independent, so whole speakers are resampled
    when they are known. Otherwise clips are resampled, and the interval is
    then likely too narrow.
    """
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses differ in length")
    if any(not reference for reference in references):
        raise ValueError("empty reference")
    counts = [_counts(r, h) for r, h in zip(references, hypotheses)]

    by_speaker = speakers is not None and all(speakers)
    groups = defaultdict(list)
    for index, count in enumerate(counts):
        groups[speakers[index] if by_speaker else index].append(count)
    units = [tuple(map(sum, zip(*group))) for group in groups.values()]

    def rates(sample) -> tuple[float, float]:
        word_errors, words, char_errors, chars = map(sum, zip(*sample))
        return word_errors / words, char_errors / chars

    wer, cer = rates(units)
    result = {"clips": len(counts), "wer": wer, "cer": cer}
    if by_speaker:
        result["speakers"] = len(units)
    if len(units) > 1:
        rng = random.Random(seed)
        samples = [rates(rng.choices(units, k=len(units))) for _ in range(resamples)]
        for position, name in enumerate(("wer", "cer")):
            values = sorted(sample[position] for sample in samples)
            result[f"{name}_ci95"] = [values[int(0.025 * resamples)], values[int(0.975 * resamples) - 1]]
        result["ci_resampled_by"] = "speaker" if by_speaker else "clip"
    return result
