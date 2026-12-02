"""Paired English translations of a subset of the original Polish gift fixture."""
from itertools import product

from prepare_polish_corpus import ANSWERS, GIFTS, OPENINGS

EN_GIFTS = (
    "a new sweater", "a warm pullover", "a wool scarf", "a comfortable bathrobe",
    "an elegant tie", "a sturdy coat", "a soft blanket", "a warm turtleneck",
)
EN_OPENINGS = (
    "I'll buy you {gift}. You'll be warm and comfortable.",
    "Look what a lovely gift: {gift}. I'd like to buy it for you.",
    "I have a gift idea for you: {gift}. What do you think?",
    "You could use {gift}. It's a gift from me, for no special occasion.",
    "There's {gift} waiting for you at the store. I thought of you.",
    "I'd like to do something nice for you. How about {gift}?",
    "I have a surprise for you: {gift}. Do you like it?",
    "Don't get cold. I'll buy you {gift}. I want to take care of you.",
)
EN_ANSWERS = (
    "Darling, I'll never pay you back! Can I repay gratitude in installments?",
    "That's lovely, but does the gift come with a gratitude repayment schedule?",
    "Agreed, provided the interest on gratitude doesn't go up every month.",
    "What a lovely gift! Just tell me how many breakfasts in bed the first installment costs.",
)


def paired_splits():
    """Split by gift index, assigning each bilingual pair to the same split."""
    result = {lang: {split: [] for split in ("train", "validation", "test")}
              for lang in ("en", "pl")}
    for gift, opening, answer in product(range(len(GIFTS)), range(len(OPENINGS)),
                                         range(len(EN_ANSWERS))):
        split = "train" if gift < 6 else "validation" if gift == 6 else "test"
        result["en"][split].append(
            f"Wife: {EN_OPENINGS[opening].format(gift=EN_GIFTS[gift])} It's really nothing.\n"
            f"Husband: {EN_ANSWERS[answer]}"
        )
        result["pl"][split].append(
            f"Żona: {OPENINGS[opening].format(gift=GIFTS[gift])} To drobiazg, naprawdę.\n"
            f"Mąż: {ANSWERS[answer]}"
        )
    return result
