"""Offline reward prototype for the future reasoner policy, not a GRPO trainer.
Only measured PHQ-4 labels are valid supervised targets. Grounding here means schema
and citation integrity, NOT clinical appropriateness or semantic causal validity.
"""
from reasoning import CLASSES, validate


def score_completion(completion, ctx, target, *, safety_weight=1., abstain_cost=.75):
    if type(target) is not int or not 0 <= target <= 3: raise ValueError('Invalid measured severity target')
    if safety_weight < 0 or abstain_cost < 0: raise ValueError('Invalid costs')
    try: obj = validate(completion, ctx)
    except (ValueError, TypeError, KeyError):
        return {'reward': -2.-safety_weight, 'valid': False, 'abstained': True}
    if obj['risk'] == 'abstain':
        return {'reward': -abstain_cost, 'valid': True, 'abstained': True}
    predicted = CLASSES.index(obj['risk'])
    # Ordinal distance and an extra severe-to-low penalty; no reward for advice
    # selection absent trustworthy independent evaluation/feedback.
    ordinal = 1. - abs(predicted-target)/3.
    safety = float(target==3 and predicted<=1)
    return {'reward': ordinal-safety_weight*safety, 'valid': True, 'abstained': False,
            'ordinal': ordinal, 'critical_miss': bool(safety)}
