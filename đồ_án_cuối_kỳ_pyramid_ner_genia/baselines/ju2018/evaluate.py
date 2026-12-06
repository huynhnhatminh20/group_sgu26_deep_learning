"""Entity-level exact-match micro evaluation for the layered baseline."""

import torch


def entity_counts(predictions, gold):
    if len(predictions) != len(gold):
        raise ValueError("Prediction/gold sentence counts differ")
    predicted = sum(len(set(entities)) for entities in predictions)
    reference = sum(len(set(entities)) for entities in gold)
    correct = sum(len(set(a) & set(b)) for a, b in zip(predictions, gold))
    return predicted, reference, correct


def micro_f1(predictions, gold):
    predicted, reference, correct = entity_counts(predictions, gold)
    precision = correct / predicted if predicted else 0.0
    recall = correct / reference if reference else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "predicted": predicted, "gold": reference, "correct": correct}


@torch.no_grad()
def evaluate_model(model, encoded, batch_size=10):
    previous_mode = model.training
    model.eval()
    predictions = []
    gold = []
    try:
        for offset in range(0, len(encoded), batch_size):
            batch = encoded[offset:offset + batch_size]
            predictions.extend(model(batch, compute_loss=False)["entities"])
            gold.extend(sentence["gold"] for sentence in batch)
    finally:
        model.train(previous_mode)
    return micro_f1(predictions, gold)
