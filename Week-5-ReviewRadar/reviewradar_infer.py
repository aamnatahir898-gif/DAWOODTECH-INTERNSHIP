import numpy as np
import torch
from reviewradar_text import light_clean, LABELS

def label_order(model):
    l2i = model.config.label2id
    if set(l2i) != set(LABELS):
        raise ValueError(f'Model labels {sorted(l2i)} do not match {LABELS}')
    return [l2i[l] for l in LABELS]


@torch.no_grad()
def predict_proba(texts, model, tok, batch_size=32, max_length=128):
    texts = [light_clean(t) for t in texts]
    if not texts:
        return np.zeros((0, len(LABELS)))
    device = next(model.parameters()).device
    idx = label_order(model)
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], truncation=True, max_length=max_length,
                  padding=True, return_tensors='pt').to(device)
        out.append(torch.softmax(model(**enc).logits, dim=-1).cpu().numpy())
    return np.vstack(out)[:, idx]


def predict_labels(texts, model, tok):
    P = predict_proba(texts, model, tok)
    return np.array([LABELS[i] for i in P.argmax(axis=1)])
