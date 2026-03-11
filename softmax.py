#!/usr/bin/env python3
"""Softmax — probability distribution over classes."""
import sys, math
def softmax(x):
    mx = max(x); exps = [math.exp(xi - mx) for xi in x]
    s = sum(exps); return [e/s for e in exps]
def cross_entropy_loss(pred, target):
    return -sum(t * math.log(max(p, 1e-15)) for p, t in zip(pred, target))
if __name__ == "__main__":
    logits = [float(x) for x in sys.argv[1:]] or [2.0, 1.0, 0.1]
    probs = softmax(logits)
    print(f"Logits: {logits}")
    print(f"Probs:  {[f'{p:.4f}' for p in probs]}")
    print(f"Sum:    {sum(probs):.6f}")
    print(f"Argmax: class {probs.index(max(probs))}")
