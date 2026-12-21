"""Time-dependent replay from previously seen training pools."""

import random

import numpy as np
import torch


def replay_weights(count):
    return [1 - np.exp(-0.8 * (count - index)) for index in range(count)]


def sample_replay(history, batch_size):
    """Draw one source, then sample its training records without replacement."""
    index = random.choices(range(len(history)), weights=replay_weights(len(history)), k=1)[0]
    # The original two draws select a paradigm and then its single dataset.
    source = random.choice([history[index]])
    indices = random.sample(range(len(source)), batch_size)
    samples = [source.read(i)[0] for i in indices]
    x = torch.from_numpy(np.array(samples).astype(np.float32))
    if source.name == "ISRUC":
        # Select individual 30-second epochs from the sampled sleep sequences.
        x = x.view(-1, *x.shape[-2:])
        x = x[torch.randperm(x.size(0))[:batch_size]]
    return x, index
