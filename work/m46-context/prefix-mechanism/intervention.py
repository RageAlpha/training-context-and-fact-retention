import numpy as np
import torch

def attention_mask(mode, device):
    pos = torch.arange(512, device=device)
    distance = pos[:, None] - pos[None, :]
    mask = (distance >= 0) & (distance < 128)
    crossing = (pos[:, None] >= 256) & (pos[None, :] < 256)
    early = pos[:, None] < 264
    if mode == "split":
        return mask & ~crossing
    if mode == "early":
        return mask & ~(crossing & ~early)
    if mode == "late":
        return mask & ~(crossing & early)
    assert mode in ("continuous", "foreign")
    return mask

def document_shifts(train, schedules):
    ends = np.flatnonzero(train == 0)
    ids = np.searchsorted(ends, schedules)
    assert np.array_equal(ids, np.searchsorted(ends, schedules + 512))
    shifts = []
    for i, docs in enumerate(ids):
        for offset in range(7):
            shift = 1 + (i + offset) % 7
            if np.all(docs != np.roll(docs, shift)):
                shifts.append(shift)
                break
        else:
            raise ValueError("No valid different-document rotation")
    return shifts

def change_prefix(x, y, shift):
    def change(arr):
        return torch.cat((arr[:, :256].roll(shift, 0), arr[:, 256:]), dim=1)
    return change(x), change(y)
