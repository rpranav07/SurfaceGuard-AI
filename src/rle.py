"""RLE encode / decode.

The masks use column-major order and 1-based positions.
"""
import numpy as np

from src.config import H, W


def rle_decode(rle, shape=(H, W)):
    height, width = shape
    flat = np.zeros(height * width, dtype=np.uint8)
    if str(rle).strip():
        values = np.array(str(rle).split(), dtype=np.int64)
        starts = values[0::2] - 1
        lengths = values[1::2]
        for start, length in zip(starts, lengths):
            flat[start:start + length] = 1
    return flat.reshape(width, height).T


def rle_encode(mask):
    flat = mask.T.reshape(-1).astype(np.uint8)
    padded = np.concatenate(([0], flat, [0]))
    changes = np.where(padded[1:] != padded[:-1])[0] + 1
    changes[1::2] -= changes[::2]
    if len(changes) == 0:
        return " "
    return " ".join(map(str, changes))


def rle_is_valid(rle):
    """Check that an RLE string has pairs, stays inside the image and is sorted."""
    if str(rle).strip() == "":
        return True
    values = np.array(str(rle).split(), dtype=np.int64)
    if len(values) % 2 != 0:
        return False
    starts, lengths = values[0::2], values[1::2]
    inside = (starts >= 1).all() and (lengths >= 1).all()
    inside = inside and (starts + lengths - 1 <= H * W).all()
    ordered = (starts[1:] >= starts[:-1] + lengths[:-1]).all()
    return bool(inside and ordered)


def run_rle_tests(train_df, n_real=200, seed=42):
    """The two tests from the notebook: a toy mask and a round trip on real masks."""
    toy_mask = np.zeros((2, 3), dtype=np.uint8)
    toy_mask[:, 0] = 1
    print("toy RLE:", rle_encode(toy_mask))
    assert rle_encode(toy_mask) == "1 2"
    assert np.array_equal(rle_decode("1 2", (2, 3)), toy_mask)

    real_rows = train_df[train_df["has_mask"]].sample(
        n=min(n_real, int(train_df["has_mask"].sum())), random_state=seed
    )
    for rle in real_rows["mask_rle"]:
        decoded = rle_decode(rle)
        assert rle_encode(decoded) == str(rle).strip()
    print("real mask round trips passed:", len(real_rows))
