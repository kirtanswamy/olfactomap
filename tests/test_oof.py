import numpy as np
import pandas as pd
import pytest

from smell.embed import assert_oof_checkpoint_assignment


def test_oof_export_uses_matching_heldout_fold_checkpoint():
    frame = pd.DataFrame({"fold_random_s0": [0, 1, 2, 0, 1, 2]})
    info = {"split": "random", "fold": 1, "test_fold": 1, "seed": 0}
    indices = assert_oof_checkpoint_assignment(frame, "fold_random_s0", 1, 0, info)
    assert np.array_equal(indices, np.array([1, 4]))
    assert (frame.iloc[indices]["fold_random_s0"].to_numpy() == 1).all()


def test_oof_export_rejects_wrong_checkpoint():
    frame = pd.DataFrame({"fold_random_s0": [0, 1, 2]})
    with pytest.raises(ValueError, match="Checkpoint identity"):
        assert_oof_checkpoint_assignment(frame, "fold_random_s0", 1, 0,
                                          {"split": "random", "fold": 0, "seed": 0})


def test_oof_export_rejects_inconsistent_test_fold_metadata():
    frame = pd.DataFrame({"fold_random_s0": [0, 1, 2]})
    with pytest.raises(ValueError, match="Checkpoint identity"):
        assert_oof_checkpoint_assignment(
            frame, "fold_random_s0", 1, 0,
            {"split": "random", "fold": 1, "test_fold": 0, "seed": 0},
        )
