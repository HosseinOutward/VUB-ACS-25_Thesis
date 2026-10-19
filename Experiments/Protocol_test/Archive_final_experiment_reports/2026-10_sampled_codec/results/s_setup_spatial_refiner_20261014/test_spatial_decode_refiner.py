"""Check the experimental received-sample spatial decoder correction."""

import importlib.util
from pathlib import Path

import torch

_SPEC = importlib.util.spec_from_file_location("spatial_decode_refiner", Path(__file__).with_name("spatial_decode_refiner.py"))
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
refine_received_spatial_stages = _MODULE.refine_received_spatial_stages


def test_blend_fits_loo_sample_context_and_changes_only_spatial_ordinary_values() -> None:
    """The beta fit excludes each center, restores sample values, and skips non-3x3 tensors."""
    sample_indices = torch.tensor([0, 1, 2, 3])
    teacher = torch.ones(4)
    stages = torch.zeros((2, 18))
    old_sample_stages = torch.zeros((2, 4))

    refined, betas = refine_received_spatial_stages(
        stages, sample_indices, teacher, old_sample_stages,
        (torch.Size((1, 1, 3, 3)), torch.Size((1, 9))),
        (slice(0, 9), slice(9, 18)),
    )

    assert betas == {(0, 0): 1.0, (0, 1): 1.0}
    assert torch.equal(refined[:, sample_indices], teacher.expand(2, -1))
    assert refined[0, 4] == 1 and refined[1, 4] == 1
    assert refined[:, 8].eq(0).all()
    assert refined[:, 9:].eq(0).all()


def test_unobserved_spatial_grid_has_identity_fallback() -> None:
    """With no received neighbors, the correction leaves all ordinary values unchanged."""
    stages = torch.arange(9, dtype=torch.float32).expand(2, -1).clone()
    indices = torch.tensor([0, 8])
    teacher = torch.tensor([2.0, 3.0])

    refined, betas = refine_received_spatial_stages(
        stages, indices, teacher, torch.zeros((2, 2)),
        (torch.Size((1, 1, 3, 3)),), (slice(0, 9),),
    )

    assert betas == {(0, 0): 0.0, (0, 1): 0.0}
    expected = stages.clone()
    expected[:, indices] = teacher
    assert torch.equal(refined, expected)
