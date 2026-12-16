import torch

from chromantis.model.continuations import retrieve


def test_matching_excludes_both_seasons_of_a_boundary_query():
    # The two parts of the query touch different seasons. A perfect match in
    # either must have no influence, including through distance normalization.
    rng = torch.Generator().manual_seed(45)
    bank = torch.rand((600,13),generator=rng)
    bank[:,12] = torch.arange(2022,2025).repeat_interleave(200)
    query = bank[[0,201],:8][None]
    exclude = torch.tensor([[2022,2023]])
    changes, ok = retrieve(query,bank,exclude)
    expected, _ = retrieve(query,bank[400:],None)
    assert ok.all()
    torch.testing.assert_close(changes,expected)
