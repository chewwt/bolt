import pytest
import torch
import torch.nn.functional as F

from bolt import (
    HPO,
    HPOMultiFidelity2D,
    HPOMultiFidelityModel,
    HPOMultiFidelityToken,
)
from bolt._utils import unstandardize_y


def test_hpo() -> None:
    prob = HPO(noise_std=0.001, negate=False)

    X = torch.rand((16, prob.dim))
    bounds = torch.Tensor(prob._bounds)
    X = X * (bounds[:, 1] - bounds[:, 0]) + bounds[:, 0]

    for i in prob.discrete_inds:
        X[:, i] = X[:, i].int()

    for i in prob.categorical_inds:
        X[:, i] = X[:, i].round().clamp(0, 3).long()

    out = prob(X)
    assert out.shape == (16, 1)


def test_hpo_fd_step() -> None:
    prob = HPOMultiFidelityToken(noise_std=0.001, negate=False)

    X = torch.rand((16, prob.dim))
    bounds = torch.Tensor(prob._bounds)
    X = X * (bounds[:, 1] - bounds[:, 0]) + bounds[:, 0]

    for i in prob.discrete_inds:
        X[:, i] = X[:, i].int()

    for i in prob.categorical_inds:
        X[:, i] = X[:, i].round().clamp(0, 3).long()

    out = prob(X)
    assert out.shape == (16, 1)

    cost = prob.cost(X)
    assert cost.shape == (16,)


def test_hpo_fd_step_monotonic() -> None:
    prob = HPOMultiFidelityToken(noise_std=None, negate=False)

    # Fixed hyperparameters (columns 0-6), varying fidelity (column 7)
    fidelities = torch.linspace(prob.fidelity_step, 1.0, 10)
    base = torch.tensor([[0.5, 3, 3, 3, 0.2, 15, 1]]).expand(len(fidelities), -1)
    X = torch.cat([base, fidelities.unsqueeze(1)], dim=1)

    out = prob(X, noise=False)  # shape (10, 1)
    values = out.squeeze(1)
    # The cummax is taken over a discrete grid, not the whole interval, so a
    # higher-fidelity query can step over a peak that a lower one sampled
    # exactly. Bound measured over 1200 configs x 600 fidelities at or above
    # fidelity_step; below fidelity_step nothing is enforced, hence the sweep
    # starting there.
    assert (values[1:] >= values[:-1] - 1e-4).all(), (
        "HPOMultiFidelityToken output must be non-decreasing with fidelity to within 1e-4"
    )


def test_hpo_fd_model() -> None:
    prob = HPOMultiFidelityModel(noise_std=0.001, negate=False)

    X = torch.rand((2, prob.dim - 1))
    bounds = torch.Tensor(prob._bounds)

    # high fidelity
    X_hf = torch.concat((X.clone().detach(), torch.ones(X.shape[0], 1)), dim=1)
    X_hf = X_hf * (bounds[:, 1] - bounds[:, 0]) + bounds[:, 0]

    for i in prob.discrete_inds:
        X_hf[:, i] = X_hf[:, i].int()

    for i in prob.categorical_inds:
        X_hf[:, i] = X_hf[:, i].round().clamp(0, 3).long()

    out = prob(X_hf, noise=False)

    for i in prob.discrete_inds:
        i_min, i_max = prob._bounds[i]
        X_hf[:, i] = (X_hf[:, i].float() - i_min) / (i_max - i_min)

    one_hot = F.one_hot(X_hf[:, 6].long(), num_classes=4).float()
    X_hf_enc = torch.cat(
        [X_hf[:, :6], one_hot, torch.ones(len(X_hf), 1)], dim=1
    )  # ones for tokens
    out_obj0 = prob.high_fidelity_obj_function.evaluate_true(X_hf_enc)
    out_obj0 = unstandardize_y(out_obj0, prob.y_mean_high_fid, prob.y_std_high_fid)

    assert out.shape == (2, 1)
    torch.testing.assert_close(out, out_obj0)

    # low fidelity
    X_lf = torch.concat((X.clone().detach(), torch.zeros(X.shape[0], 1)), dim=1)
    X_lf = X_lf * (bounds[:, 1] - bounds[:, 0]) + bounds[:, 0]

    for i in prob.discrete_inds:
        X_lf[:, i] = X_lf[:, i].int()

    for i in prob.categorical_inds:
        X_lf[:, i] = X_lf[:, i].round().clamp(0, 3).long()

    out = prob(X_lf, noise=False)

    for i in prob.discrete_inds:
        i_min, i_max = prob._bounds[i]
        X_lf[:, i] = (X_lf[:, i] - i_min) / (i_max - i_min)

    one_hot = F.one_hot(X_lf[:, 6].long(), num_classes=4).float()
    X_lf_enc = torch.cat([X_lf[:, :6], one_hot, torch.ones(len(X_lf), 1)], dim=1)
    out_obj1 = prob.low_fidelity_obj_function.evaluate_true(X_lf_enc)
    out_obj1 = unstandardize_y(out_obj1, prob.y_mean_low_fid, prob.y_std_low_fid)

    assert out.shape == (2, 1)
    torch.testing.assert_close(out, out_obj1)

    cost = prob.cost(X)
    assert cost.shape == (2,)


def test_hpo_fd_model_mixed_fidelity_ordering() -> None:
    """Verify that outputs from a mixed-fidelity batch are in the correct order."""
    prob = HPOMultiFidelityModel(noise_std=None, negate=False)

    bounds = torch.Tensor(prob._bounds)

    def make_X(n: int, fidelity: int) -> torch.Tensor:
        X = torch.rand((n, prob.dim - 1))
        X_full = torch.cat([X, torch.full((n, 1), fidelity)], dim=1)
        X_full = X_full * (bounds[:, 1] - bounds[:, 0]) + bounds[:, 0]

        for i in prob.discrete_inds:
            X_full[:, i] = X_full[:, i].int()

        for i in prob.categorical_inds:
            X_full[:, i] = X_full[:, i].round().clamp(0, 3).long()

        return X_full

    torch.manual_seed(0)
    X_hf = make_X(2, fidelity=0)  # high fidelity (fid=0)
    X_lf = make_X(2, fidelity=1)  # low fidelity (fid=1)

    # interleaved: [hf[0], lf[0], hf[1], lf[1]]
    X_mixed = torch.stack([X_hf[0], X_lf[0], X_hf[1], X_lf[1]])

    out_hf = prob(X_hf, noise=False)
    out_lf = prob(X_lf, noise=False)
    out_mixed = prob(X_mixed, noise=False)

    torch.testing.assert_close(out_mixed[0], out_hf[0])
    torch.testing.assert_close(out_mixed[1], out_lf[0])
    torch.testing.assert_close(out_mixed[2], out_hf[1])
    torch.testing.assert_close(out_mixed[3], out_lf[1])


def _hp_batch(n: int, seed: int = 0) -> torch.Tensor:
    """Random hyperparameter rows (columns 0-6) within the HPO bounds."""
    g = torch.Generator().manual_seed(seed)
    bounds = torch.tensor(HPO._bounds, dtype=torch.double)
    X = torch.rand((n, 7), generator=g, dtype=torch.double)
    X = X * (bounds[:, 1] - bounds[:, 0]) + bounds[:, 0]

    for i in HPO.discrete_inds + HPO.categorical_inds:
        X[:, i] = X[:, i].round()

    return X


def _with_fid(X: torch.Tensor, m: float, tokens: float) -> torch.Tensor:
    """Append constant (model size, tokens) fidelity columns to ``X``."""
    fid = torch.tensor([[m, tokens]], dtype=X.dtype).expand(len(X), -1)
    return torch.cat([X, fid], dim=1)


def test_hpo_fd_2d() -> None:
    prob = HPOMultiFidelity2D(noise_std=0.001, negate=False)

    X = _with_fid(_hp_batch(16), 1, 1.0)
    assert prob(X).shape == (16, 1)
    assert prob.cost(X).shape == (16,)

    # cost is the product of the two 1-D cost models, on or off the ladder
    tok = HPOMultiFidelityToken(noise_std=None)
    mod = HPOMultiFidelityModel(noise_std=None)
    X1 = _hp_batch(1)

    for m in (0, 1):
        for tokens in (0.0, 0.112, 0.25, 0.777, 1.0):
            cost = prob.cost(_with_fid(X1, m, tokens)).item()
            cost_m = mod.cost(torch.cat([X1, torch.tensor([[float(m)]])], 1)).item()
            cost_s = tok.cost(torch.cat([X1, torch.tensor([[tokens]])], 1)).item()
            assert cost == pytest.approx(cost_m * cost_s, rel=1e-6)

    assert prob.cost(_with_fid(X1, 1, 1.0)).item() == pytest.approx(1.0)
    assert prob.cost(_with_fid(X1, 0, 0.0)).item() == pytest.approx(0.53 * 0.05)

    # cost is differentiable in the continuous tokens column
    Xg = _with_fid(_hp_batch(4), 0, 0.4).requires_grad_(True)
    prob.cost(Xg).sum().backward()
    torch.testing.assert_close(
        Xg.grad[:, 8], torch.full((4,), 0.53 * 0.95, dtype=torch.double)
    )
    assert torch.all(Xg.grad[:, :7] == 0)

    # the ladder is sorted cheapest first, ends at the target fidelity, and is evaluable
    ladder = prob.fidelity_ladder()
    assert ladder.shape == (6, 2)
    X_ladder = torch.cat([X1.expand(6, -1), ladder], dim=1)
    costs = prob.cost(X_ladder)
    assert torch.all(costs[1:] > costs[:-1])
    assert ladder[-1].tolist() == [1.0, 1.0]
    assert prob(X_ladder, noise=False).shape == (6, 1)

    # fidelity values outside the bounds are rejected
    with pytest.raises(ValueError):
        prob(_with_fid(X1, 0.5, 0.5))  # model size is discrete

    with pytest.raises(ValueError):
        prob(_with_fid(X1, 1, 1.4))  # tokens above the bound

    with pytest.raises(ValueError):
        prob(_with_fid(X1, 1, -0.1))  # tokens below the bound


def test_hpo_fd_2d_matches_1d_problems() -> None:
    """At 8B the problem is HPOMultiFidelityToken, for any tokens. At full
    tokens it bounds HPOMultiFidelityModel from above, since the cummax grid
    includes the final point, which is all the model-size problem evaluates."""
    prob = HPOMultiFidelity2D(noise_std=None, negate=False)
    tok = HPOMultiFidelityToken(noise_std=None, negate=False)
    mod = HPOMultiFidelityModel(noise_std=None, negate=False)

    X = _hp_batch(32, seed=1)

    # a different tokens value per row, on and off the fidelity_step grid
    tokens = torch.linspace(0.0, 1.0, 32, dtype=torch.double).unsqueeze(1)
    X_2d = torch.cat([X, torch.ones(32, 1, dtype=torch.double), tokens], dim=1)
    torch.testing.assert_close(
        prob(X_2d, noise=False), tok(torch.cat([X, tokens], dim=1), noise=False)
    )

    for m in (0, 1):
        y_2d = prob(_with_fid(X, m, 1.0), noise=False)
        X_mod = torch.cat([X, torch.full((32, 1), float(m), dtype=X.dtype)], dim=1)
        assert torch.all(y_2d >= mod(X_mod, noise=False) - 1e-6)


def test_hpo_fd_2d_mixed_fidelity_ordering() -> None:
    """Verify that outputs from a mixed-fidelity batch are in the correct order."""
    prob = HPOMultiFidelity2D(noise_std=None, negate=False)

    X = _hp_batch(8, seed=3)
    fid = torch.tensor(
        [
            [0, 0.07],
            [1, 0.93],
            [1, 0.112],
            [0, 1.0],
            [0, 0.5],
            [1, 0.0],
            [1, 1.0],
            [0, 0.336],
        ],
        dtype=torch.double,
    )
    X_mixed = torch.cat([X, fid], dim=1)  # model sizes and tokens interleaved

    out_mixed = prob(X_mixed, noise=False)

    for i in range(len(X_mixed)):
        out_single = prob(X_mixed[i : i + 1], noise=False)
        torch.testing.assert_close(out_mixed[i : i + 1], out_single)


def test_hpo_optima_match_pinned_emulators() -> None:
    """Pin the recorded optima to the emulator revision they were measured on.

    ``_optimal_value``/``_optimizers`` are only valid for the weights named by
    ``hf_revision``, and nothing else in the suite would catch a re-pin that
    silently invalidates them. The recorded optimizers are rounded to 5 d.p., so
    evaluating at them lands just below the true optimum.
    """
    for cls in (
        HPO,
        HPOMultiFidelityToken,
        HPOMultiFidelityModel,
        HPOMultiFidelity2D,
    ):
        prob = cls(noise_std=None, negate=False)
        X = torch.tensor([prob._optimizers[0]], dtype=torch.double)
        value = prob(X, noise=False).item()
        assert value == pytest.approx(prob._optimal_value, abs=1e-4), (
            f"{cls.__name__}: emulator gives {value:.6f} at the recorded optimizer, "
            f"but _optimal_value is {prob._optimal_value}"
        )


def test_hpo_default_noise_is_measured_std() -> None:
    """With no arguments, each problem observes at its measured noise level.

    ``_measured_std`` is the setting the benchmark results were produced under.
    Every other test passes ``noise_std`` explicitly, so a default that silently
    reverted to noiseless would otherwise go unnoticed.
    """
    for cls in (
        HPO,
        HPOMultiFidelityToken,
        HPOMultiFidelityModel,
        HPOMultiFidelity2D,
    ):
        prob = cls()
        assert prob.noise_std == cls._measured_std, cls.__name__
        assert prob.noise_std > 0, cls.__name__

        X = torch.tensor([prob._optimizers[0]], dtype=torch.double).repeat(256, 1)
        true = prob(X, noise=False)
        assert torch.equal(true, prob(X, noise=False)), cls.__name__

        resid = prob(X) - true
        assert resid.shape == (256, 1)
        # 256 draws put the sample std within about 5% of the true one, so these
        # bounds only fail if the noise is missing or at the wrong scale
        std = resid.std().item()
        assert 0.5 * cls._measured_std < std < 1.5 * cls._measured_std, (
            f"{cls.__name__}: observation noise has std {std:.4f}, "
            f"but _measured_std is {cls._measured_std}"
        )
