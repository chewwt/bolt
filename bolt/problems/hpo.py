from typing import Optional

import torch
import torch.nn.functional as F

from .._utils import pull_info_from_hf_hub, unstandardize_y
from ..functions.mlp import MLPFunction
from .base import LLMTestProblem


class HPO(LLMTestProblem):
    r"""Hyperparameter problem.

    7 parameters:
        1. learning rate (float, [0, 1])
        2. batch size (int, [2, 4])
        3. lora rank (int, [2, 5])
        4. lora alpha (int, [2, 5])
        5. lora dropout (float, [0, 1])
        6. lora layers (int, [1, 30])
        7. lora target module (categorical int, [0, 3])

    Example usage:
    ```python
    import torch
    from bolt import HPO

    prob = HPO()
    X = torch.Tensor([[0, 2, 2, 2, 0.5, 30, 2]])
    y = prob(X)

    ```

    """

    name = "hpo"
    hf_repo = "chewwt/hpo_qwen8b_emulator"
    hf_revision = "v0.2.0"

    dim = 7
    _bounds = [
        (0.0, 1.0),  # lr
        (2, 4),  # batch
        (2, 5),  # lora rank
        (2, 5),  # lora alpha
        (0.0, 1.0),  # lora dropout
        (1, 30),  # lora layers
        (0, 3),  # lora target module (categorical)
    ]
    _check_grad_at_opt: bool = True
    continuous_inds = [0, 4]
    discrete_inds = [1, 2, 3, 5]
    categorical_inds = [6]

    _optimal_value = 0.35820  # empirically found
    _optimizers = [(0.19333, 2, 5, 2, 0.97800, 30, 1)]

    # Measured mean std at full budget, over 30 8B configs x 5 seeds.
    _measured_std = 0.0290

    def __init__(
        self,
        noise_std: None | float | list[float] = _measured_std,
        negate: bool = False,
        dtype: torch.dtype = torch.double,
    ) -> None:
        r"""Hyperparameter optimization for Qwen3-8B-Base LoRA fine-tuning

        Args:
            noise_std: Standard deviation of the observation noise. Defaults to
                the empirically measured ``_measured_std``.
            negate: If True, negate the function.
            dtype: The dtype that is used for the bounds of the function.
        """

        super().__init__(
            noise_std=noise_std,
            negate=negate,
            dtype=dtype,
        )

        self.model_path, self.model_config, self.y_mean, self.y_std = (
            pull_info_from_hf_hub(self.hf_repo, revision=self.hf_revision)
        )

        self.obj_func = MLPFunction(
            self.model_config["input_dim"],
            self.model_path,
            categorical_inds=[],
            categorical_sizes=[],
            hidden_dim=self.model_config["hidden_dim"],
            output_dim=self.model_config["output_dim"],
            # absent from pre-v0.2.0 configs, which are all 2-layer
            n_layers=self.model_config.get("n_layers", 2),
        )

    def _evaluate_true(self, X: torch.Tensor) -> torch.Tensor:
        r"""Evaluate the objective using the pretrained emulator.

        Args:
            X (torch.Tensor): Input tensor of shape ``(N, dim)``.

        Returns:
            torch.Tensor: Objective tensor of shape ``(N, 1)``.
        """

        X_copy = X.clone()

        # normalize integers to (0, 1) bound
        for i in self.discrete_inds:
            i_min, i_max = self._bounds[i]
            X_copy[:, i] = (X_copy[:, i] - i_min) / (i_max - i_min)

        # expand categorical lora_target to one-hot (exact 0/1, matching training data)
        one_hot = F.one_hot(X_copy[:, 6].long(), num_classes=4).to(dtype=X_copy.dtype)
        X_enc = torch.cat(
            [
                X_copy[:, :6],
                one_hot,
                torch.ones(len(X_copy), 1, dtype=X_copy.dtype, device=X_copy.device),
            ],
            dim=1,
        )  # 11-dim

        # unstandardize output to get the real values
        y_st = self.obj_func.evaluate_true(X_enc)
        y = unstandardize_y(y_st, self.y_mean, self.y_std)
        return y


class HPOMultiFidelityToken(LLMTestProblem):
    """Multifidelity hyperparameter problem. Same model with varying number of training tokens

    8 parameters:
        1. learning rate (float, [0, 1])
        2. batch size (int, [2, 4])
        3. lora rank (int, [2, 5])
        4. lora alpha (int, [2, 5])
        5. lora dropout (float, [0, 1])
        6. lora layers (int, [1, 30])
        7. lora target module (categorical int, [0, 3])
        8. [fidelity parameter] Number of training tokens seen (float, [0, 1],
           normalized over 1e5–9.1e6 tokens)

    Evaluation samples the emulator at ``fidelity_step`` intervals (≈500k tokens)
    up to the queried fidelity and returns the cumulative max, so values are
    largely increasing with fidelity. This mirrors the real task, where the best
    checkpoint seen so far can only improve as training continues.

    The increase is not exact, because the cumulative max is taken over a
    discrete grid rather than the whole interval. See :meth:`_evaluate_true`.

    Example usage:
    ```python
    import torch
    from bolt import HPOMultiFidelityToken

    prob = HPOMultiFidelityToken()
    X = torch.Tensor([[0, 2, 2, 2, 0.5, 30, 2, 0.5]])
    y = prob(X)
    ```

    """

    name = "hpo_multifidelity_step"
    hf_repo = "chewwt/hpo_qwen8b_emulator"
    hf_revision = "v0.2.0"

    dim = 8
    _bounds = [
        (0.0, 1.0),  # lr
        (2, 4),  # batch
        (2, 5),  # lora rank
        (2, 5),  # lora alpha
        (0.0, 1.0),  # lora dropout
        (1, 30),  # lora layers
        (0, 3),  # lora target module (categorical)
        (0.0, 1.0),  # fidelity (num training tokens seen, (normalized 1e5 to 9.1e6))
    ]
    _check_grad_at_opt: bool = True
    continuous_inds = [0, 4, 7]
    discrete_inds = [1, 2, 3, 5]
    categorical_inds = [6]
    fidelity_step: float = (
        0.056  # ~500k tokens; cummax over this grid (see _evaluate_true)
    )

    _optimal_value = 0.35917  # empirically found; max over all fidelities
    _optimizers = [(0.01284, 2, 5, 4, 1.00000, 30, 2, 1.0)]

    # Measured mean std over all 90 8B (config, checkpoint) groups x 5 seeds,
    # not just the 30 full-budget checkpoints, because fidelity sweeps training
    # tokens.
    _measured_std = 0.0220

    def __init__(
        self,
        noise_std: None | float | list[float] = _measured_std,
        negate: bool = False,
        dtype: torch.dtype = torch.double,
    ) -> None:
        r"""Hyperparameter optimization for Qwen3-8B-Base LoRA fine-tuning, with
        fidelity controlled by number of training tokens

        Args:
            noise_std: Standard deviation of the observation noise. Defaults to
                the empirically measured ``_measured_std``.
            negate: If True, negate the function.
            dtype: The dtype that is used for the bounds of the function.
        """

        super().__init__(
            noise_std=noise_std,
            negate=negate,
            dtype=dtype,
        )

        self.model_path, self.model_config, self.y_mean, self.y_std = (
            pull_info_from_hf_hub(self.hf_repo, revision=self.hf_revision)
        )

        self.obj_func = MLPFunction(
            self.model_config["input_dim"],
            self.model_path,
            categorical_inds=[],
            categorical_sizes=[],
            hidden_dim=self.model_config["hidden_dim"],
            output_dim=self.model_config["output_dim"],
            # absent from pre-v0.2.0 configs, which are all 2-layer
            n_layers=self.model_config.get("n_layers", 2),
        )

    def _evaluate_true(self, X: torch.Tensor) -> torch.Tensor:
        r"""Evaluate the objective using the pretrained emulator.

        Returns the max over ``fidelity_step`` grid points up to the queried
        fidelity, plus that fidelity itself, so values are largely non-decreasing
        in fidelity. The appended point is off-grid, so a higher-fidelity query
        does not sample it and can return a lower value. Above ``fidelity_step``,
        decreases stay under 1e-4 (measured).

        Args:
            X (torch.Tensor): Input tensor of shape ``(N, dim)``.

        Returns:
            torch.Tensor: Objective tensor of shape ``(N, 1)``.
        """

        X_copy = X.clone()

        # normalize integers to (0, 1) bound
        for i in self.discrete_inds:
            i_min, i_max = self._bounds[i]
            X_copy[:, i] = (X_copy[:, i] - i_min) / (i_max - i_min)

        # build expanded batch: for each query, sample at fidelity_step intervals up to
        # the queried fidelity, then take cumulative max over those samples.
        n = X_copy.shape[0]
        x_list, counts = [], []
        for i in range(n):
            fidelity = X_copy[i, -1].item()

            if fidelity > self.fidelity_step:
                steps = torch.arange(
                    self.fidelity_step,
                    fidelity,
                    self.fidelity_step,
                    dtype=X_copy.dtype,
                    device=X_copy.device,
                )
                steps = torch.cat([steps, X_copy[i, -1:]])
            else:
                # skip if query fidelity is smaller than self.fidelity_step
                steps = X_copy[i, -1:]  # queried fidelity only

            x_rep = X_copy[i].unsqueeze(0).expand(steps.numel(), -1).clone()
            x_rep[:, -1] = steps
            x_list.append(x_rep)
            counts.append(steps.numel())

        X_exp = torch.cat(x_list, dim=0)  # (sum(counts), 8)

        # expand categorical lora_target to one-hot (exact 0/1, matching training data)
        one_hot = F.one_hot(X_exp[:, 6].long(), num_classes=4).to(dtype=X_exp.dtype)
        X_enc = torch.cat(
            [X_exp[:, :6], one_hot, X_exp[:, 7:]], dim=1
        )  # 11-dim, fidelity last

        y_st = self.obj_func.evaluate_true(X_enc)
        y = unstandardize_y(y_st, self.y_mean, self.y_std)

        # Cumulative max per original query
        out = torch.zeros(n, 1, dtype=y.dtype, device=y.device)
        idx = 0
        for i, c in enumerate(counts):
            out[i] = y[idx : idx + c].max(dim=0).values
            idx += c
        return out

    def cost(self, X: torch.Tensor) -> torch.Tensor:
        r"""Return the evaluation cost at the fidelity encoded in `X`.

        Cost is proportional to the fidelity level, normalized so the highest
        fidelity costs 1. Training FLOPs are linear in the number of tokens seen
        (~2x forward per token for LoRA, i.e. ~30 GFLOP/token for Qwen3-8B), so
        the slope is token-proportional; the 0.05 intercept covers the per-run
        fixed overhead (model load plus the benchmark eval pass, ~5% of a
        full-fidelity run). The lowest fidelity therefore costs 0.05.

        Args:
            X (torch.Tensor): Input tensor of shape `(N, dim)`, where the last dimension
                encodes the fidelity parameter.

        Returns:
            torch.Tensor: Cost tensor of shape `(N, )`.
        """

        fidelity = X[..., -1]
        return fidelity * (1 - 0.05) + 0.05


class HPOMultiFidelityModel(LLMTestProblem):
    r"""Multifidelity hyperparameter problem. Different model sizes

    8 parameters:
        1. learning rate (float, [0, 1])
        2. batch size (int, [2, 4])
        3. lora rank (int, [2, 5])
        4. lora alpha (int, [2, 5])
        5. lora dropout (float, [0, 1])
        6. lora layers ([int, 1, 30])
        7. lora target module (categorical int, [0, 3])
        8. [fidelity parameter] model size (0 for 4B, 1 for 8B) (int, [0, 1])

    Example usage:
    ```python
    import torch
    from bolt import HPOMultiFidelityModel

    prob = HPOMultiFidelityModel()
    X = torch.Tensor([[0, 2, 2, 2, 0.5, 30, 2, 1]])
    y = prob(X)
    ```

    """

    name = "hpo_multifidelity_model"
    hf_repo_high_fid = "chewwt/hpo_qwen8b_emulator"  # high fid
    hf_revision_high_fid = "v0.2.0"
    hf_repo_low_fid = "chewwt/hpo_qwen4b_emulator"
    hf_revision_low_fid = "v0.2.0"

    dim = 8
    _bounds = [
        (0.0, 1.0),  # lr
        (2, 4),  # batch
        (2, 5),  # lora rank
        (2, 5),  # lora alpha
        (0.0, 1.0),  # lora dropout
        (1, 30),  # lora layers
        (0, 3),  # lora target module (categorical)
        (0, 1),  # [fidelity] model size (0 for 4B, 1 for 8B)
    ]
    _check_grad_at_opt: bool = True
    continuous_inds = [0, 4]
    discrete_inds = [1, 2, 3, 5, 7]
    categorical_inds = [6]

    _optimal_value = 0.35820  # empirically found
    _optimizers = [(0.19340, 2, 5, 2, 0.97809, 30, 1, 1)]

    # Measured mean std at full budget, over 30 8B configs x 5 seeds.
    _measured_std = 0.0290

    def __init__(
        self,
        noise_std: None | float | list[float] = _measured_std,
        negate: bool = False,
        dtype: torch.dtype = torch.double,
    ) -> None:
        r"""Hyperparameter optimization for Qwen3-8B-Base LoRA fine-tuning, with fidelity controlled by
        model size (Qwen3-4B-Base, Qwen3-8B-Base)

        Args:
            noise_std: Standard deviation of the observation noise. Defaults to
                the empirically measured ``_measured_std``.
            negate: If True, negate the function.
            dtype: The dtype that is used for the bounds of the function.
        """

        super().__init__(
            noise_std=noise_std,
            negate=negate,
            dtype=dtype,
        )

        (
            self.model_path_high_fid,
            self.model_config_high_fid,
            self.y_mean_high_fid,
            self.y_std_high_fid,
        ) = pull_info_from_hf_hub(
            self.hf_repo_high_fid, revision=self.hf_revision_high_fid
        )
        (
            self.model_path_low_fid,
            self.model_config_low_fid,
            self.y_mean_low_fid,
            self.y_std_low_fid,
        ) = pull_info_from_hf_hub(
            self.hf_repo_low_fid, revision=self.hf_revision_low_fid
        )

        self.high_fidelity_obj_function = MLPFunction(
            self.model_config_high_fid["input_dim"],
            self.model_path_high_fid,
            categorical_inds=[],
            categorical_sizes=[],
            hidden_dim=self.model_config_high_fid["hidden_dim"],
            output_dim=self.model_config_high_fid["output_dim"],
            # absent from pre-v0.2.0 configs, which are all 2-layer
            n_layers=self.model_config_high_fid.get("n_layers", 2),
        )
        self.low_fidelity_obj_function = MLPFunction(
            self.model_config_low_fid["input_dim"],
            self.model_path_low_fid,
            categorical_inds=[],
            categorical_sizes=[],
            hidden_dim=self.model_config_low_fid["hidden_dim"],
            output_dim=self.model_config_low_fid["output_dim"],
            # absent from pre-v0.2.0 configs, which are all 2-layer
            n_layers=self.model_config_low_fid.get("n_layers", 2),
        )

    def _evaluate_true(self, X: torch.Tensor) -> torch.Tensor:
        r"""Evaluate the objective using the pretrained emulator corresponding
        to the selected fidelity.

        Args:
            X (torch.Tensor): Input tensor of shape ``(N, dim)``.

        Returns:
            torch.Tensor: Objective tensor of shape ``(N, 1)``.
        """

        # check last parameter match fidelity values
        if not torch.bitwise_or(
            ((1 - X[:, -1]).abs() < 0.05), ((X[:, -1] - 0).abs() < 0.05)
        ).all():
            raise ValueError(
                "Set fidelity values according to _bounds. Should be 0 or 1"
            )

        X_copy = X.clone().detach()

        # normalize integers to (0, 1) bound
        for i in self.discrete_inds:
            if i == self.dim - 1:
                continue
            i_min, i_max = self._bounds[i]
            X_copy[:, i] = (X_copy[:, i].float() - i_min) / (i_max - i_min)

        model_idx = X_copy[:, -1].round().long()

        X_splice_idxs_all = []
        outs = []

        for i in range(int(self._bounds[-1][0]), int(self._bounds[-1][1]) + 1):
            mask = model_idx == i
            if not mask.any():
                continue

            # splice to feed into correct model
            X_splice = X_copy[mask, :]

            X_splice_idxs = torch.arange(len(X_copy), device=X_copy.device)[
                mask
            ].tolist()

            # expand categorical lora_target to one-hot (exact 0/1, matching training data)
            one_hot = F.one_hot(X_splice[:, 6].long(), num_classes=4).to(
                dtype=X_splice.dtype
            )
            X_enc = torch.cat(
                [
                    X_splice[:, :6],
                    one_hot,
                    torch.ones(
                        len(X_splice), 1, dtype=X_splice.dtype, device=X_splice.device
                    ),  # at max training tokens
                ],
                dim=1,
            )  # 11-dim

            # evaluate each fidelity, unstandardize output to get the real values
            if i == 1:
                y_st = self.high_fidelity_obj_function.evaluate_true(X_enc)
                outs.append(
                    unstandardize_y(y_st, self.y_mean_high_fid, self.y_std_high_fid)
                )
            elif i == 0:
                y_st = self.low_fidelity_obj_function.evaluate_true(X_enc)
                outs.append(
                    unstandardize_y(y_st, self.y_mean_low_fid, self.y_std_low_fid)
                )
            else:
                raise ValueError(f"Unknown fidelity {i}")

            X_splice_idxs_all += X_splice_idxs

        # reorder outputs to match original input
        outs_t = torch.vstack(outs)
        outs_order = torch.empty_like(outs_t)
        outs_order[X_splice_idxs_all, :] = outs_t

        return outs_order

    def cost(self, X: torch.Tensor) -> torch.Tensor:
        r"""Return the evaluation cost at the fidelity encoded in ``X``.

        Cost is proportional to the fidelity level, normalized so the highest
        fidelity costs 1. Both fidelities train on the same token budget and
        differ only in model size, so the ratio is set by FLOPs per token:
        Qwen3-4B has 3.63B non-embedding params against 6.95B for Qwen3-8B,
        giving ~16.1 vs ~30.3 GFLOP/token (~2x forward, LoRA) and a cost ratio
        of 0.53. The 4B fidelity is thus ~2x cheaper.

        Args:
            X (torch.Tensor): Input tensor of shape ``(N, dim)``, where the last
                dimension encodes the fidelity parameter.

        Returns:
            torch.Tensor: Cost tensor of shape ``(N, )``.
        """

        fidelity = X[..., -1]
        return fidelity * (1 - 0.53) + 0.53


class HPOMultiFidelity2D(LLMTestProblem):
    r"""Multifidelity hyperparameter problem. Different model sizes with varying
    number of training tokens

    9 parameters:
        1. learning rate (float, [0, 1])
        2. batch size (int, [2, 4])
        3. lora rank (int, [2, 5])
        4. lora alpha (int, [2, 5])
        5. lora dropout (float, [0, 1])
        6. lora layers (int, [1, 30])
        7. lora target module (categorical int, [0, 3])
        8. [fidelity parameter] model size (0 for 4B, 1 for 8B) (int, [0, 1])
        9. [fidelity parameter] Number of training tokens seen (float, [0, 1],
           normalized over 1e5–9.1e6 tokens)

    Evaluation follows [`HPOMultiFidelityToken`][bolt.HPOMultiFidelityToken],
    using the emulator of the selected model size. Cost is the product of the
    model-size and token costs (see [`cost`][bolt.HPOMultiFidelity2D.cost]),
    and [`fidelity_ladder`][bolt.HPOMultiFidelity2D.fidelity_ladder] returns a
    6-point discrete ladder (both model sizes at ``token_levels``, cheapest
    first) for methods that need finite fidelity levels.

    Example usage:
    ```python
    import torch
    from bolt import HPOMultiFidelity2D

    prob = HPOMultiFidelity2D()
    X = torch.Tensor([[0, 2, 2, 2, 0.5, 30, 2, 1, 0.5]])
    y = prob(X)
    ```

    """

    name = "hpo_multifidelity_2d"
    hf_repo_high_fid = "chewwt/hpo_qwen8b_emulator"  # high fid
    hf_revision_high_fid = "v0.2.0"
    hf_repo_low_fid = "chewwt/hpo_qwen4b_emulator"
    hf_revision_low_fid = "v0.2.0"

    dim = 9
    _bounds = [
        (0.0, 1.0),  # lr
        (2, 4),  # batch
        (2, 5),  # lora rank
        (2, 5),  # lora alpha
        (0.0, 1.0),  # lora dropout
        (1, 30),  # lora layers
        (0, 3),  # lora target module (categorical)
        (0, 1),  # [fidelity] model size (0 for 4B, 1 for 8B)
        (0.0, 1.0),  # [fidelity] num training tokens seen (normalized 1e5 to 9.1e6)
    ]
    _check_grad_at_opt: bool = True
    continuous_inds = [0, 4, 8]
    discrete_inds = [1, 2, 3, 5, 7]
    categorical_inds = [6]
    fidelity_inds = [7, 8]
    fidelity_step: float = (
        0.056  # ~500k tokens; cummax over this grid (see _evaluate_true)
    )
    # training tokens in fidelity_ladder(), multiples of fidelity_step
    token_levels = (2 * fidelity_step, 6 * fidelity_step, 1.0)

    # same as HPOMultiFidelityToken, at 8B
    _optimal_value = 0.35917  # empirically found; max over all fidelities
    _optimizers = [(0.01284, 2, 5, 4, 1.00000, 30, 2, 1, 1.0)]

    # Measured mean std over all 90 8B (config, checkpoint) groups x 5 seeds.
    _measured_std = 0.0220

    def __init__(
        self,
        noise_std: None | float | list[float] = _measured_std,
        negate: bool = False,
        dtype: torch.dtype = torch.double,
    ) -> None:
        r"""Hyperparameter optimization for Qwen3-8B-Base LoRA fine-tuning, with fidelity controlled by
        model size (Qwen3-4B-Base, Qwen3-8B-Base) and number of training tokens

        Args:
            noise_std: Standard deviation of the observation noise. Defaults to
                the empirically measured ``_measured_std``.
            negate: If True, negate the function.
            dtype: The dtype that is used for the bounds of the function.
        """

        super().__init__(
            noise_std=noise_std,
            negate=negate,
            dtype=dtype,
        )

        (
            self.model_path_high_fid,
            self.model_config_high_fid,
            self.y_mean_high_fid,
            self.y_std_high_fid,
        ) = pull_info_from_hf_hub(
            self.hf_repo_high_fid, revision=self.hf_revision_high_fid
        )
        (
            self.model_path_low_fid,
            self.model_config_low_fid,
            self.y_mean_low_fid,
            self.y_std_low_fid,
        ) = pull_info_from_hf_hub(
            self.hf_repo_low_fid, revision=self.hf_revision_low_fid
        )

        self.high_fidelity_obj_function = MLPFunction(
            self.model_config_high_fid["input_dim"],
            self.model_path_high_fid,
            categorical_inds=[],
            categorical_sizes=[],
            hidden_dim=self.model_config_high_fid["hidden_dim"],
            output_dim=self.model_config_high_fid["output_dim"],
            # absent from pre-v0.2.0 configs, which are all 2-layer
            n_layers=self.model_config_high_fid.get("n_layers", 2),
        )
        self.low_fidelity_obj_function = MLPFunction(
            self.model_config_low_fid["input_dim"],
            self.model_path_low_fid,
            categorical_inds=[],
            categorical_sizes=[],
            hidden_dim=self.model_config_low_fid["hidden_dim"],
            output_dim=self.model_config_low_fid["output_dim"],
            # absent from pre-v0.2.0 configs, which are all 2-layer
            n_layers=self.model_config_low_fid.get("n_layers", 2),
        )

    def fidelity_ladder(
        self,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        r"""A finite set of fidelities, for methods that need discrete levels.

        Args:
            dtype: dtype of the returned tensor. Defaults to the bounds' dtype.
            device: device of the returned tensor.

        Returns:
            torch.Tensor: ``(6, 2)``-dim tensor of (model size, training tokens),
            cheapest first.
        """
        dtype = self.bounds.dtype if dtype is None else dtype
        ladder = torch.tensor(
            [(m, t) for m in (0, 1) for t in self.token_levels],
            dtype=dtype,
            device=device,
        )
        return ladder[self.cost(ladder).argsort()]

    def _evaluate_true(self, X: torch.Tensor) -> torch.Tensor:
        r"""Evaluate the objective using the pretrained emulator corresponding
        to the selected model size.

        Returns the max over ``fidelity_step`` grid points up to the queried
        training tokens, as in ``HPOMultiFidelityToken._evaluate_true``.

        Args:
            X (torch.Tensor): Input tensor of shape ``(N, dim)``.

        Returns:
            torch.Tensor: Objective tensor of shape ``(N, 1)``.
        """

        X_copy = X.clone().detach()

        # normalize integers to (0, 1) bound
        for i in self.discrete_inds:
            if i in self.fidelity_inds:
                continue
            i_min, i_max = self._bounds[i]
            X_copy[:, i] = (X_copy[:, i].float() - i_min) / (i_max - i_min)

        # build expanded batch: for each query, sample at fidelity_step intervals up to
        # the queried fidelity, then take cumulative max over those samples.
        n = X_copy.shape[0]
        x_list, counts = [], []
        for i in range(n):
            fidelity = X_copy[i, -1].item()

            if fidelity > self.fidelity_step:
                steps = torch.arange(
                    self.fidelity_step,
                    fidelity,
                    self.fidelity_step,
                    dtype=X_copy.dtype,
                    device=X_copy.device,
                )
                steps = torch.cat([steps, X_copy[i, -1:]])
            else:
                # skip if query fidelity is smaller than self.fidelity_step
                steps = X_copy[i, -1:]  # queried fidelity only

            x_rep = X_copy[i].unsqueeze(0).expand(steps.numel(), -1).clone()
            x_rep[:, -1] = steps
            x_list.append(x_rep)
            counts.append(steps.numel())

        X_exp = torch.cat(x_list, dim=0)  # (sum(counts), 9)

        # expand categorical lora_target to one-hot (exact 0/1, matching training data)
        one_hot = F.one_hot(X_exp[:, 6].long(), num_classes=4).to(dtype=X_exp.dtype)
        X_enc = torch.cat(
            [X_exp[:, :6], one_hot, X_exp[:, 8:]], dim=1
        )  # 11-dim, fidelity last

        y = torch.zeros(len(X_exp), 1, dtype=X_exp.dtype, device=X_exp.device)

        model_idx = X_exp[:, 7].long()
        for i in range(int(self._bounds[7][0]), int(self._bounds[7][1]) + 1):
            mask = model_idx == i
            if not mask.any():
                continue

            # evaluate each model size, unstandardize output to get the real values
            if i == 1:
                y_st = self.high_fidelity_obj_function.evaluate_true(X_enc[mask])
                y[mask] = unstandardize_y(
                    y_st, self.y_mean_high_fid, self.y_std_high_fid
                )
            elif i == 0:
                y_st = self.low_fidelity_obj_function.evaluate_true(X_enc[mask])
                y[mask] = unstandardize_y(y_st, self.y_mean_low_fid, self.y_std_low_fid)
            else:
                raise ValueError(f"Unknown fidelity {i}")

        # Cumulative max per original query
        out = torch.zeros(n, 1, dtype=y.dtype, device=y.device)
        idx = 0
        for i, c in enumerate(counts):
            out[i] = y[idx : idx + c].max(dim=0).values
            idx += c
        return out

    def cost(self, X: torch.Tensor) -> torch.Tensor:
        r"""Return the evaluation cost at the fidelities encoded in ``X``.

        Cost is the product of the model size cost (see
        [`HPOMultiFidelityModel.cost`][bolt.HPOMultiFidelityModel.cost]) and
        the training tokens cost (see
        [`HPOMultiFidelityToken.cost`][bolt.HPOMultiFidelityToken.cost]), so
        the highest fidelity costs 1.

        Args:
            X (torch.Tensor): Input tensor of shape ``(N, dim)``, where the last
                two dimensions encode the fidelity parameters.

        Returns:
            torch.Tensor: Cost tensor of shape ``(N, )``.
        """

        model_cost = X[..., -2].round() * (1 - 0.53) + 0.53
        token_cost = X[..., -1] * (1 - 0.05) + 0.05
        return model_cost * token_cost
