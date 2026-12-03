import logging
import math
import torch
from typing import Optional

import comfy.utils
import comfy.sd
import folder_paths

from comfy.weight_adapter.base import WeightAdapterBase, weight_decompose
import comfy.weight_adapter


class OFTRotationUtil:
    def __init__(
        self,
        weight: torch.Tensor,
        block_size: int,
        coft: bool = False,
        eps: float = 6e-5,
        use_cayley_neumann: bool = True,
        scaled_oft: bool = False,
        clipped_oft: Optional[torch.Tensor] = None,
        use_matrix_exp: bool = False,
        oft_cans: bool = False,
    ):
        self.weight = weight
        self.block_size = block_size
        self.coft = coft
        self.eps = eps
        self.oft_cans = oft_cans
        self.use_matrix_exp = use_matrix_exp
        self.use_cayley_neumann = use_cayley_neumann
        self.use_scaled_oft = scaled_oft
        self.clipped_oft = clipped_oft
        self.rows, self.cols = torch.triu_indices(self.block_size, self.block_size, 1)

    def _get_triu_indices(self, device):
        if self.rows.device != device:
            self.rows = self.rows.to(device)
            self.cols = self.cols.to(device)
        return self.rows, self.cols

    def _pytorch_skew_symmetric(self, vec: torch.Tensor) -> torch.Tensor:
        batch_size = vec.shape[0]
        matrix = torch.zeros(batch_size, self.block_size, self.block_size, device=vec.device, dtype=vec.dtype)
        rows, cols = self._get_triu_indices(vec.device)
        matrix[:, rows, cols] = vec
        matrix = matrix - matrix.transpose(-2, -1)
        return matrix

    def _pytorch_skew_symmetric_inv(self, matrix: torch.Tensor) -> torch.Tensor:
        rows, cols = self._get_triu_indices(matrix.device)
        vec = matrix[:, rows, cols]
        return vec

    def _project_batch(self) -> torch.Tensor:
        oft_R = self._pytorch_skew_symmetric(self.weight)
        eps = self.eps * (1 / torch.sqrt(torch.tensor(oft_R.shape[0], device=oft_R.device)))
        origin_matrix = torch.zeros_like(oft_R)
        diff = oft_R - origin_matrix
        norm_diff = torch.norm(diff, dim=(1, 2), keepdim=True)
        mask = (norm_diff <= eps).bool()
        out = torch.where(mask, oft_R, origin_matrix + eps * (diff / norm_diff))
        return self._pytorch_skew_symmetric_inv(out)

    def _cans_newton_schulz_iteration(
        self,
        G: torch.Tensor,
        steps: int = 7,
        eps: float = 1e-7,
    ) -> torch.Tensor:
        """
        Chebyshev-Optimized Newton-Schulz iteration with a dynamically computed Chebyshev lower bound.
        Optimized for G = I + Q (where Q is skew-symmetric).
        """
        original_dtype = G.dtype
        X = G

        # Max row sum is guaranteed to be >= the maximum singular value of X.
        g_norm = X.abs().sum(dim=-1, keepdim=True).amax(dim=-2, keepdim=True).clamp_min(eps).detach()
        X = X / g_norm

        # Since min_singular_value(I + Q) >= 1, the min_singular_value of normalized X
        # is guaranteed to be >= 1 / ||G||_F.
        lower_bound = 1.0 / g_norm
        upper_bound = 1

        for _ in range(steps):
            lb, ub = lower_bound, upper_bound
            lb_ub = lb * ub
            e_sq = (lb**2 + lb_ub + ub**2) / 3.0
            K = 2.0 * e_sq**1.5
            L = lb_ub * (lb + ub)
            denom = K + L
            alpha = 6.0 / denom
            c1 = alpha * e_sq
            c3 = -alpha / 3.0

            A = torch.bmm(X, X.mT)
            X = c1 * X + c3 * torch.bmm(A, X)

            # Dynamically update bounds for the next step
            eps_val = (K - L) / denom

            # bmm acts as an opaque boundary, forcing Inductor to
            # materialize eps_val and severing the exponential AST tree.
            # Shape is (B, 1, 1), so ones_like acts as an identity.
            eps_val = torch.bmm(eps_val, torch.ones_like(eps_val))

            lower_bound = 1 - eps_val
            upper_bound = 1 + eps_val

        return X.to(original_dtype)

    def _cayley_batch(self, Q: torch.Tensor) -> torch.Tensor:
        b, _ = Q.shape
        previous_dtype = Q.dtype
        Q_skew = self._pytorch_skew_symmetric(Q)

        if self.clipped_oft is not None:
            # Compute Spectral Norm using Power Iteration
            Q_skew_f32 = Q_skew.to(torch.float32)
            b_size, n_size, _ = Q_skew_f32.shape
            # Initialize a random vector
            v = torch.randn(b_size, n_size, 1, device=Q_skew_f32.device, dtype=torch.float32)
            v = v / torch.linalg.vector_norm(v, dim=1, keepdim=True).clamp_min(1e-12)
            # 2 iterations is more than enough to converge to the dominant singular value
            for _ in range(2):
                # u = Q * v
                u_raw = torch.bmm(Q_skew_f32, v)
                u = u_raw / torch.linalg.vector_norm(u_raw, dim=1, keepdim=True).clamp_min(1e-12)
                # v = Q.T * u
                v_raw = torch.bmm(Q_skew_f32.mT, u)
                v = v_raw / torch.linalg.vector_norm(v_raw, dim=1, keepdim=True).clamp_min(1e-12)
            # sigma = u^T * Q * v
            u_raw_grad = torch.bmm(Q_skew_f32, v)
            sigma = torch.sum(u * u_raw_grad, dim=1, keepdim=True).view(b, 1, 1).to(Q_skew.dtype)

            max_norm = self.clipped_oft
            Q_skew = Q_skew * (max_norm / torch.clamp(sigma, min=max_norm))

        if self.oft_cans:
            eye_matrix = torch.eye(self.block_size, device=Q_skew.device, dtype=Q_skew.dtype).expand(b, -1, -1)
            if self.use_matrix_exp:
                # Scale down by 2^3 = 8
                k = 3
                Q_scaled = Q_skew / (2.0 ** k)
                Q_squared = torch.bmm(Q_scaled, Q_scaled)
                c = 4.0 - 2.0 * math.sqrt(2.0)
                d = 6.0 - 4.0 * math.sqrt(2.0)
                inner = eye_matrix * 2.0 + Q_scaled * c + Q_squared * d
                G = eye_matrix + Q_scaled * 2.0 + torch.bmm(Q_squared, inner)
                # Repeated squaring (restores 2*theta geodesic)
                for _ in range(k):
                    G = torch.bmm(G, G)
                # Empirically, 3 steps for BF16 (hits precision floor), 5 for FP32 (hits 1e-7)
                steps = 3 if G.dtype == torch.bfloat16 else 5
                R = self._cans_newton_schulz_iteration(G=G, steps=steps)
            else:
                # Cayley path
                Q_squared = torch.bmm(Q_skew, Q_skew)
                # Compute G = (I + Q)^2 = I + 2Q + Q^2
                # Squaring the matrix doubles the rotation range and matches Cayley (I + 2Q).
                G = eye_matrix + 2 * Q_skew + Q_squared
                # Empirically, BF16 requires 5 steps to converge to ortho error ~1e-2 (its limit)
                # While FP32 takes 7 steps to converge to ortho error ~1e-6
                steps = 5 if G.dtype == torch.bfloat16 else 7
                R = self._cans_newton_schulz_iteration(G=G, steps=steps)
        elif self.use_matrix_exp:
            eye_matrix = torch.eye(self.block_size, device=Q.device, dtype=Q.dtype).repeat(b, 1, 1)
            Q_squared = torch.bmm(Q_skew, Q_skew)
            c = 4.0 - 2.0 * math.sqrt(2.0)
            d = 6.0 - 4.0 * math.sqrt(2.0)
            inner = eye_matrix * 2.0 + Q_skew * c + Q_squared * d
            R = eye_matrix + Q_skew * 2.0 + torch.bmm(Q_squared, inner)
        elif self.use_cayley_neumann:
            eye_matrix = torch.eye(self.block_size, device=Q.device, dtype=Q.dtype).repeat(b, 1, 1)
            Q_squared = torch.bmm(Q_skew, Q_skew)
            # inner = 2I + 2Q + Q^2
            inner = eye_matrix * 2.0 + Q_skew * 2.0 + Q_squared
            # R = I + 2Q + Q^2 * inner
            R = eye_matrix + Q_skew * 2.0 + torch.bmm(Q_squared, inner)
        else:
            id_mat = torch.eye(self.block_size, device=Q_skew.device, dtype=Q_skew.dtype).unsqueeze(0).expand_as(Q_skew)
            R = torch.linalg.solve(id_mat + Q_skew, id_mat - Q_skew, left=False)
        return R.to(previous_dtype)

    def get_rotation_matrix(self) -> torch.Tensor:
        weight = self.weight
        if self.coft:
            with torch.no_grad():
                projected_weight = self._project_batch()
                weight.copy_(projected_weight)
        if self.use_scaled_oft:
            # Apply the scaled_oft factor: weight / (2 * sqrt(block_size - 1))
            scaling_factor = 2 * math.sqrt(self.block_size - 1)
            effective_weight = weight / scaling_factor
        else:
            effective_weight = weight
        return self._cayley_batch(effective_weight)


class OFTv2Adapter(WeightAdapterBase):
    name = "oftv2"

    def __init__(self, loaded_keys: set[str], weights: tuple):
        self.loaded_keys = loaded_keys
        self.weights = weights

    @classmethod
    def load(
        cls,
        x: str,
        lora: dict[str, torch.Tensor],
        alpha: float,
        dora_scale: torch.Tensor,
        loaded_keys: Optional[set[str]] = None,
    ) -> Optional["OFTv2Adapter"]:
        if loaded_keys is None:
            loaded_keys = set()
        oft_r_weight_name = f"{x}.oft_R.weight"
        scaled_oft_flag_name = f"{x}.oft_R.scaled_oft"
        if oft_r_weight_name in lora:
            oft_r_weight = lora[oft_r_weight_name]
            loaded_keys.add(oft_r_weight_name)
            is_scaled = False
            if scaled_oft_flag_name in lora:
                is_scaled = bool(lora[scaled_oft_flag_name].item())
                loaded_keys.add(scaled_oft_flag_name)

            clipped_oft = None
            clipped_oft_name = f"{x}.oft_R.clipped_oft"
            if clipped_oft_name in lora:
                clipped_oft = lora[clipped_oft_name]
                loaded_keys.add(clipped_oft_name)

            use_matrix_exp = False
            matrix_exp_oft_name = f"{x}.oft_R.matrix_exp_oft"
            if matrix_exp_oft_name in lora:
                use_matrix_exp = bool(lora[matrix_exp_oft_name].item())
                loaded_keys.add(matrix_exp_oft_name)

            is_cans = False
            cans_oft_name = f"{x}.oft_R.cans_oft"
            if cans_oft_name in lora:
                is_cans = bool(lora[cans_oft_name].item())
                loaded_keys.add(cans_oft_name)

            # DoRA-OFT (legacy for backward support)
            dora_scale_name = f"{x}.dora_scale"
            if dora_scale_name in lora:
                loaded_keys.add(dora_scale_name)
            initial_norm = None
            initial_norm_name = f"{x}.initial_norm"
            if initial_norm_name in lora:
                initial_norm = lora[initial_norm_name]
                loaded_keys.add(initial_norm_name)

            # DoRA-OFT (current)
            dora_log_multiplier_name = f"{x}.dora_log_multiplier"
            dora_log_multiplier = None
            if dora_log_multiplier_name in lora:
                dora_log_multiplier = lora[dora_log_multiplier_name]
                loaded_keys.add(dora_log_multiplier_name)

            weights = (oft_r_weight, alpha, dora_scale, is_scaled, initial_norm, dora_log_multiplier, clipped_oft, use_matrix_exp, is_cans)
            return cls(loaded_keys, weights)
        return None

    def calculate_weight(
        self,
        weight,
        key,
        strength,
        strength_model,
        offset,
        function,
        intermediate_dtype=torch.float32,
        original_weight=None,
    ):
        if strength == 0.0:
            return weight

        oft_r_weight_orig, alpha, dora_scale, is_scaled, initial_norm, dora_log_multiplier, clipped_oft, use_matrix_exp, is_cans = self.weights

        try:
            oft_r_weight_processed = oft_r_weight_orig.to(weight.device, dtype=intermediate_dtype)

            if clipped_oft is not None:
                clipped_oft = clipped_oft.to(weight.device, dtype=intermediate_dtype)

            r_loaded, n_elements = oft_r_weight_processed.shape
            block_size_f = (1 + (1 + 8 * n_elements) ** 0.5) / 2
            if abs(block_size_f - round(block_size_f)) > 1e-6:
                logging.error(f"OFTv2: Could not determine integer block_size for {key}. n_elements={n_elements} is invalid.")
                return weight
            block_size = int(round(block_size_f))

            base_weight = original_weight if original_weight is not None else weight
            out_features, *in_dims_tuple = base_weight.shape
            in_features = math.prod(in_dims_tuple)

            if in_features % block_size != 0:
                logging.warning(f"OFTv2: in_features ({in_features}) not divisible by block_size ({block_size}) for {key}.")
                return weight

            r_actual = in_features // block_size
            block_share = r_loaded == 1

            if not block_share and r_loaded != r_actual:
                logging.error(f"OFTv2: Mismatch in number of blocks for {key}. Loaded: {r_loaded}, Expected: {r_actual}.")
                return weight

            # Pass the unscaled weight to the utility to get the full rotation matrix
            util = OFTRotationUtil(
                oft_r_weight_processed,
                block_size,
                scaled_oft=is_scaled,
                clipped_oft=clipped_oft,
                use_matrix_exp=use_matrix_exp,
                oft_cans=is_cans,
            )
            orth_rotate = util.get_rotation_matrix()

            # For Linear layers, rotates the input (x @ R), equivalent to rotating weights by R.T (W @ R.T).
            # For Conv2d layers, rotates the weights directly (W @ R) to preserve spatial information.

            # Linear delta: W @ (R.T - I)
            # Conv2d delta: W @ (R - I)
            I = torch.eye(block_size, device=orth_rotate.device, dtype=orth_rotate.dtype)

            # Use weight dimension to determine layer type. Linear is 2D, Conv2d is 4D.
            is_conv2d = base_weight.dim() == 4

            if is_conv2d:
                # Use R for Conv2d layers
                rotation_matrix_for_weight = orth_rotate
            else:
                # Use R.T for Linear layers
                rotation_matrix_for_weight = orth_rotate.transpose(-1, -2)

            if block_share:
                diff_matrix = (rotation_matrix_for_weight - I.unsqueeze(0))
            else:
                diff_matrix = (rotation_matrix_for_weight - I)

            w_flat = base_weight.view(out_features, in_features)
            w_reshaped = w_flat.view(out_features, r_actual, block_size).to(intermediate_dtype)

            if block_share:
                w_diff_reshaped = torch.einsum("ork, kc -> orc", w_reshaped, diff_matrix.squeeze(0))
            else:
                w_diff_reshaped = torch.einsum("ork, rkc -> orc", w_reshaped, diff_matrix)

            lora_diff = w_diff_reshaped.reshape(base_weight.shape)

            if dora_scale is not None:
                # Reshape dora_scale to [out_features, 1, ...] for correct per-row broadcasting
                dora_scale = dora_scale.reshape(base_weight.shape[0], *([1] * (base_weight.dim() - 1)))
                dora_scale = dora_scale.to(weight.device, dtype=intermediate_dtype)
                # Use initial_norm from training when available, since dora_scale
                # was learned relative to the training base model's norms.
                if initial_norm is not None:
                    norm = initial_norm.reshape(base_weight.shape[0], *([1] * (base_weight.dim() - 1)))
                    norm = norm.to(weight.device, dtype=intermediate_dtype)
                elif base_weight.dim() == 4:
                    norm = torch.norm(base_weight.reshape(base_weight.shape[0], -1), dim=1).reshape(base_weight.shape[0], 1, 1, 1)
                else: # Linear
                    norm = torch.norm(base_weight, dim=1, keepdim=True)
                # W_rotated is original weight plus the OFT rotation difference
                W_rotated = base_weight + lora_diff
                # Scale the rotated weights to match the learned DoRA magnitude
                # Add epsilon to prevent division by zero
                eps = torch.finfo(norm.dtype).eps
                scale = dora_scale / (norm + eps)
                W_dora = W_rotated * scale
                final_diff = W_dora - base_weight
                weight += function((final_diff * strength).type(weight.dtype))
            elif dora_log_multiplier is not None:
                # W_rotated is original weight plus the OFT rotation difference
                W_rotated = base_weight + lora_diff
                dora_log_multiplier = dora_log_multiplier.to(weight.device, dtype=intermediate_dtype)
                if base_weight.dim() == 4: # Conv2d
                    multiplier = torch.exp(dora_log_multiplier).view(-1, 1, 1, 1)
                else:
                    multiplier = torch.exp(dora_log_multiplier).view(-1, 1)
                W_dora = W_rotated * multiplier
                final_diff = W_dora - base_weight
                weight += function((final_diff * strength).type(weight.dtype))
            else:
                weight += function((lora_diff * strength).type(weight.dtype))

        except Exception as e:
            logging.error(f"ERROR applying OFTv2 for {key}: {e}", exc_info=True)

        return weight


NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}