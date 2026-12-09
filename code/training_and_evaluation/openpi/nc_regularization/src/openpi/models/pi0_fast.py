import dataclasses
from typing import Any

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma_fast as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

PALIGEMMA_EOS_TOKEN = 1


def make_attn_mask(input_mask, mask_ar):
    """Adapted from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` bool[?B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: bool[?B, N] mask that's true where previous tokens cannot depend on
        it and false where it shares the same attention mask as the previous token.
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


@jax.vmap
def left_to_right_align(x, input_mask, attn_mask):
    """Converts input from left-align to right-aligned."""
    # Due to vmap, this is operating in a single example (not batch level).
    assert x.ndim == 2
    assert input_mask.ndim == 1
    assert attn_mask.ndim == 2
    assert x.shape[0] == input_mask.shape[0]
    assert attn_mask.shape[0] == attn_mask.shape[1], attn_mask.shape
    seqlen = jnp.max(input_mask * jnp.arange(input_mask.shape[0])) + 1
    x = jnp.roll(x, -seqlen, axis=0)
    input_mask = jnp.roll(input_mask, -seqlen, axis=0)
    attn_mask = jnp.roll(attn_mask, -seqlen, axis=(0, 1))
    return x, input_mask, attn_mask


def put_along_last_axis(arr, indices, values):
    """Like np.put_along_axis(..., axis=-1), since jax is missing it."""
    assert arr.ndim == indices.ndim == values.ndim, (arr.ndim, indices.ndim, values.ndim)
    onehot = jax.nn.one_hot(indices, arr.shape[-1], dtype=values.dtype)
    put_mask = jnp.einsum("...i,...in->...n", jnp.ones(values.shape, jnp.int32), onehot)
    put_values = jnp.einsum("...i,...in->...n", values, onehot)
    return jnp.where(put_mask, put_values, arr)


def _compute_nc_terms(
    features: at.Float[at.Array, "b t d"],
    action_token_ids: at.Int[at.Array, "b t"] | None,
    action_token_mask: at.Bool[at.Array, "b t"] | None,
    *,
    num_action_token_classes: int,
    min_tokens: int,
    gnc2_weight: float,
    eps: float,
) -> tuple[
    at.Float[at.Array, ""],
    at.Float[at.Array, ""],
    at.Float[at.Array, ""],
    at.Float[at.Array, ""],
    at.Float[at.Array, ""],
]:
    """Compute differentiable NC1 and GNC2 terms over ground-truth FAST action tokens."""
    zero = jnp.array(0.0, dtype=jnp.float32)
    if action_token_ids is None or action_token_mask is None:
        return zero, zero, zero, zero, zero

    k = int(num_action_token_classes)
    eps_array = jnp.array(eps, dtype=jnp.float32)
    flat_feat = features.reshape(-1, features.shape[-1]).astype(jnp.float32)
    flat_ids = action_token_ids.reshape(-1).astype(jnp.int32)
    flat_mask = action_token_mask.reshape(-1)
    valid = flat_mask & (flat_ids >= 0) & (flat_ids < k)
    valid_f = valid.astype(jnp.float32)
    num_valid = jnp.sum(valid_f)

    safe_ids = jnp.where(valid, flat_ids, 0)
    sum_x = jax.ops.segment_sum(flat_feat * valid_f[:, None], safe_ids, num_segments=k)
    counts = jax.ops.segment_sum(valid_f, safe_ids, num_segments=k)
    present = counts > 0
    present_f = present.astype(jnp.float32)
    num_classes = jnp.sum(present_f)

    counts_safe = jnp.where(present, counts, 1.0)
    class_means = sum_x / counts_safe[:, None]
    class_means_per_sample = class_means[safe_ids]
    within_sq = jnp.sum((flat_feat - class_means_per_sample) ** 2, axis=-1)
    within_scatter = jnp.sum(within_sq * valid_f) / (num_valid + eps_array)

    global_mean = jnp.sum(flat_feat * valid_f[:, None], axis=0) / (num_valid + eps_array)
    between_sq = jnp.sum((class_means - global_mean) ** 2, axis=-1)
    between_scatter = jnp.sum(between_sq * present_f) / (num_classes + eps_array)
    nc1 = within_scatter / (between_scatter + eps_array)

    centered_means = class_means - global_mean
    centered_norms = jnp.linalg.norm(centered_means, axis=-1, keepdims=True)
    normalized_means = centered_means / (centered_norms + eps_array)
    cosine = jnp.clip(normalized_means @ normalized_means.T, -1.0, 1.0)
    pair_dist = jnp.sqrt(jnp.maximum(2.0 - 2.0 * cosine, eps_array))
    pair_val = -jnp.log(pair_dist + eps_array)

    pair_mask = (present[:, None] & present[None, :]) & (~jnp.eye(k, dtype=jnp.bool_))
    pair_mask_f = pair_mask.astype(jnp.float32)
    pair_denom = jnp.sum(pair_mask_f)
    pair_mean = jnp.sum(pair_val * pair_mask_f) / (pair_denom + eps_array)
    pair_var = jnp.sum(((pair_val - pair_mean) ** 2) * pair_mask_f) / (pair_denom + eps_array)
    gnc2 = jnp.sqrt(jnp.maximum(pair_var, 0.0)) / (jnp.abs(pair_mean) + eps_array)

    has_support = (num_valid >= float(min_tokens)) & (num_classes > 1.0) & (pair_denom > 0.0)
    nc1 = jnp.where(has_support, nc1, 0.0)
    gnc2 = jnp.where(has_support, gnc2, 0.0)
    nc_loss = jnp.where(has_support, nc1 + gnc2_weight * gnc2, 0.0)
    return nc1, gnc2, nc_loss, num_valid, num_classes


@dataclasses.dataclass(frozen=True)
class Pi0FASTConfig(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 32
    max_token_len: int = 250

    # Tokenizer for the fast model.
    fast_model_tokenizer: Any | None = None
    # Keyword arguments for the fast model tokenizer.
    fast_model_tokenizer_kwargs: dict[str, Any] | None = None

    # NC regularization for GT FAST action tokens.
    nc_loss_weight: float = 0.05
    # Relative weight for the GNC2 term inside the NC loss.
    nc_gnc2_weight: float = 1.0
    # Number of action-token classes used for segmented class-stat computation.
    nc_num_action_token_classes: int = 1024
    # Minimum number of valid action-token samples required before NC loss is activated.
    nc_min_tokens: int = 32
    nc_eps: float = 1e-6

    @property
    @override
    def model_type(self) -> _model.ModelType:
        return _model.ModelType.PI0_FAST

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0FAST":
        return Pi0FAST(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "base_1_rgb": image_spec,
                    "wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "base_1_rgb": image_mask_spec,
                    "wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
                token_ar_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                token_loss_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.bool_),
                action_token_ids=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                action_token_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.bool_),
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        if "lora" in self.paligemma_variant:
            return nnx.All(nnx_utils.PathRegex(".*llm.*"), nnx.Not(nnx_utils.PathRegex(".*lora.*")))
        return nnx.Nothing


class Pi0FAST(_model.BaseModel):
    def __init__(self, config: Pi0FASTConfig, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.nc_loss_weight = config.nc_loss_weight
        self.nc_gnc2_weight = config.nc_gnc2_weight
        self.nc_num_action_token_classes = config.nc_num_action_token_classes
        self.nc_min_tokens = config.nc_min_tokens
        self.nc_eps = config.nc_eps
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        # TODO: rewrite gemma in NNX. For now, use bridge.
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                **paligemma_config,
                embed_dtype=config.dtype,
                cache_dtype=config.dtype,
            )
        )
        llm.lazy_init(rngs=rngs, method="init")
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)

    @at.typecheck
    def embed_inputs(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Int[at.Array, "b s"]]:
        input_mask = []
        ar_mask = []
        token_embeddings = []
        # embed images
        for name in obs.images:
            image_token_embeddings, _ = self.PaliGemma.img(obs.images[name], train=False)

            token_embeddings.append(image_token_embeddings)
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_token_embeddings.shape[1],
                )
            )
            # image tokens attend to each other --> AR mask = 0
            ar_mask.append(0 * input_mask[-1])

        # add tokenized inputs
        assert obs.tokenized_prompt is not None, "Tokenized prompt is required"
        assert obs.tokenized_prompt_mask is not None, "Tokenized prompt mask is required"
        assert obs.token_ar_mask is not None, "Token auto-regressive mask is required"
        tokenized_inputs_embeddings = self.PaliGemma.llm(obs.tokenized_prompt, embed_only=True)
        token_embeddings.append(tokenized_inputs_embeddings)
        input_mask.append(obs.tokenized_prompt_mask)
        ar_mask.append(obs.token_ar_mask)

        # return embeddings, input mask, and ar mask
        return (
            jnp.concatenate(token_embeddings, axis=1),
            jnp.concatenate(input_mask, axis=1),
            jnp.concatenate(ar_mask, axis=1),
        )

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        total_loss, _ = self.compute_loss_with_metrics(rng, observation, actions, train=train)
        return total_loss

    def _compute_nc_terms(
        self,
        features: at.Float[at.Array, "b t d"],
        action_token_ids: at.Int[at.Array, "b t"] | None,
        action_token_mask: at.Bool[at.Array, "b t"] | None,
    ) -> tuple[
        at.Float[at.Array, ""],
        at.Float[at.Array, ""],
        at.Float[at.Array, ""],
        at.Float[at.Array, ""],
        at.Float[at.Array, ""],
    ]:
        zero = jnp.array(0.0, dtype=jnp.float32)
        if self.nc_loss_weight <= 0.0:
            return zero, zero, zero, zero, zero
        return _compute_nc_terms(
            features,
            action_token_ids,
            action_token_mask,
            num_action_token_classes=self.nc_num_action_token_classes,
            min_tokens=self.nc_min_tokens,
            gnc2_weight=self.nc_gnc2_weight,
            eps=self.nc_eps,
        )

    def compute_loss_with_metrics(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> tuple[at.Float[at.Array, "*b ah"], dict[str, at.Float[at.Array, ""]]]:
        observation = _model.preprocess_observation(
            rng, observation, train=train, image_keys=list(observation.images.keys())
        )

        # Compute inputs: one big forward pass of prefix + suffix at once
        input_token_embeddings, input_mask, ar_mask = self.embed_inputs(observation)
        attn_mask = make_attn_mask(input_mask, ar_mask)

        # Compute one-hot targets: we predict *next* token, so shift the input tokens by one.
        targets = jax.nn.one_hot(
            observation.tokenized_prompt[:, 1:],
            self.PaliGemma.llm.module.vocab_size,
        )

        # Each input predicts *next* token, so we don't input the last token.
        pre_logits, _, _ = self.PaliGemma.llm(
            embedded_prefix=input_token_embeddings[:, :-1],
            mask=attn_mask[:, :-1, :-1],
            return_prelogits=True,
        )

        # Only decode logits for the target tokens to save memory
        # (decoding matmul is large because it is a seq_len x vocab_size dense layer).
        logits, _ = self.PaliGemma.llm(
            pre_logits=pre_logits[:, -targets.shape[1] :],
        )
        logp = jax.nn.log_softmax(logits, axis=-1)

        # Compute CE loss on token targets
        assert observation.token_loss_mask is not None, "Token loss mask is required"
        loss_mask = observation.token_loss_mask[:, 1:]
        token_pplx = jnp.sum(targets * logp, axis=-1)
        imitation_loss = -jnp.sum(token_pplx * loss_mask, axis=-1) / jnp.clip(jnp.sum(loss_mask, -1), 1)

        # Last-layer hidden states aligned with tokenized_prompt[:, 1:].
        token_hidden = pre_logits[:, -targets.shape[1] :]
        action_token_ids = None
        action_token_mask = None
        if observation.action_token_ids is not None and observation.action_token_mask is not None:
            action_token_ids = observation.action_token_ids[:, 1:]
            action_token_mask = observation.action_token_mask[:, 1:] & loss_mask

        nc1, gnc2, nc_loss, num_valid_action_tokens, num_action_classes = self._compute_nc_terms(
            token_hidden,
            action_token_ids,
            action_token_mask,
        )

        total_loss = imitation_loss + self.nc_loss_weight * nc_loss
        metrics = {
            "imitation_loss": jnp.mean(imitation_loss),
            "nc1": nc1,
            "gnc2": gnc2,
            "nc_loss": nc_loss,
            "num_valid_action_tokens": num_valid_action_tokens,
            "num_action_classes": num_action_classes,
            "total_loss": jnp.mean(total_loss),
        }
        return total_loss, metrics

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        max_decoding_steps: int | at.Int[at.Array, ""] = 256,
        temperature: float = 0.0,
    ) -> _model.Actions:
        # TODO: this is a hack to get the image keys.
        observation = _model.preprocess_observation(
            None, observation, train=False, image_keys=list(observation.images.keys())
        )
        # embed inputs
        prefix_token_embeddings, prefix_mask, prefix_ar_mask = self.embed_inputs(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        # left to right align all input token sequences
        prefix_token_embeddings, prefix_mask, prefix_attn_mask = left_to_right_align(
            prefix_token_embeddings, prefix_mask, prefix_attn_mask
        )
        prefill_size = prefix_token_embeddings.shape[1]
        prefill_len = jnp.sum(prefix_mask, axis=-1)
        prefix_start = prefill_size - prefill_len

        # first fill KV cache with a forward pass of the prefix
        # pad attention mask to set the size of the KV cache (prefill_size + max_decoding_steps)
        prefix_attn_mask = jnp.pad(prefix_attn_mask, ((0, 0), (0, 0), (0, max_decoding_steps)))
        prefix_positions = jnp.cumsum(prefix_mask, axis=-1) - 1
        prefix_logits, kv_cache, _ = self.PaliGemma.llm(
            embedded_prefix=prefix_token_embeddings, mask=prefix_attn_mask, positions=prefix_positions, decode=True
        )
        # prepare decoding -- final logit decodes the first token
        last_logit = prefix_logits[:, -1:]
        output_tokens = jnp.zeros((last_logit.shape[0], max_decoding_steps))

        def step(carry):
            rng, last_logit, output_tokens, cache, _, step = carry

            # Sample token from last logit
            # Split RNG for this step
            rng, rng_step = jax.random.split(rng)
            token = jax.lax.cond(
                temperature > 0.0,
                lambda _: jax.random.categorical(rng_step, last_logit / temperature, axis=-1),
                lambda _: jnp.argmax(last_logit, axis=-1),
                operand=None,
            )

            output_tokens = put_along_last_axis(output_tokens, jnp.broadcast_to(step, (token.shape[0], 1)), token)
            # Check for early stopping --> stop if all batch elements have EOS token
            has_eos = jnp.any(token == PALIGEMMA_EOS_TOKEN, axis=-1)
            all_eos = jnp.all(has_eos)

            # Decode one step
            token_embedding = self.PaliGemma.llm(token, embed_only=True)
            positions = prefill_len[:, None] + step + 1
            mask = jnp.logical_and(
                jnp.arange(prefill_size + max_decoding_steps)[None, None, :] >= prefix_start[:, None, None],
                jnp.arange(prefill_size + max_decoding_steps)[None, None, :]
                < (jnp.broadcast_to(prefill_size + step + 1, (prefix_start.shape[0], 1, 1))),
            )
            last_logit, kv_cache, _ = self.PaliGemma.llm(
                embedded_prefix=token_embedding, mask=mask, positions=positions, decode=True, kv_cache=cache
            )

            return rng, last_logit, output_tokens, kv_cache, all_eos, step + 1

        def cond(carry):
            _, _, _, _, all_eos, step = carry
            return (~all_eos) & (step < max_decoding_steps)

        # Use lax.while_loop so we can jit the full decoding loop.
        _, _, output_tokens, _, _, _ = jax.lax.while_loop(
            cond, step, (rng, last_logit, output_tokens, kv_cache, False, 0)
        )
        return output_tokens
