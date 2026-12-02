//! Shared dense & affine-quantized token embedding table with tied `lm_head` projection.

use std::{collections::HashMap, hash::BuildHasher};

use mlx_rs::{
    Array,
    ops::{DequantizeOptions, QuantizedMatmulOptions, dequantize, quantized_matmul},
};

use crate::{Linear, MlxError, QuantConfig, map_mlx_err, take_tensor, transpose_2d};

/// Token embedding table supporting both dense and affine-quantized weights plus tied `lm_head`
/// projection without duplicating weights in unified memory.
#[derive(Debug, Clone)]
pub enum Embedding {
    /// Unquantized embedding matrix `[vocab_size, d_model]` (+ cached transpose for tied
    /// `lm_head`).
    Dense {
        /// `[vocab_size, d_model]`.
        weight: Array,
        /// Pre-transposed `[d_model, vocab_size]` for tied `lm_head` projection.
        weight_t: Array,
    },
    /// Affine-quantized embedding table (`weight`, `scales`, `biases`).
    Quantized {
        /// Packed quantized weights `[vocab_size, d_model / pack]`.
        weight: Array,
        /// Per-group affine scales.
        scales: Array,
        /// Per-group affine biases.
        biases: Array,
        /// Quantization group size (typically `64`).
        group_size: i32,
        /// Quantization bit-width (`4`, `6`, or `8`).
        bits: i32,
    },
}

impl Embedding {
    /// Loads a dense or quantized embedding table at `{prefix}.weight` (+ optional
    /// `.scales`/`.biases`).
    ///
    /// # Errors
    ///
    /// Returns [`MlxError`] if required tensors are missing or transpose fails.
    pub fn load<S: BuildHasher>(
        raw: &mut HashMap<String, Array, S>,
        prefix: &str,
        qcfg: Option<QuantConfig>,
    ) -> Result<Self, MlxError> {
        let weight = take_tensor(raw, &format!("{prefix}.weight"))?;
        if let Some(qc) = qcfg
            && let Some(scales) = raw.remove(&format!("{prefix}.scales"))
            && let Some(biases) = raw.remove(&format!("{prefix}.biases"))
        {
            Ok(Self::Quantized {
                weight,
                scales,
                biases,
                group_size: qc.group_size,
                bits: qc.bits,
            })
        } else {
            let weight_t = transpose_2d(&weight)?;
            Ok(Self::Dense { weight, weight_t })
        }
    }

    /// Gathers embeddings for a 1-D token ID array `ids` (`[L]` -> `[L, D]`).
    ///
    /// # Errors
    ///
    /// Returns [`MlxError::Mlx`] if gather or dequantization fails.
    pub fn lookup_ids(&self, ids: &Array) -> Result<Array, MlxError> {
        match self {
            Self::Dense { weight, .. } => weight.take_axis(ids, 0).map_err(map_mlx_err),
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            } => {
                let rows = weight.take_axis(ids, 0).map_err(map_mlx_err)?;
                let sc = scales.take_axis(ids, 0).map_err(map_mlx_err)?;
                let bi = biases.take_axis(ids, 0).map_err(map_mlx_err)?;
                dequantize(
                    &rows,
                    &sc,
                    Some(&bi),
                    DequantizeOptions {
                        group_size: Some(*group_size),
                        bits: Some(*bits),
                        ..Default::default()
                    },
                )
                .map_err(map_mlx_err)
            }
        }
    }

    /// Gathers embeddings for a flat `[batch_size * step_len]` token slice into `[B, L, D]`.
    ///
    /// # Errors
    ///
    /// Returns [`MlxError::Mlx`] if gather, dequantize, or reshape fails.
    pub fn lookup_batch(
        &self,
        batch_tokens: &[i32],
        batch_size: i32,
        step_len: i32,
        d_model: i32,
    ) -> Result<Array, MlxError> {
        match self {
            Self::Dense { weight, .. } => {
                let ids = Array::from_slice(batch_tokens, &[batch_size, step_len]);
                weight.take_axis(&ids, 0).map_err(map_mlx_err)
            }
            Self::Quantized { .. } => {
                let ids_1d = Array::from_slice(batch_tokens, &[batch_size * step_len]);
                self.lookup_ids(&ids_1d)?
                    .reshape(&[batch_size, step_len, d_model])
                    .map_err(map_mlx_err)
            }
        }
    }

    /// Projects `hidden` (`[..., D]`) through the tied embedding matrix into vocabulary logits.
    ///
    /// # Errors
    ///
    /// Returns [`MlxError::Mlx`] if Metal matmul fails.
    pub fn project_logits(&self, hidden: &Array) -> Result<Array, MlxError> {
        match self {
            Self::Dense { weight_t, .. } => hidden.matmul(weight_t).map_err(map_mlx_err),
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            } => quantized_matmul(
                hidden,
                weight,
                scales,
                Some(biases),
                QuantizedMatmulOptions {
                    transpose: true,
                    group_size: Some(*group_size),
                    bits: Some(*bits),
                    ..Default::default()
                },
            )
            .map_err(map_mlx_err),
        }
    }

    /// Returns a [`Linear`] view sharing this embedding's underlying Metal buffers (zero copy).
    #[must_use]
    pub fn to_tied_linear(&self) -> Linear {
        match self {
            Self::Dense { weight_t, .. } => Linear::Dense {
                weight_t: weight_t.clone(),
            },
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            } => Linear::Quantized {
                weight: weight.clone(),
                scales: scales.clone(),
                biases: biases.clone(),
                group_size: *group_size,
                bits: *bits,
            },
        }
    }
}
