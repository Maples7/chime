//! Chunked pre-allocated KV cache (`256`-token growth step) shared by decoder & EAGLE draft heads.

use mlx_rs::{
    Array, Dtype,
    ops::{
        indexing::{TryIndexMutOp, TryIndexOp},
        zeros_dtype,
    },
};

use crate::{MlxError, map_mlx_err};

#[derive(Debug, Clone)]
struct KvBuffers {
    keys: Array,
    values: Array,
}

/// Pre-allocated chunked KV cache (`256`-token growth step) eliminating per-token `concatenate`
/// buffer copies across decoder and draft layers.
///
/// Storing `keys` and `values` together inside `Option<KvBuffers>` makes half-initialized states
/// unrepresentable at compile time.
#[derive(Debug, Clone, Default)]
pub struct ChunkedKvCache {
    bufs: Option<KvBuffers>,
    offset: i32,
}

impl ChunkedKvCache {
    /// Growth granularity in tokens per reallocation.
    pub const STEP: i32 = 256;

    /// Creates an empty KV cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bufs: None,
            offset: 0,
        }
    }

    /// Returns the number of currently populated sequence positions.
    #[must_use]
    pub const fn offset(&self) -> i32 {
        self.offset
    }

    /// Rewinds the active cache length to `new_offset` without releasing allocated capacity (used
    /// when speculative verification rejects trailing draft tokens).
    pub const fn truncate(&mut self, new_offset: i32) {
        if new_offset < self.offset {
            self.offset = new_offset;
        }
    }

    /// Appends `[B, n_kv, L, head_dim]` key/value slices and returns views over `0..next_offset`.
    ///
    /// # Errors
    ///
    /// Returns [`MlxError::Mlx`] if Metal allocation, copy, or slicing fails.
    pub fn update_and_fetch(
        &mut self,
        new_k: &Array,
        new_v: &Array,
    ) -> Result<(Array, Array), MlxError> {
        let shape = new_k.shape();
        let (b, n_kv, l, head_dim) = (shape[0], shape[1], shape[2], shape[3]);
        let prev = self.offset;
        let next = prev + l;

        let needs_grow = self
            .bufs
            .as_ref()
            .is_none_or(|kv| next > kv.keys.shape()[2]);
        if needs_grow {
            let n_steps = (Self::STEP + next - 1) / Self::STEP;
            let cap = n_steps * Self::STEP;
            let k_dtype: Dtype = new_k.dtype();
            let v_dtype: Dtype = new_v.dtype();
            let mut k_buf = zeros_dtype(&[b, n_kv, cap, head_dim], k_dtype).map_err(map_mlx_err)?;
            let mut v_buf = zeros_dtype(&[b, n_kv, cap, head_dim], v_dtype).map_err(map_mlx_err)?;
            if let Some(old) = &self.bufs
                && prev > 0
            {
                let prev_keys = old
                    .keys
                    .try_index((.., .., ..prev, ..))
                    .map_err(map_mlx_err)?;
                let prev_vals = old
                    .values
                    .try_index((.., .., ..prev, ..))
                    .map_err(map_mlx_err)?;
                k_buf
                    .try_index_mut((.., .., ..prev, ..), prev_keys)
                    .map_err(map_mlx_err)?;
                v_buf
                    .try_index_mut((.., .., ..prev, ..), prev_vals)
                    .map_err(map_mlx_err)?;
            }
            self.bufs = Some(KvBuffers {
                keys: k_buf,
                values: v_buf,
            });
        }

        let kv = self
            .bufs
            .as_mut()
            .ok_or_else(|| MlxError::Mlx("kv cache uninitialized".into()))?;
        kv.keys
            .try_index_mut((.., .., prev..next, ..), new_k)
            .map_err(map_mlx_err)?;
        kv.values
            .try_index_mut((.., .., prev..next, ..), new_v)
            .map_err(map_mlx_err)?;
        self.offset = next;
        let k_view = kv
            .keys
            .try_index((.., .., ..next, ..))
            .map_err(map_mlx_err)?;
        let v_view = kv
            .values
            .try_index((.., .., ..next, ..))
            .map_err(map_mlx_err)?;
        Ok((k_view, v_view))
    }
}
