#![cfg(all(target_os = "macos", feature = "mps-linear"))]

use std::ffi::c_void;

use bellows_metal::{MetalExternalContext, RawAdamWHyper, RawAdamWOp, RawGradAccumOp, RawSqNormOp};
use burn::backend::TensorMetadata;
use burn::tensor::{DType, Shape};
use burn_cubecl::tensor::CubeTensor;
use cubecl_wgpu::{AutoCompiler, WgpuServer, wgpu};

use crate::metal_linear::{
    WgpuMetalInterop, ensure_contiguous_tracked, lookup_wgpu_interop, record_metal_adamw,
    record_metal_adamw_inplace, record_metal_global_norm, record_metal_grad_accum,
    skip_empty_submits,
};

fn raw_mtl_ptr(buf: &wgpu::Buffer) -> Option<*mut c_void> {
    unsafe {
        buf.as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void)
    }
}

fn ensure_new_out_slices_init(
    interop: &WgpuMetalInterop,
    ctx: &mut MetalExternalContext,
    slices: &[(&wgpu::Buffer, *mut c_void, u64, u64)],
    label: &'static str,
) -> Result<(), String> {
    let mut need_clear = Vec::new();
    for &(buf, ptr, off, bytes) in slices {
        if bytes == 0 {
            continue;
        }
        let clear_len = bytes.next_multiple_of(4);
        if (off & 3) != 0 || clear_len > buf.size().saturating_sub(off) {
            return Err(format!("{label}: output buffer range unaligned or OOB"));
        }
        let is_init = unsafe { ctx.buffer_range_is_init(ptr, off, clear_len) };
        if !is_init {
            need_clear.push((buf, ptr, off, clear_len));
        }
    }
    if !need_clear.is_empty() {
        let mut enc = interop
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        for &(buf, _, off, clear_len) in &need_clear {
            enc.clear_buffer(buf, off, Some(clear_len));
        }
        interop.queue.submit([enc.finish()]);
        for &(_, ptr, off, clear_len) in &need_clear {
            unsafe { ctx.buffer_mark_range_init(ptr, off, clear_len) };
        }
    } else if !skip_empty_submits() {
        interop.queue.submit([]);
    }
    Ok(())
}

/// Compute global squared L2 gradient norm across all FP32 gradient tensors in ONE Metal CB,
/// fusing `inv_scale` without materializing scaled gradient tensors.
pub(crate) fn try_wgpu_metal_global_sq_norm(
    grads: Vec<CubeTensor>,
    inv_scale: f32,
) -> Result<CubeTensor, Vec<CubeTensor>> {
    if grads.is_empty() {
        return Err(grads);
    }
    let first_dev = grads[0].device.clone();
    if grads[0].client.is_capturing() {
        return Err(grads);
    }
    for g in &grads {
        if g.dtype != DType::F32 || g.device != first_dev {
            return Err(grads);
        }
        if g.shape().num_elements() > u32::MAX as usize {
            return Err(grads);
        }
    }
    let Some(interop) = lookup_wgpu_interop(&first_dev) else {
        return Err(grads);
    };

    let grads_c: Vec<CubeTensor> = grads.into_iter().map(ensure_contiguous_tracked).collect();
    let client = grads_c[0].client.clone();

    let out_handle = client.empty(4);
    let out_tensor = CubeTensor::new_contiguous(
        client.clone(),
        first_dev,
        Shape::new([1]),
        out_handle.clone(),
        DType::F32,
    );

    let mut res_gs = Vec::with_capacity(grads_c.len());
    for g in &grads_c {
        match client.get_resource::<WgpuServer<AutoCompiler>>(g.handle.clone()) {
            Ok(r) => res_gs.push(r),
            Err(_) => return Err(grads_c),
        }
    }
    let res_out = match client.get_resource::<WgpuServer<AutoCompiler>>(out_handle) {
        Ok(r) => r,
        Err(_) => return Err(grads_c),
    };

    if res_out.resource().size < 4 || (res_out.resource().offset & 3) != 0 {
        return Err(grads_c);
    }
    for (g, rg) in grads_c.iter().zip(res_gs.iter()) {
        let bytes = (g.shape().num_elements() as u64).saturating_mul(4);
        if rg.resource().size < bytes || (rg.resource().offset & 3) != 0 {
            return Err(grads_c);
        }
    }

    if client.flush().is_err() {
        return Err(grads_c);
    }

    let mut ops = Vec::with_capacity(grads_c.len());
    for (g, rg) in grads_c.iter().zip(res_gs.iter()) {
        let Some(pg) = raw_mtl_ptr(&rg.resource().buffer) else {
            return Err(grads_c);
        };
        ops.push(RawSqNormOp {
            count: g.shape().num_elements() as u32,
            buf_g_ptr: pg,
            g_offset: rg.resource().offset,
        });
    }
    let Some(pout) = raw_mtl_ptr(&res_out.resource().buffer) else {
        return Err(grads_c);
    };
    let out_off = res_out.resource().offset;

    let exec_res = {
        let mut ctx = interop.ctx.lock().unwrap();
        match ensure_new_out_slices_init(
            &interop,
            &mut ctx,
            &[(&res_out.resource().buffer, pout, out_off, 4)],
            "bellows_metal_init_global_norm",
        ) {
            Ok(()) => unsafe {
                ctx.exec_global_sq_norm_raw(
                    &ops,
                    inv_scale,
                    pout,
                    out_off,
                    false,
                    Some(Box::new(move || {
                        drop(res_gs);
                        drop(res_out);
                    })),
                )
            },
            Err(e) => Err(e),
        }
    };

    match exec_res {
        Ok(()) => {
            if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            record_metal_global_norm();
            Ok(out_tensor)
        }
        Err(_) => Err(grads_c),
    }
}

pub(crate) struct MetalAdamWArgs {
    pub ws: Vec<CubeTensor>,
    pub gs: Vec<CubeTensor>,
    pub m1s: Vec<CubeTensor>,
    pub m2s: Vec<CubeTensor>,
    pub wd_factors: Vec<f32>,
    pub first_step: bool,
    pub hyper: RawAdamWHyper,
}

/// Execute strict-FP32 decoupled AdamW across all parameter tensors in ONE Metal CB.
/// Mutates `w`, `m1`, `m2` in-place whenever `can_mut()` holds (zero allocation); safely
/// allocates fresh output slices when aliased or on `first_step`.
/// Returns flat `[w_0..w_{N-1}, m1_0..m1_{N-1}, m2_0..m2_{N-1}]`.
pub(crate) fn try_wgpu_metal_adamw_multi(
    args: MetalAdamWArgs,
) -> Result<Vec<CubeTensor>, Box<MetalAdamWArgs>> {
    let n = args.ws.len();
    if n == 0 || args.gs.len() != n || args.wd_factors.len() != n {
        return Err(Box::new(args));
    }
    if !args.first_step && (args.m1s.len() != n || args.m2s.len() != n) {
        return Err(Box::new(args));
    }
    let first_dev = args.ws[0].device.clone();
    if args.ws[0].client.is_capturing() {
        return Err(Box::new(args));
    }
    for i in 0..n {
        let w = &args.ws[i];
        let g = &args.gs[i];
        if w.dtype != DType::F32
            || g.dtype != DType::F32
            || w.device != first_dev
            || g.device != first_dev
            || w.shape() != g.shape()
            || w.shape().num_elements() > u32::MAX as usize
        {
            return Err(Box::new(args));
        }
        if !args.first_step {
            let m1 = &args.m1s[i];
            let m2 = &args.m2s[i];
            if m1.dtype != DType::F32
                || m2.dtype != DType::F32
                || m1.device != first_dev
                || m2.device != first_dev
                || m1.shape() != w.shape()
                || m2.shape() != w.shape()
            {
                return Err(Box::new(args));
            }
        }
    }
    let Some(interop) = lookup_wgpu_interop(&first_dev) else {
        return Err(Box::new(args));
    };

    let MetalAdamWArgs {
        ws,
        gs,
        m1s,
        m2s,
        wd_factors,
        first_step,
        hyper,
    } = args;

    let ws_c: Vec<CubeTensor> = ws.into_iter().map(ensure_contiguous_tracked).collect();
    let gs_c: Vec<CubeTensor> = gs.into_iter().map(ensure_contiguous_tracked).collect();
    let m1s_c: Vec<CubeTensor> = if first_step {
        Vec::new()
    } else {
        m1s.into_iter().map(ensure_contiguous_tracked).collect()
    };
    let m2s_c: Vec<CubeTensor> = if first_step {
        Vec::new()
    } else {
        m2s.into_iter().map(ensure_contiguous_tracked).collect()
    };

    let client = ws_c[0].client.clone();

    let mut w_outs = Vec::with_capacity(n);
    let mut m1_outs = Vec::with_capacity(n);
    let mut m2_outs = Vec::with_capacity(n);
    let mut w_is_new = Vec::with_capacity(n);
    let mut m1_is_new = Vec::with_capacity(n);
    let mut m2_is_new = Vec::with_capacity(n);

    for i in 0..n {
        let shape = ws_c[i].shape();
        let bytes_u = shape.num_elements() * 4;
        if ws_c[i].can_mut() {
            w_outs.push(ws_c[i].clone());
            w_is_new.push(false);
        } else {
            let h = client.empty(bytes_u);
            w_outs.push(CubeTensor::new_contiguous(
                client.clone(),
                first_dev.clone(),
                shape.clone(),
                h,
                DType::F32,
            ));
            w_is_new.push(true);
        }
        if !first_step && m1s_c[i].can_mut() {
            m1_outs.push(m1s_c[i].clone());
            m1_is_new.push(false);
        } else {
            let h = client.empty(bytes_u);
            m1_outs.push(CubeTensor::new_contiguous(
                client.clone(),
                first_dev.clone(),
                shape.clone(),
                h,
                DType::F32,
            ));
            m1_is_new.push(true);
        }
        if !first_step && m2s_c[i].can_mut() {
            m2_outs.push(m2s_c[i].clone());
            m2_is_new.push(false);
        } else {
            let h = client.empty(bytes_u);
            m2_outs.push(CubeTensor::new_contiguous(
                client.clone(),
                first_dev.clone(),
                shape,
                h,
                DType::F32,
            ));
            m2_is_new.push(true);
        }
    }

    let make_err = || {
        Err(Box::new(MetalAdamWArgs {
            ws: ws_c.clone(),
            gs: gs_c.clone(),
            m1s: m1s_c.clone(),
            m2s: m2s_c.clone(),
            wd_factors: wd_factors.clone(),
            first_step,
            hyper,
        }))
    };

    let mut pinned = Vec::with_capacity(n * 7);
    let mut ops = Vec::with_capacity(n);
    // Indices into `pinned` for newly allocated output buffers that must be marked init.
    let mut new_out_pin_indices: Vec<(usize, *mut c_void, u64, u64)> = Vec::new();

    // Flush pending wgpu work BEFORE grabbing raw pointers and dispatching Metal.
    if client.flush().is_err() {
        return make_err();
    }

    for i in 0..n {
        let count = ws_c[i].shape().num_elements();
        let bytes = (count as u64).saturating_mul(4);

        let r_wi = match client.get_resource::<WgpuServer<AutoCompiler>>(ws_c[i].handle.clone()) {
            Ok(r) => r,
            Err(_) => return make_err(),
        };
        let r_gi = match client.get_resource::<WgpuServer<AutoCompiler>>(gs_c[i].handle.clone()) {
            Ok(r) => r,
            Err(_) => return make_err(),
        };
        if r_wi.resource().size < bytes
            || r_gi.resource().size < bytes
            || (r_wi.resource().offset & 3) != 0
            || (r_gi.resource().offset & 3) != 0
        {
            return make_err();
        }
        let Some(p_wi) = raw_mtl_ptr(&r_wi.resource().buffer) else {
            return make_err();
        };
        let wi_off = r_wi.resource().offset;
        let Some(p_gi) = raw_mtl_ptr(&r_gi.resource().buffer) else {
            return make_err();
        };
        let gi_off = r_gi.resource().offset;
        pinned.push(r_wi);
        pinned.push(r_gi);

        let (p_wo, wo_off) = if !w_is_new[i] {
            (p_wi, wi_off)
        } else {
            let r_wo =
                match client.get_resource::<WgpuServer<AutoCompiler>>(w_outs[i].handle.clone()) {
                    Ok(r) => r,
                    Err(_) => return make_err(),
                };
            if r_wo.resource().size < bytes || (r_wo.resource().offset & 3) != 0 {
                return make_err();
            }
            let Some(p) = raw_mtl_ptr(&r_wo.resource().buffer) else {
                return make_err();
            };
            let off = r_wo.resource().offset;
            let idx = pinned.len();
            pinned.push(r_wo);
            new_out_pin_indices.push((idx, p, off, bytes));
            (p, off)
        };

        let (p_m1i, m1i_off, p_m1o, m1o_off) = if first_step {
            let r_m1o =
                match client.get_resource::<WgpuServer<AutoCompiler>>(m1_outs[i].handle.clone()) {
                    Ok(r) => r,
                    Err(_) => return make_err(),
                };
            if r_m1o.resource().size < bytes || (r_m1o.resource().offset & 3) != 0 {
                return make_err();
            }
            let Some(p) = raw_mtl_ptr(&r_m1o.resource().buffer) else {
                return make_err();
            };
            let off = r_m1o.resource().offset;
            let idx = pinned.len();
            pinned.push(r_m1o);
            new_out_pin_indices.push((idx, p, off, bytes));
            (std::ptr::null_mut(), 0, p, off)
        } else {
            let r_m1i =
                match client.get_resource::<WgpuServer<AutoCompiler>>(m1s_c[i].handle.clone()) {
                    Ok(r) => r,
                    Err(_) => return make_err(),
                };
            if r_m1i.resource().size < bytes || (r_m1i.resource().offset & 3) != 0 {
                return make_err();
            }
            let Some(pi) = raw_mtl_ptr(&r_m1i.resource().buffer) else {
                return make_err();
            };
            let off_i = r_m1i.resource().offset;
            pinned.push(r_m1i);
            if !m1_is_new[i] {
                (pi, off_i, pi, off_i)
            } else {
                let r_m1o = match client
                    .get_resource::<WgpuServer<AutoCompiler>>(m1_outs[i].handle.clone())
                {
                    Ok(r) => r,
                    Err(_) => return make_err(),
                };
                if r_m1o.resource().size < bytes || (r_m1o.resource().offset & 3) != 0 {
                    return make_err();
                }
                let Some(po) = raw_mtl_ptr(&r_m1o.resource().buffer) else {
                    return make_err();
                };
                let off_o = r_m1o.resource().offset;
                let idx = pinned.len();
                pinned.push(r_m1o);
                new_out_pin_indices.push((idx, po, off_o, bytes));
                (pi, off_i, po, off_o)
            }
        };

        let (p_m2i, m2i_off, p_m2o, m2o_off) = if first_step {
            let r_m2o =
                match client.get_resource::<WgpuServer<AutoCompiler>>(m2_outs[i].handle.clone()) {
                    Ok(r) => r,
                    Err(_) => return make_err(),
                };
            if r_m2o.resource().size < bytes || (r_m2o.resource().offset & 3) != 0 {
                return make_err();
            }
            let Some(p) = raw_mtl_ptr(&r_m2o.resource().buffer) else {
                return make_err();
            };
            let off = r_m2o.resource().offset;
            let idx = pinned.len();
            pinned.push(r_m2o);
            new_out_pin_indices.push((idx, p, off, bytes));
            (std::ptr::null_mut(), 0, p, off)
        } else {
            let r_m2i =
                match client.get_resource::<WgpuServer<AutoCompiler>>(m2s_c[i].handle.clone()) {
                    Ok(r) => r,
                    Err(_) => return make_err(),
                };
            if r_m2i.resource().size < bytes || (r_m2i.resource().offset & 3) != 0 {
                return make_err();
            }
            let Some(pi) = raw_mtl_ptr(&r_m2i.resource().buffer) else {
                return make_err();
            };
            let off_i = r_m2i.resource().offset;
            pinned.push(r_m2i);
            if !m2_is_new[i] {
                (pi, off_i, pi, off_i)
            } else {
                let r_m2o = match client
                    .get_resource::<WgpuServer<AutoCompiler>>(m2_outs[i].handle.clone())
                {
                    Ok(r) => r,
                    Err(_) => return make_err(),
                };
                if r_m2o.resource().size < bytes || (r_m2o.resource().offset & 3) != 0 {
                    return make_err();
                }
                let Some(po) = raw_mtl_ptr(&r_m2o.resource().buffer) else {
                    return make_err();
                };
                let off_o = r_m2o.resource().offset;
                let idx = pinned.len();
                pinned.push(r_m2o);
                new_out_pin_indices.push((idx, po, off_o, bytes));
                (pi, off_i, po, off_o)
            }
        };

        ops.push(RawAdamWOp {
            count: count as u32,
            first_step: u32::from(first_step),
            wd_factor: wd_factors[i],
            buf_w_in_ptr: p_wi,
            w_in_offset: wi_off,
            buf_g_in_ptr: p_gi,
            g_in_offset: gi_off,
            buf_m1_in_ptr: p_m1i,
            m1_in_offset: m1i_off,
            buf_m2_in_ptr: p_m2i,
            m2_in_offset: m2i_off,
            buf_w_out_ptr: p_wo,
            w_out_offset: wo_off,
            buf_m1_out_ptr: p_m1o,
            m1_out_offset: m1o_off,
            buf_m2_out_ptr: p_m2o,
            m2_out_offset: m2o_off,
        });
    }

    let exec_res = {
        let mut ctx = interop.ctx.lock().unwrap();
        let init_slices: Vec<(&wgpu::Buffer, *mut c_void, u64, u64)> = new_out_pin_indices
            .iter()
            .map(|&(idx, ptr, off, bytes)| (&pinned[idx].resource().buffer, ptr, off, bytes))
            .collect();
        match ensure_new_out_slices_init(
            &interop,
            &mut ctx,
            &init_slices,
            "bellows_metal_init_adamw",
        ) {
            Ok(()) => unsafe {
                ctx.exec_adamw_multi_raw(
                    &ops,
                    &hyper,
                    false,
                    Some(Box::new(move || {
                        drop(pinned);
                    })),
                )
            },
            Err(e) => Err(e),
        }
    };

    match exec_res {
        Ok(()) => {
            if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            record_metal_adamw();
            let inplace_cnt = w_is_new.iter().filter(|&&b| !b).count() as u64;
            let oop_cnt = w_is_new.iter().filter(|&&b| b).count() as u64;
            record_metal_adamw_inplace(inplace_cnt, oop_cnt);
            let mut out = Vec::with_capacity(n * 3);
            out.extend(w_outs);
            out.extend(m1_outs);
            out.extend(m2_outs);
            Ok(out)
        }
        Err(_) => make_err(),
    }
}

pub(crate) type GradAccumPair = (Vec<CubeTensor>, Vec<CubeTensor>);

/// Accumulate `dst[i] + src[i]` across all parameter gradient tensors in ONE Metal CB
/// (in-place when `can_mut()` holds, out-of-place when aliased).
pub(crate) fn try_wgpu_metal_grad_accum_multi(
    dsts: Vec<CubeTensor>,
    srcs: Vec<CubeTensor>,
) -> Result<Vec<CubeTensor>, Box<GradAccumPair>> {
    let n = dsts.len();
    if n == 0 || srcs.len() != n {
        return Err(Box::new((dsts, srcs)));
    }
    let first_dev = dsts[0].device.clone();
    if dsts[0].client.is_capturing() {
        return Err(Box::new((dsts, srcs)));
    }
    for i in 0..n {
        if dsts[i].dtype != DType::F32
            || srcs[i].dtype != DType::F32
            || dsts[i].device != first_dev
            || srcs[i].device != first_dev
            || dsts[i].shape() != srcs[i].shape()
            || dsts[i].shape().num_elements() > u32::MAX as usize
        {
            return Err(Box::new((dsts, srcs)));
        }
    }
    let Some(interop) = lookup_wgpu_interop(&first_dev) else {
        return Err(Box::new((dsts, srcs)));
    };

    let dsts_c: Vec<CubeTensor> = dsts.into_iter().map(ensure_contiguous_tracked).collect();
    let srcs_c: Vec<CubeTensor> = srcs.into_iter().map(ensure_contiguous_tracked).collect();
    let client = dsts_c[0].client.clone();

    let mut outs = Vec::with_capacity(n);
    let mut is_new = Vec::with_capacity(n);
    for d in &dsts_c {
        if d.can_mut() {
            outs.push(d.clone());
            is_new.push(false);
        } else {
            let shape = d.shape();
            let h = client.empty(shape.num_elements() * 4);
            outs.push(CubeTensor::new_contiguous(
                client.clone(),
                first_dev.clone(),
                shape,
                h,
                DType::F32,
            ));
            is_new.push(true);
        }
    }

    if client.flush().is_err() {
        return Err(Box::new((dsts_c, srcs_c)));
    }

    let mut pinned = Vec::with_capacity(n * 3);
    let mut ops = Vec::with_capacity(n);
    let mut new_out_pin_indices: Vec<(usize, *mut c_void, u64, u64)> = Vec::new();

    for i in 0..n {
        let count = dsts_c[i].shape().num_elements();
        let bytes = (count as u64).saturating_mul(4);
        let r_a = match client.get_resource::<WgpuServer<AutoCompiler>>(dsts_c[i].handle.clone()) {
            Ok(r) => r,
            Err(_) => return Err(Box::new((dsts_c, srcs_c))),
        };
        let r_b = match client.get_resource::<WgpuServer<AutoCompiler>>(srcs_c[i].handle.clone()) {
            Ok(r) => r,
            Err(_) => return Err(Box::new((dsts_c, srcs_c))),
        };
        if r_a.resource().size < bytes
            || r_b.resource().size < bytes
            || (r_a.resource().offset & 3) != 0
            || (r_b.resource().offset & 3) != 0
        {
            return Err(Box::new((dsts_c, srcs_c)));
        }
        let (Some(pa), Some(pb)) = (
            raw_mtl_ptr(&r_a.resource().buffer),
            raw_mtl_ptr(&r_b.resource().buffer),
        ) else {
            return Err(Box::new((dsts_c, srcs_c)));
        };
        let a_off = r_a.resource().offset;
        let b_off = r_b.resource().offset;
        pinned.push(r_a);
        pinned.push(r_b);

        let (po, o_off) = if !is_new[i] {
            (pa, a_off)
        } else {
            let r_o = match client.get_resource::<WgpuServer<AutoCompiler>>(outs[i].handle.clone())
            {
                Ok(r) => r,
                Err(_) => return Err(Box::new((dsts_c, srcs_c))),
            };
            if r_o.resource().size < bytes || (r_o.resource().offset & 3) != 0 {
                return Err(Box::new((dsts_c, srcs_c)));
            }
            let Some(p) = raw_mtl_ptr(&r_o.resource().buffer) else {
                return Err(Box::new((dsts_c, srcs_c)));
            };
            let off = r_o.resource().offset;
            let idx = pinned.len();
            pinned.push(r_o);
            new_out_pin_indices.push((idx, p, off, bytes));
            (p, off)
        };

        ops.push(RawGradAccumOp {
            count: count as u32,
            buf_a_ptr: pa,
            a_offset: a_off,
            buf_b_ptr: pb,
            b_offset: b_off,
            buf_out_ptr: po,
            out_offset: o_off,
        });
    }

    let exec_res = {
        let mut ctx = interop.ctx.lock().unwrap();
        let init_slices: Vec<(&wgpu::Buffer, *mut c_void, u64, u64)> = new_out_pin_indices
            .iter()
            .map(|&(idx, ptr, off, bytes)| (&pinned[idx].resource().buffer, ptr, off, bytes))
            .collect();
        match ensure_new_out_slices_init(
            &interop,
            &mut ctx,
            &init_slices,
            "bellows_metal_init_grad_accum",
        ) {
            Ok(()) => unsafe {
                ctx.exec_grad_accum_multi_raw(
                    &ops,
                    false,
                    Some(Box::new(move || {
                        drop(pinned);
                    })),
                )
            },
            Err(e) => Err(e),
        }
    };

    match exec_res {
        Ok(()) => {
            if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            record_metal_grad_accum();
            Ok(outs)
        }
        Err(_) => Err(Box::new((dsts_c, srcs_c))),
    }
}
