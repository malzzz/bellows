#![cfg(all(target_os = "macos", feature = "mps-linear"))]

use std::ffi::c_void;
use std::sync::Arc;

use bellows_metal::MetalExternalContext;
use burn::backend::TensorMetadata;
use burn::tensor::{DType, Shape};
use burn_cubecl::tensor::CubeTensor;
use cubecl_wgpu::{AutoCompiler, WgpuServer, wgpu};

use crate::metal_linear::{
    WgpuMetalInterop, amp_linear_store_w_transposed, ensure_contiguous_tracked,
    lookup_wgpu_interop, record_amp_linear_bwd, record_amp_linear_fwd, record_amp_qkv_bwd,
    record_amp_qkv_fwd, record_metal_attn_f16_bwd, record_metal_attn_f16_fwd,
    record_metal_gelu_bwd, record_metal_gelu_fwd, record_metal_ln_bwd, record_metal_ln_fwd,
    skip_empty_submits,
};

fn raw_mtl_ptr(buf: &wgpu::Buffer) -> Option<*mut c_void> {
    unsafe {
        buf.as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void)
    }
}

/// Ensure every caller-owned output slice `[offset, offset + bytes.next_multiple_of(4))` has
/// been marked initialized in `wgpu-core`'s `BufferInitTracker` (emitting a `clear_buffer`
/// only once per freshly allocated CubeCL pool page, and skipping it completely in steady state).
fn ensure_out_slices_init(
    interop: &WgpuMetalInterop,
    ctx: &mut MetalExternalContext,
    slices: &[(&wgpu::Buffer, *mut c_void, u64, u64)],
    label: &'static str,
) -> Result<(), String> {
    let mut need_clear = Vec::new();
    for &(buf, ptr, off, bytes) in slices {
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

pub(crate) type LnFwdFallback = Box<(CubeTensor, CubeTensor, Option<CubeTensor>)>;

pub(crate) fn try_wgpu_metal_layernorm_fwd(
    x: CubeTensor,
    gamma: CubeTensor,
    beta: Option<CubeTensor>,
    eps: f32,
    out_f16: bool,
) -> Result<(CubeTensor, CubeTensor, CubeTensor), LnFwdFallback> {
    let x_shape = x.shape();
    let rank = x_shape.num_dims();
    if rank < 2 || gamma.shape().num_dims() != 1 {
        return Err(Box::new((x, gamma, beta)));
    }
    let d = x_shape[rank - 1];
    let m = x_shape.num_elements().checked_div(d).unwrap_or(0);
    if m == 0 || d == 0 || gamma.shape()[0] != d {
        return Err(Box::new((x, gamma, beta)));
    }
    if let Some(ref b) = beta
        && (b.shape().num_dims() != 1
            || b.shape()[0] != d
            || b.dtype != DType::F32
            || b.device != x.device)
    {
        return Err(Box::new((x, gamma, beta)));
    }
    if x.dtype != DType::F32
        || gamma.dtype != DType::F32
        || x.device != gamma.device
        || x.client.is_capturing()
    {
        return Err(Box::new((x, gamma, beta)));
    }
    let Some(interop) = lookup_wgpu_interop(&x.device) else {
        return Err(Box::new((x, gamma, beta)));
    };

    let x_c = ensure_contiguous_tracked(x);
    let g_c = ensure_contiguous_tracked(gamma);
    let b_c = beta.map(ensure_contiguous_tracked);

    let client = x_c.client.clone();
    let device = x_c.device.clone();
    let out_dtype = if out_f16 { DType::F16 } else { DType::F32 };
    let y_bytes_u = x_shape.num_elements() * out_dtype.size();
    let stat_shape = Shape::new([m]);
    let stat_bytes_u = m * DType::F32.size();

    let y_handle = client.empty(y_bytes_u);
    let mean_handle = client.empty(stat_bytes_u);
    let rstd_handle = client.empty(stat_bytes_u);
    let y_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        x_shape.clone(),
        y_handle.clone(),
        out_dtype,
    );
    let mean_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        stat_shape.clone(),
        mean_handle.clone(),
        DType::F32,
    );
    let rstd_out = CubeTensor::new_contiguous(
        client.clone(),
        device,
        stat_shape,
        rstd_handle.clone(),
        DType::F32,
    );

    let res_x = match client.get_resource::<WgpuServer<AutoCompiler>>(x_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, g_c, b_c))),
    };
    let res_g = match client.get_resource::<WgpuServer<AutoCompiler>>(g_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, g_c, b_c))),
    };
    let res_b = match b_c.as_ref() {
        Some(bt) => match client.get_resource::<WgpuServer<AutoCompiler>>(bt.handle.clone()) {
            Ok(r) => Some(r),
            Err(_) => return Err(Box::new((x_c, g_c, b_c))),
        },
        None => None,
    };
    let res_y = match client.get_resource::<WgpuServer<AutoCompiler>>(y_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, g_c, b_c))),
    };
    let res_mean = match client.get_resource::<WgpuServer<AutoCompiler>>(mean_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, g_c, b_c))),
    };
    let res_rstd = match client.get_resource::<WgpuServer<AutoCompiler>>(rstd_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, g_c, b_c))),
    };

    let x_bytes = (m as u64).saturating_mul(d as u64).saturating_mul(4);
    let y_bytes = (m as u64)
        .saturating_mul(d as u64)
        .saturating_mul(out_dtype.size() as u64);
    let d_bytes = (d as u64).saturating_mul(4);
    let m_bytes = (m as u64).saturating_mul(4);
    if res_x.resource().size < x_bytes
        || res_g.resource().size < d_bytes
        || res_b.as_ref().is_some_and(|r| r.resource().size < d_bytes)
        || res_y.resource().size < y_bytes
        || res_mean.resource().size < m_bytes
        || res_rstd.resource().size < m_bytes
    {
        return Err(Box::new((x_c, g_c, b_c)));
    }

    let x_off = res_x.resource().offset;
    let g_off = res_g.resource().offset;
    let b_off = res_b.as_ref().map(|r| r.resource().offset).unwrap_or(0);
    let y_off = res_y.resource().offset;
    let mean_off = res_mean.resource().offset;
    let rstd_off = res_rstd.resource().offset;
    if (x_off & 3) != 0
        || (g_off & 3) != 0
        || (res_b.is_some() && (b_off & 3) != 0)
        || (y_off & 3) != 0
        || (mean_off & 3) != 0
        || (rstd_off & 3) != 0
    {
        return Err(Box::new((x_c, g_c, b_c)));
    }
    if client.flush().is_err() {
        return Err(Box::new((x_c, g_c, b_c)));
    }

    let px = raw_mtl_ptr(&res_x.resource().buffer);
    let pg = raw_mtl_ptr(&res_g.resource().buffer);
    let pb = res_b
        .as_ref()
        .and_then(|r| raw_mtl_ptr(&r.resource().buffer));
    let py = raw_mtl_ptr(&res_y.resource().buffer);
    let pm = raw_mtl_ptr(&res_mean.resource().buffer);
    let pr = raw_mtl_ptr(&res_rstd.resource().buffer);

    let (Some(px), Some(pg), Some(py), Some(pm), Some(pr)) = (px, pg, py, pm, pr) else {
        return Err(Box::new((x_c, g_c, b_c)));
    };
    if res_b.is_some() && pb.is_none() {
        return Err(Box::new((x_c, g_c, b_c)));
    }

    let exec_result = {
        let mut ctx = interop.ctx.lock().unwrap();
        let init_res = ensure_out_slices_init(
            &interop,
            &mut ctx,
            &[
                (&res_y.resource().buffer, py, y_off, y_bytes),
                (&res_mean.resource().buffer, pm, mean_off, m_bytes),
                (&res_rstd.resource().buffer, pr, rstd_off, m_bytes),
            ],
            "bellows_metal_init_ln_fwd",
        );
        match init_res {
            Ok(()) => unsafe {
                ctx.exec_layernorm_fwd_raw(
                    m,
                    d,
                    eps,
                    out_f16,
                    px,
                    x_off,
                    pg,
                    g_off,
                    pb.map(|p| (p, b_off)),
                    py,
                    y_off,
                    pm,
                    mean_off,
                    pr,
                    rstd_off,
                    false,
                    Some(Box::new(move || {
                        drop(res_x);
                        drop(res_g);
                        drop(res_b);
                        drop(res_y);
                        drop(res_mean);
                        drop(res_rstd);
                    })),
                )
            },
            Err(e) => Err(e),
        }
    };

    match exec_result {
        Ok(()) => {
            if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            record_metal_ln_fwd();
            Ok((y_out, mean_out, rstd_out))
        }
        Err(_) => Err(Box::new((x_c, g_c, b_c))),
    }
}

pub(crate) type LnBwdFallback = Box<(CubeTensor, CubeTensor, CubeTensor, CubeTensor, CubeTensor)>;

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_wgpu_metal_layernorm_bwd(
    x: CubeTensor,
    grad_y: CubeTensor,
    gamma: CubeTensor,
    mean: CubeTensor,
    rstd: CubeTensor,
    eps: f32,
    want_db: bool,
) -> Result<(CubeTensor, CubeTensor, Option<CubeTensor>), LnBwdFallback> {
    let x_shape = x.shape();
    let rank = x_shape.num_dims();
    if rank < 2 || grad_y.shape() != x_shape || gamma.shape().num_dims() != 1 {
        return Err(Box::new((x, grad_y, gamma, mean, rstd)));
    }
    let d = x_shape[rank - 1];
    let m = x_shape.num_elements().checked_div(d).unwrap_or(0);
    if m == 0
        || d == 0
        || gamma.shape()[0] != d
        || mean.shape() != Shape::new([m])
        || rstd.shape() != Shape::new([m])
    {
        return Err(Box::new((x, grad_y, gamma, mean, rstd)));
    }
    let dy_f16 = match grad_y.dtype {
        DType::F32 => false,
        DType::F16 => true,
        _ => return Err(Box::new((x, grad_y, gamma, mean, rstd))),
    };
    if x.dtype != DType::F32
        || gamma.dtype != DType::F32
        || mean.dtype != DType::F32
        || rstd.dtype != DType::F32
        || x.device != grad_y.device
        || x.device != gamma.device
        || x.device != mean.device
        || x.device != rstd.device
        || x.client.is_capturing()
    {
        return Err(Box::new((x, grad_y, gamma, mean, rstd)));
    }
    let Some(interop) = lookup_wgpu_interop(&x.device) else {
        return Err(Box::new((x, grad_y, gamma, mean, rstd)));
    };

    let x_c = ensure_contiguous_tracked(x);
    let dy_c = ensure_contiguous_tracked(grad_y);
    let g_c = ensure_contiguous_tracked(gamma);
    let m_c = ensure_contiguous_tracked(mean);
    let r_c = ensure_contiguous_tracked(rstd);

    let client = x_c.client.clone();
    let device = x_c.device.clone();
    let dx_handle = client.empty(x_shape.num_elements() * DType::F32.size());
    let dg_handle = client.empty(d * DType::F32.size());
    let db_handle = want_db.then(|| client.empty(d * DType::F32.size()));
    let dx_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        x_shape.clone(),
        dx_handle.clone(),
        DType::F32,
    );
    let dg_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        Shape::new([d]),
        dg_handle.clone(),
        DType::F32,
    );
    let db_out = db_handle.as_ref().map(|h| {
        CubeTensor::new_contiguous(
            client.clone(),
            device,
            Shape::new([d]),
            h.clone(),
            DType::F32,
        )
    });

    let res_x = match client.get_resource::<WgpuServer<AutoCompiler>>(x_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, dy_c, g_c, m_c, r_c))),
    };
    let res_dy = match client.get_resource::<WgpuServer<AutoCompiler>>(dy_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, dy_c, g_c, m_c, r_c))),
    };
    let res_g = match client.get_resource::<WgpuServer<AutoCompiler>>(g_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, dy_c, g_c, m_c, r_c))),
    };
    let res_m = match client.get_resource::<WgpuServer<AutoCompiler>>(m_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, dy_c, g_c, m_c, r_c))),
    };
    let res_r = match client.get_resource::<WgpuServer<AutoCompiler>>(r_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, dy_c, g_c, m_c, r_c))),
    };
    let res_dx = match client.get_resource::<WgpuServer<AutoCompiler>>(dx_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, dy_c, g_c, m_c, r_c))),
    };
    let res_dg = match client.get_resource::<WgpuServer<AutoCompiler>>(dg_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, dy_c, g_c, m_c, r_c))),
    };
    let res_db = match db_handle {
        Some(h) => match client.get_resource::<WgpuServer<AutoCompiler>>(h) {
            Ok(r) => Some(r),
            Err(_) => return Err(Box::new((x_c, dy_c, g_c, m_c, r_c))),
        },
        None => None,
    };

    let x_bytes = (m as u64).saturating_mul(d as u64).saturating_mul(4);
    let dy_bytes = (m as u64)
        .saturating_mul(d as u64)
        .saturating_mul(if dy_f16 { 2 } else { 4 });
    let d_bytes = (d as u64).saturating_mul(4);
    let m_bytes = (m as u64).saturating_mul(4);
    if res_x.resource().size < x_bytes
        || res_dy.resource().size < dy_bytes
        || res_g.resource().size < d_bytes
        || res_m.resource().size < m_bytes
        || res_r.resource().size < m_bytes
        || res_dx.resource().size < x_bytes
        || res_dg.resource().size < d_bytes
        || res_db.as_ref().is_some_and(|r| r.resource().size < d_bytes)
    {
        return Err(Box::new((x_c, dy_c, g_c, m_c, r_c)));
    }

    let x_off = res_x.resource().offset;
    let dy_off = res_dy.resource().offset;
    let g_off = res_g.resource().offset;
    let m_off = res_m.resource().offset;
    let r_off = res_r.resource().offset;
    let dx_off = res_dx.resource().offset;
    let dg_off = res_dg.resource().offset;
    let db_off = res_db.as_ref().map(|r| r.resource().offset).unwrap_or(0);
    if (x_off & 3) != 0
        || (dy_off & (if dy_f16 { 1 } else { 3 })) != 0
        || (g_off & 3) != 0
        || (m_off & 3) != 0
        || (r_off & 3) != 0
        || (dx_off & 3) != 0
        || (dg_off & 3) != 0
        || (res_db.is_some() && (db_off & 3) != 0)
    {
        return Err(Box::new((x_c, dy_c, g_c, m_c, r_c)));
    }
    if client.flush().is_err() {
        return Err(Box::new((x_c, dy_c, g_c, m_c, r_c)));
    }

    let px = raw_mtl_ptr(&res_x.resource().buffer);
    let pdy = raw_mtl_ptr(&res_dy.resource().buffer);
    let pg = raw_mtl_ptr(&res_g.resource().buffer);
    let pm = raw_mtl_ptr(&res_m.resource().buffer);
    let pr = raw_mtl_ptr(&res_r.resource().buffer);
    let pdx = raw_mtl_ptr(&res_dx.resource().buffer);
    let pdg = raw_mtl_ptr(&res_dg.resource().buffer);
    let pdb = res_db
        .as_ref()
        .and_then(|r| raw_mtl_ptr(&r.resource().buffer));

    let (Some(px), Some(pdy), Some(pg), Some(pm), Some(pr), Some(pdx), Some(pdg)) =
        (px, pdy, pg, pm, pr, pdx, pdg)
    else {
        return Err(Box::new((x_c, dy_c, g_c, m_c, r_c)));
    };
    if res_db.is_some() && pdb.is_none() {
        return Err(Box::new((x_c, dy_c, g_c, m_c, r_c)));
    }

    let exec_result = {
        let mut ctx = interop.ctx.lock().unwrap();
        let mut out_slices = vec![
            (&res_dx.resource().buffer, pdx, dx_off, x_bytes),
            (&res_dg.resource().buffer, pdg, dg_off, d_bytes),
        ];
        if let (Some(rdb), Some(p)) = (res_db.as_ref(), pdb) {
            out_slices.push((&rdb.resource().buffer, p, db_off, d_bytes));
        }
        match ensure_out_slices_init(&interop, &mut ctx, &out_slices, "bellows_metal_init_ln_bwd") {
            Ok(()) => unsafe {
                ctx.exec_layernorm_bwd_raw(
                    m,
                    d,
                    eps,
                    dy_f16,
                    px,
                    x_off,
                    pdy,
                    dy_off,
                    pg,
                    g_off,
                    pm,
                    m_off,
                    pr,
                    r_off,
                    Some((pdx, dx_off)),
                    Some((pdg, dg_off)),
                    pdb.map(|p| (p, db_off)),
                    false,
                    Some(Box::new(move || {
                        drop(res_x);
                        drop(res_dy);
                        drop(res_g);
                        drop(res_m);
                        drop(res_r);
                        drop(res_dx);
                        drop(res_dg);
                        drop(res_db);
                    })),
                )
            },
            Err(e) => Err(e),
        }
    };

    match exec_result {
        Ok(()) => {
            if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            record_metal_ln_bwd();
            Ok((dx_out, dg_out, db_out))
        }
        Err(_) => Err(Box::new((x_c, dy_c, g_c, m_c, r_c))),
    }
}

pub(crate) fn try_wgpu_metal_gelu_fwd(x: CubeTensor) -> Result<CubeTensor, Box<CubeTensor>> {
    let count = x.shape().num_elements();
    let is_f16 = match x.dtype {
        DType::F32 => false,
        DType::F16 => true,
        _ => return Err(Box::new(x)),
    };
    if count == 0 || x.client.is_capturing() {
        return Err(Box::new(x));
    }
    let Some(interop) = lookup_wgpu_interop(&x.device) else {
        return Err(Box::new(x));
    };

    let x_c = ensure_contiguous_tracked(x);
    let client = x_c.client.clone();
    let device = x_c.device.clone();
    let dtype = x_c.dtype;
    let bytes = (count as u64).saturating_mul(dtype.size() as u64);
    let y_handle = client.empty(count * dtype.size());
    let y_out =
        CubeTensor::new_contiguous(client.clone(), device, x_c.shape(), y_handle.clone(), dtype);

    let res_x = match client.get_resource::<WgpuServer<AutoCompiler>>(x_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new(x_c)),
    };
    let res_y = match client.get_resource::<WgpuServer<AutoCompiler>>(y_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new(x_c)),
    };
    if res_x.resource().size < bytes || res_y.resource().size < bytes {
        return Err(Box::new(x_c));
    }
    let x_off = res_x.resource().offset;
    let y_off = res_y.resource().offset;
    let align_mask = if is_f16 { 1 } else { 3 };
    if (x_off & align_mask) != 0 || (y_off & 3) != 0 {
        return Err(Box::new(x_c));
    }
    if client.flush().is_err() {
        return Err(Box::new(x_c));
    }

    let px = raw_mtl_ptr(&res_x.resource().buffer);
    let py = raw_mtl_ptr(&res_y.resource().buffer);
    let (Some(px), Some(py)) = (px, py) else {
        return Err(Box::new(x_c));
    };

    let exec_result = {
        let mut ctx = interop.ctx.lock().unwrap();
        match ensure_out_slices_init(
            &interop,
            &mut ctx,
            &[(&res_y.resource().buffer, py, y_off, bytes)],
            "bellows_metal_init_gelu_fwd",
        ) {
            Ok(()) => unsafe {
                ctx.exec_gelu_fwd_raw(
                    count,
                    is_f16,
                    px,
                    x_off,
                    py,
                    y_off,
                    false,
                    Some(Box::new(move || {
                        drop(res_x);
                        drop(res_y);
                    })),
                )
            },
            Err(e) => Err(e),
        }
    };

    match exec_result {
        Ok(()) => {
            if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            record_metal_gelu_fwd();
            Ok(y_out)
        }
        Err(_) => Err(Box::new(x_c)),
    }
}

pub(crate) fn try_wgpu_metal_gelu_bwd(
    x: CubeTensor,
    grad_y: CubeTensor,
) -> Result<CubeTensor, Box<(CubeTensor, CubeTensor)>> {
    let count = x.shape().num_elements();
    let is_f16 = match x.dtype {
        DType::F32 => false,
        DType::F16 => true,
        _ => return Err(Box::new((x, grad_y))),
    };
    if count == 0
        || x.shape() != grad_y.shape()
        || x.dtype != grad_y.dtype
        || x.device != grad_y.device
        || x.client.is_capturing()
    {
        return Err(Box::new((x, grad_y)));
    }
    let Some(interop) = lookup_wgpu_interop(&x.device) else {
        return Err(Box::new((x, grad_y)));
    };

    let x_c = ensure_contiguous_tracked(x);
    let dy_c = ensure_contiguous_tracked(grad_y);
    let client = x_c.client.clone();
    let device = x_c.device.clone();
    let dtype = x_c.dtype;
    let bytes = (count as u64).saturating_mul(dtype.size() as u64);
    let dx_handle = client.empty(count * dtype.size());
    let dx_out = CubeTensor::new_contiguous(
        client.clone(),
        device,
        x_c.shape(),
        dx_handle.clone(),
        dtype,
    );

    let res_x = match client.get_resource::<WgpuServer<AutoCompiler>>(x_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, dy_c))),
    };
    let res_dy = match client.get_resource::<WgpuServer<AutoCompiler>>(dy_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, dy_c))),
    };
    let res_dx = match client.get_resource::<WgpuServer<AutoCompiler>>(dx_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, dy_c))),
    };
    if res_x.resource().size < bytes
        || res_dy.resource().size < bytes
        || res_dx.resource().size < bytes
    {
        return Err(Box::new((x_c, dy_c)));
    }
    let x_off = res_x.resource().offset;
    let dy_off = res_dy.resource().offset;
    let dx_off = res_dx.resource().offset;
    let align_mask = if is_f16 { 1 } else { 3 };
    if (x_off & align_mask) != 0 || (dy_off & align_mask) != 0 || (dx_off & 3) != 0 {
        return Err(Box::new((x_c, dy_c)));
    }
    if client.flush().is_err() {
        return Err(Box::new((x_c, dy_c)));
    }

    let px = raw_mtl_ptr(&res_x.resource().buffer);
    let pdy = raw_mtl_ptr(&res_dy.resource().buffer);
    let pdx = raw_mtl_ptr(&res_dx.resource().buffer);
    let (Some(px), Some(pdy), Some(pdx)) = (px, pdy, pdx) else {
        return Err(Box::new((x_c, dy_c)));
    };

    let exec_result = {
        let mut ctx = interop.ctx.lock().unwrap();
        match ensure_out_slices_init(
            &interop,
            &mut ctx,
            &[(&res_dx.resource().buffer, pdx, dx_off, bytes)],
            "bellows_metal_init_gelu_bwd",
        ) {
            Ok(()) => unsafe {
                ctx.exec_gelu_bwd_raw(
                    count,
                    is_f16,
                    px,
                    x_off,
                    pdy,
                    dy_off,
                    pdx,
                    dx_off,
                    false,
                    Some(Box::new(move || {
                        drop(res_x);
                        drop(res_dy);
                        drop(res_dx);
                    })),
                )
            },
            Err(e) => Err(e),
        }
    };

    match exec_result {
        Ok(()) => {
            if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            record_metal_gelu_bwd();
            Ok(dx_out)
        }
        Err(_) => Err(Box::new((x_c, dy_c))),
    }
}

pub(crate) type AttnF16FwdFallback = Box<(CubeTensor, CubeTensor, CubeTensor)>;

pub(crate) fn try_wgpu_metal_causal_attn_fwd_f16(
    q: CubeTensor,
    k: CubeTensor,
    v: CubeTensor,
    n_heads: usize,
) -> Result<(CubeTensor, CubeTensor), AttnF16FwdFallback> {
    let q_shape = q.shape();
    if q_shape.num_dims() != 3 || k.shape() != q_shape || v.shape() != q_shape {
        return Err(Box::new((q, k, v)));
    }
    let b = q_shape[0];
    let t = q_shape[1];
    let d = q_shape[2];
    if b == 0 || t == 0 || n_heads == 0 || !d.is_multiple_of(n_heads) {
        return Err(Box::new((q, k, v)));
    }
    let dh = d / n_heads;
    if !matches!(dh, 16 | 32 | 64) {
        return Err(Box::new((q, k, v)));
    }
    if q.dtype != DType::F16 || k.dtype != DType::F16 || v.dtype != DType::F16 {
        return Err(Box::new((q, k, v)));
    }
    if q.device != k.device || q.device != v.device || q.client.is_capturing() {
        return Err(Box::new((q, k, v)));
    }
    let Some(interop) = lookup_wgpu_interop(&q.device) else {
        return Err(Box::new((q, k, v)));
    };

    let q_c = ensure_contiguous_tracked(q);
    let k_c = ensure_contiguous_tracked(k);
    let v_c = ensure_contiguous_tracked(v);

    let client = q_c.client.clone();
    let device = q_c.device.clone();
    let o_shape = Shape::new([b, t, d]);
    let lse_shape = Shape::new([b, n_heads, t]);
    let o_handle = client.empty(o_shape.num_elements() * DType::F16.size());
    let lse_handle = client.empty(lse_shape.num_elements() * DType::F32.size());
    let o_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        o_shape,
        o_handle.clone(),
        DType::F16,
    );
    let lse_out = CubeTensor::new_contiguous(
        client.clone(),
        device,
        lse_shape,
        lse_handle.clone(),
        DType::F32,
    );

    let res_q = match client.get_resource::<WgpuServer<AutoCompiler>>(q_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c))),
    };
    let res_k = match client.get_resource::<WgpuServer<AutoCompiler>>(k_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c))),
    };
    let res_v = match client.get_resource::<WgpuServer<AutoCompiler>>(v_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c))),
    };
    let res_o = match client.get_resource::<WgpuServer<AutoCompiler>>(o_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c))),
    };
    let res_lse = match client.get_resource::<WgpuServer<AutoCompiler>>(lse_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c))),
    };

    let qkvo_bytes = (b as u64)
        .saturating_mul(t as u64)
        .saturating_mul(d as u64)
        .saturating_mul(2);
    let lse_bytes = (b as u64)
        .saturating_mul(n_heads as u64)
        .saturating_mul(t as u64)
        .saturating_mul(4);
    if res_q.resource().size < qkvo_bytes
        || res_k.resource().size < qkvo_bytes
        || res_v.resource().size < qkvo_bytes
        || res_o.resource().size < qkvo_bytes
        || res_lse.resource().size < lse_bytes
    {
        return Err(Box::new((q_c, k_c, v_c)));
    }
    let q_off = res_q.resource().offset;
    let k_off = res_k.resource().offset;
    let v_off = res_v.resource().offset;
    let o_off = res_o.resource().offset;
    let lse_off = res_lse.resource().offset;
    if (q_off & 7) != 0
        || (k_off & 7) != 0
        || (v_off & 7) != 0
        || (o_off & 7) != 0
        || (lse_off & 3) != 0
    {
        return Err(Box::new((q_c, k_c, v_c)));
    }
    if client.flush().is_err() {
        return Err(Box::new((q_c, k_c, v_c)));
    }

    let pq = raw_mtl_ptr(&res_q.resource().buffer);
    let pk = raw_mtl_ptr(&res_k.resource().buffer);
    let pv = raw_mtl_ptr(&res_v.resource().buffer);
    let po = raw_mtl_ptr(&res_o.resource().buffer);
    let plse = raw_mtl_ptr(&res_lse.resource().buffer);
    let (Some(pq), Some(pk), Some(pv), Some(po), Some(plse)) = (pq, pk, pv, po, plse) else {
        return Err(Box::new((q_c, k_c, v_c)));
    };

    let scale = 1.0_f32 / (dh as f32).sqrt();
    let exec_result = {
        let mut ctx = interop.ctx.lock().unwrap();
        match ensure_out_slices_init(
            &interop,
            &mut ctx,
            &[
                (&res_o.resource().buffer, po, o_off, qkvo_bytes),
                (&res_lse.resource().buffer, plse, lse_off, lse_bytes),
            ],
            "bellows_metal_init_attn_f16_fwd",
        ) {
            Ok(()) => unsafe {
                ctx.exec_causal_attn_fwd_f16_raw(
                    b,
                    t,
                    n_heads,
                    dh,
                    scale,
                    pq,
                    q_off,
                    pk,
                    k_off,
                    pv,
                    v_off,
                    po,
                    o_off,
                    plse,
                    lse_off,
                    None,
                    false,
                    Some(Box::new(move || {
                        drop(res_q);
                        drop(res_k);
                        drop(res_v);
                        drop(res_o);
                        drop(res_lse);
                    })),
                )
            },
            Err(e) => Err(e),
        }
    };

    match exec_result {
        Ok(()) => {
            if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            record_metal_attn_f16_fwd();
            Ok((o_out, lse_out))
        }
        Err(_) => Err(Box::new((q_c, k_c, v_c))),
    }
}

pub(crate) type AttnF16BwdFallback = Box<(
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
)>;

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_wgpu_metal_causal_attn_bwd_f16(
    q: CubeTensor,
    k: CubeTensor,
    v: CubeTensor,
    o: CubeTensor,
    lse: CubeTensor,
    grad_o: CubeTensor,
    n_heads: usize,
) -> Result<(CubeTensor, CubeTensor, CubeTensor), AttnF16BwdFallback> {
    let q_shape = q.shape();
    if q_shape.num_dims() != 3
        || k.shape() != q_shape
        || v.shape() != q_shape
        || o.shape() != q_shape
        || grad_o.shape() != q_shape
    {
        return Err(Box::new((q, k, v, o, lse, grad_o)));
    }
    let b = q_shape[0];
    let t = q_shape[1];
    let d = q_shape[2];
    if b == 0
        || t == 0
        || n_heads == 0
        || !d.is_multiple_of(n_heads)
        || lse.shape() != Shape::new([b, n_heads, t])
    {
        return Err(Box::new((q, k, v, o, lse, grad_o)));
    }
    let dh = d / n_heads;
    if !matches!(dh, 16 | 32 | 64) {
        return Err(Box::new((q, k, v, o, lse, grad_o)));
    }
    if q.dtype != DType::F16
        || k.dtype != DType::F16
        || v.dtype != DType::F16
        || o.dtype != DType::F16
        || lse.dtype != DType::F32
        || grad_o.dtype != DType::F16
    {
        return Err(Box::new((q, k, v, o, lse, grad_o)));
    }
    if q.device != k.device
        || q.device != v.device
        || q.device != o.device
        || q.device != lse.device
        || q.device != grad_o.device
        || q.client.is_capturing()
    {
        return Err(Box::new((q, k, v, o, lse, grad_o)));
    }
    let Some(interop) = lookup_wgpu_interop(&q.device) else {
        return Err(Box::new((q, k, v, o, lse, grad_o)));
    };

    let q_c = ensure_contiguous_tracked(q);
    let k_c = ensure_contiguous_tracked(k);
    let v_c = ensure_contiguous_tracked(v);
    let o_c = ensure_contiguous_tracked(o);
    let lse_c = ensure_contiguous_tracked(lse);
    let do_c = ensure_contiguous_tracked(grad_o);

    let client = q_c.client.clone();
    let device = q_c.device.clone();
    let out_shape = Shape::new([b, t, d]);
    let bytes_u = out_shape.num_elements() * DType::F16.size();
    let dq_handle = client.empty(bytes_u);
    let dk_handle = client.empty(bytes_u);
    let dv_handle = client.empty(bytes_u);
    let dq_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        out_shape.clone(),
        dq_handle.clone(),
        DType::F16,
    );
    let dk_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        out_shape.clone(),
        dk_handle.clone(),
        DType::F16,
    );
    let dv_out = CubeTensor::new_contiguous(
        client.clone(),
        device,
        out_shape,
        dv_handle.clone(),
        DType::F16,
    );

    let res_q = match client.get_resource::<WgpuServer<AutoCompiler>>(q_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c))),
    };
    let res_k = match client.get_resource::<WgpuServer<AutoCompiler>>(k_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c))),
    };
    let res_v = match client.get_resource::<WgpuServer<AutoCompiler>>(v_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c))),
    };
    let res_o = match client.get_resource::<WgpuServer<AutoCompiler>>(o_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c))),
    };
    let res_lse = match client.get_resource::<WgpuServer<AutoCompiler>>(lse_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c))),
    };
    let res_do = match client.get_resource::<WgpuServer<AutoCompiler>>(do_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c))),
    };
    let res_dq = match client.get_resource::<WgpuServer<AutoCompiler>>(dq_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c))),
    };
    let res_dk = match client.get_resource::<WgpuServer<AutoCompiler>>(dk_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c))),
    };
    let res_dv = match client.get_resource::<WgpuServer<AutoCompiler>>(dv_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c))),
    };

    let qkvo_bytes = (b as u64)
        .saturating_mul(t as u64)
        .saturating_mul(d as u64)
        .saturating_mul(2);
    let lse_bytes = (b as u64)
        .saturating_mul(n_heads as u64)
        .saturating_mul(t as u64)
        .saturating_mul(4);
    if res_q.resource().size < qkvo_bytes
        || res_k.resource().size < qkvo_bytes
        || res_v.resource().size < qkvo_bytes
        || res_o.resource().size < qkvo_bytes
        || res_do.resource().size < qkvo_bytes
        || res_lse.resource().size < lse_bytes
        || res_dq.resource().size < qkvo_bytes
        || res_dk.resource().size < qkvo_bytes
        || res_dv.resource().size < qkvo_bytes
    {
        return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c)));
    }
    let q_off = res_q.resource().offset;
    let k_off = res_k.resource().offset;
    let v_off = res_v.resource().offset;
    let o_off = res_o.resource().offset;
    let do_off = res_do.resource().offset;
    let lse_off = res_lse.resource().offset;
    let dq_off = res_dq.resource().offset;
    let dk_off = res_dk.resource().offset;
    let dv_off = res_dv.resource().offset;
    if (q_off & 7) != 0
        || (k_off & 7) != 0
        || (v_off & 7) != 0
        || (o_off & 7) != 0
        || (do_off & 7) != 0
        || (lse_off & 3) != 0
        || (dq_off & 7) != 0
        || (dk_off & 7) != 0
        || (dv_off & 7) != 0
    {
        return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c)));
    }
    if client.flush().is_err() {
        return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c)));
    }

    let pq = raw_mtl_ptr(&res_q.resource().buffer);
    let pk = raw_mtl_ptr(&res_k.resource().buffer);
    let pv = raw_mtl_ptr(&res_v.resource().buffer);
    let po = raw_mtl_ptr(&res_o.resource().buffer);
    let pdo = raw_mtl_ptr(&res_do.resource().buffer);
    let plse = raw_mtl_ptr(&res_lse.resource().buffer);
    let pdq = raw_mtl_ptr(&res_dq.resource().buffer);
    let pdk = raw_mtl_ptr(&res_dk.resource().buffer);
    let pdv = raw_mtl_ptr(&res_dv.resource().buffer);
    let (
        Some(pq),
        Some(pk),
        Some(pv),
        Some(po),
        Some(pdo),
        Some(plse),
        Some(pdq),
        Some(pdk),
        Some(pdv),
    ) = (pq, pk, pv, po, pdo, plse, pdq, pdk, pdv)
    else {
        return Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c)));
    };

    let scale = 1.0_f32 / (dh as f32).sqrt();
    let exec_result = {
        let mut ctx = interop.ctx.lock().unwrap();
        match ensure_out_slices_init(
            &interop,
            &mut ctx,
            &[
                (&res_dq.resource().buffer, pdq, dq_off, qkvo_bytes),
                (&res_dk.resource().buffer, pdk, dk_off, qkvo_bytes),
                (&res_dv.resource().buffer, pdv, dv_off, qkvo_bytes),
            ],
            "bellows_metal_init_attn_f16_bwd",
        ) {
            Ok(()) => unsafe {
                ctx.exec_causal_attn_bwd_f16_raw(
                    b,
                    t,
                    n_heads,
                    dh,
                    scale,
                    false,
                    pq,
                    q_off,
                    pk,
                    k_off,
                    pv,
                    v_off,
                    po,
                    o_off,
                    pdo,
                    do_off,
                    plse,
                    lse_off,
                    pdq,
                    dq_off,
                    pdk,
                    dk_off,
                    pdv,
                    dv_off,
                    None,
                    None,
                    None,
                    false,
                    Some(Box::new(move || {
                        drop(res_q);
                        drop(res_k);
                        drop(res_v);
                        drop(res_o);
                        drop(res_do);
                        drop(res_lse);
                        drop(res_dq);
                        drop(res_dk);
                        drop(res_dv);
                    })),
                )
            },
            Err(e) => Err(e),
        }
    };

    match exec_result {
        Ok(()) => {
            if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            record_metal_attn_f16_bwd();
            Ok((dq_out, dk_out, dv_out))
        }
        Err(_) => Err(Box::new((q_c, k_c, v_c, o_c, lse_c, do_c))),
    }
}

pub(crate) fn try_wgpu_metal_amp_linear_fwd(
    x: CubeTensor,
    weight: CubeTensor,
    bias: Option<CubeTensor>,
    out_f16: bool,
) -> Result<(CubeTensor, CubeTensor), LnFwdFallback> {
    let x_shape = x.shape();
    let w_shape = weight.shape();
    let rank = x_shape.num_dims();
    if rank < 2 || w_shape.num_dims() != 2 || x_shape[rank - 1] != w_shape[0] {
        return Err(Box::new((x, weight, bias)));
    }
    let d_in = w_shape[0];
    let d_out = w_shape[1];
    let m = x_shape.num_elements().checked_div(d_in).unwrap_or(0);
    if m == 0 || d_in == 0 || d_out == 0 || (d_in & 1) != 0 || (d_out & 1) != 0 {
        return Err(Box::new((x, weight, bias)));
    }
    let x_is_f16 = match x.dtype {
        DType::F16 => true,
        DType::F32 => false,
        _ => return Err(Box::new((x, weight, bias))),
    };
    if weight.dtype != DType::F32 || x.device != weight.device || x.client.is_capturing() {
        return Err(Box::new((x, weight, bias)));
    }
    if let Some(ref b) = bias
        && (b.shape().num_dims() != 1
            || b.shape()[0] != d_out
            || b.dtype != DType::F32
            || b.device != x.device)
    {
        return Err(Box::new((x, weight, bias)));
    }
    let Some(interop) = lookup_wgpu_interop(&x.device) else {
        return Err(Box::new((x, weight, bias)));
    };

    let x_c = ensure_contiguous_tracked(x);
    let w_c = ensure_contiguous_tracked(weight);
    let b_c = bias.map(ensure_contiguous_tracked);

    let client = x_c.client.clone();
    let device = x_c.device.clone();
    let mut y_shape = x_shape.clone();
    y_shape[rank - 1] = d_out;
    let y_dtype = if out_f16 { DType::F16 } else { DType::F32 };
    let store_t = amp_linear_store_w_transposed(d_in, d_out);
    let wf16_shape = if store_t {
        Shape::new([d_out, d_in])
    } else {
        Shape::new([d_in, d_out])
    };

    let y_handle = client.empty(y_shape.num_elements() * y_dtype.size());
    let wf16_handle = client.empty(d_in * d_out * DType::F16.size());
    let y_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        y_shape,
        y_handle.clone(),
        y_dtype,
    );
    let wf16_out = CubeTensor::new_contiguous(
        client.clone(),
        device,
        wf16_shape,
        wf16_handle.clone(),
        DType::F16,
    );

    let res_x = match client.get_resource::<WgpuServer<AutoCompiler>>(x_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, b_c))),
    };
    let res_w = match client.get_resource::<WgpuServer<AutoCompiler>>(w_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, b_c))),
    };
    let res_b = match b_c.as_ref() {
        Some(bt) => match client.get_resource::<WgpuServer<AutoCompiler>>(bt.handle.clone()) {
            Ok(r) => Some(r),
            Err(_) => return Err(Box::new((x_c, w_c, b_c))),
        },
        None => None,
    };
    let res_wf16 = match client.get_resource::<WgpuServer<AutoCompiler>>(wf16_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, b_c))),
    };
    let res_y = match client.get_resource::<WgpuServer<AutoCompiler>>(y_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, b_c))),
    };

    let x_bytes = (m as u64)
        .saturating_mul(d_in as u64)
        .saturating_mul(if x_is_f16 { 2 } else { 4 });
    let w_f32_bytes = (d_in as u64).saturating_mul(d_out as u64).saturating_mul(4);
    let w_f16_bytes = (d_in as u64).saturating_mul(d_out as u64).saturating_mul(2);
    let y_bytes = (m as u64)
        .saturating_mul(d_out as u64)
        .saturating_mul(y_dtype.size() as u64);
    let b_bytes = (d_out as u64).saturating_mul(4);
    if res_x.resource().size < x_bytes
        || res_w.resource().size < w_f32_bytes
        || res_b.as_ref().is_some_and(|r| r.resource().size < b_bytes)
        || res_wf16.resource().size < w_f16_bytes
        || res_y.resource().size < y_bytes
    {
        return Err(Box::new((x_c, w_c, b_c)));
    }

    let x_off = res_x.resource().offset;
    let w_off = res_w.resource().offset;
    let b_off = res_b.as_ref().map(|r| r.resource().offset).unwrap_or(0);
    let wf16_off = res_wf16.resource().offset;
    let y_off = res_y.resource().offset;
    if (x_off & 3) != 0
        || (w_off & 3) != 0
        || (res_b.is_some() && (b_off & 3) != 0)
        || (wf16_off & 3) != 0
        || (y_off & 3) != 0
    {
        return Err(Box::new((x_c, w_c, b_c)));
    }
    if client.flush().is_err() {
        return Err(Box::new((x_c, w_c, b_c)));
    }

    let px = raw_mtl_ptr(&res_x.resource().buffer);
    let pw = raw_mtl_ptr(&res_w.resource().buffer);
    let pb = res_b
        .as_ref()
        .and_then(|r| raw_mtl_ptr(&r.resource().buffer));
    let pwf16 = raw_mtl_ptr(&res_wf16.resource().buffer);
    let py = raw_mtl_ptr(&res_y.resource().buffer);
    let (Some(px), Some(pw), Some(pwf16), Some(py)) = (px, pw, pwf16, py) else {
        return Err(Box::new((x_c, w_c, b_c)));
    };
    if res_b.is_some() && pb.is_none() {
        return Err(Box::new((x_c, w_c, b_c)));
    }

    let exec_result = {
        let mut ctx = interop.ctx.lock().unwrap();
        match ensure_out_slices_init(
            &interop,
            &mut ctx,
            &[
                (&res_wf16.resource().buffer, pwf16, wf16_off, w_f16_bytes),
                (&res_y.resource().buffer, py, y_off, y_bytes),
            ],
            "bellows_metal_init_amp_linear_fwd",
        ) {
            Ok(()) => unsafe {
                ctx.exec_amp_linear_fwd_raw(
                    m,
                    d_in,
                    d_out,
                    x_is_f16,
                    out_f16,
                    store_t,
                    px,
                    x_off,
                    pw,
                    w_off,
                    pb.map(|p| (p, b_off)),
                    Some((pwf16, wf16_off)),
                    py,
                    y_off,
                    false,
                    Some(Box::new(move || {
                        drop(res_x);
                        drop(res_w);
                        drop(res_b);
                        drop(res_wf16);
                        drop(res_y);
                    })),
                )
            },
            Err(e) => Err(e),
        }
    };

    match exec_result {
        Ok(()) => {
            if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            record_amp_linear_fwd();
            Ok((y_out, wf16_out))
        }
        Err(_) => Err(Box::new((x_c, w_c, b_c))),
    }
}

pub(crate) type AmpLinearBwdFallback = Box<(Option<CubeTensor>, Option<CubeTensor>, CubeTensor)>;

pub(crate) struct AmpLinearBwdOut {
    pub dx: Option<CubeTensor>,
    pub dw: Option<CubeTensor>,
    pub db: Option<CubeTensor>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_wgpu_metal_amp_linear_bwd(
    x: Option<CubeTensor>,
    w_f16: Option<CubeTensor>,
    grad_y: CubeTensor,
    d_in: usize,
    d_out: usize,
    dx_is_f16: bool,
    want_dx: bool,
    want_dw: bool,
    want_db: bool,
) -> Result<AmpLinearBwdOut, AmpLinearBwdFallback> {
    let g_shape = grad_y.shape();
    let rank = g_shape.num_dims();
    if rank < 2 || g_shape[rank - 1] != d_out {
        return Err(Box::new((x, w_f16, grad_y)));
    }
    let m = g_shape.num_elements().checked_div(d_out).unwrap_or(0);
    if m == 0 || d_in == 0 || d_out == 0 || (d_in & 1) != 0 || (d_out & 1) != 0 {
        return Err(Box::new((x, w_f16, grad_y)));
    }
    let g_is_f16 = match grad_y.dtype {
        DType::F16 => true,
        DType::F32 => false,
        _ => return Err(Box::new((x, w_f16, grad_y))),
    };
    let x_is_f16 = match x.as_ref() {
        Some(xt) => match xt.dtype {
            DType::F16 => true,
            DType::F32 => false,
            _ => return Err(Box::new((x, w_f16, grad_y))),
        },
        None => dx_is_f16,
    };
    if want_dx && w_f16.is_none() || want_dw && x.is_none() || grad_y.client.is_capturing() {
        return Err(Box::new((x, w_f16, grad_y)));
    }
    if let Some(ref xt) = x
        && (xt.device != grad_y.device || xt.shape().num_elements() != m * d_in)
    {
        return Err(Box::new((x, w_f16, grad_y)));
    }
    let store_t = amp_linear_store_w_transposed(d_in, d_out);
    let expected_w_shape = if store_t {
        Shape::new([d_out, d_in])
    } else {
        Shape::new([d_in, d_out])
    };
    if let Some(ref wt) = w_f16
        && (wt.device != grad_y.device || wt.dtype != DType::F16 || wt.shape() != expected_w_shape)
    {
        return Err(Box::new((x, w_f16, grad_y)));
    }
    let Some(interop) = lookup_wgpu_interop(&grad_y.device) else {
        return Err(Box::new((x, w_f16, grad_y)));
    };

    let x_c = x.map(ensure_contiguous_tracked);
    let w_c = w_f16.map(ensure_contiguous_tracked);
    let g_c = ensure_contiguous_tracked(grad_y);

    let client = g_c.client.clone();
    let device = g_c.device.clone();
    let mut dx_shape = g_shape.clone();
    dx_shape[rank - 1] = d_in;
    let dx_dtype = if dx_is_f16 { DType::F16 } else { DType::F32 };

    let dx_handle = want_dx.then(|| client.empty(dx_shape.num_elements() * dx_dtype.size()));
    let dw_handle = want_dw.then(|| client.empty(d_in * d_out * DType::F32.size()));
    let db_handle = want_db.then(|| client.empty(d_out * DType::F32.size()));

    let dx_out = dx_handle.as_ref().map(|h| {
        CubeTensor::new_contiguous(
            client.clone(),
            device.clone(),
            dx_shape,
            h.clone(),
            dx_dtype,
        )
    });
    let dw_out = dw_handle.as_ref().map(|h| {
        CubeTensor::new_contiguous(
            client.clone(),
            device.clone(),
            Shape::new([d_in, d_out]),
            h.clone(),
            DType::F32,
        )
    });
    let db_out = db_handle.as_ref().map(|h| {
        CubeTensor::new_contiguous(
            client.clone(),
            device,
            Shape::new([d_out]),
            h.clone(),
            DType::F32,
        )
    });

    let res_x = match x_c.as_ref() {
        Some(xt) => match client.get_resource::<WgpuServer<AutoCompiler>>(xt.handle.clone()) {
            Ok(r) => Some(r),
            Err(_) => return Err(Box::new((x_c, w_c, g_c))),
        },
        None => None,
    };
    let res_w = match w_c.as_ref() {
        Some(wt) => match client.get_resource::<WgpuServer<AutoCompiler>>(wt.handle.clone()) {
            Ok(r) => Some(r),
            Err(_) => return Err(Box::new((x_c, w_c, g_c))),
        },
        None => None,
    };
    let res_g = match client.get_resource::<WgpuServer<AutoCompiler>>(g_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, g_c))),
    };
    let res_dx = match dx_handle {
        Some(h) => match client.get_resource::<WgpuServer<AutoCompiler>>(h) {
            Ok(r) => Some(r),
            Err(_) => return Err(Box::new((x_c, w_c, g_c))),
        },
        None => None,
    };
    let res_dw = match dw_handle {
        Some(h) => match client.get_resource::<WgpuServer<AutoCompiler>>(h) {
            Ok(r) => Some(r),
            Err(_) => return Err(Box::new((x_c, w_c, g_c))),
        },
        None => None,
    };
    let res_db = match db_handle {
        Some(h) => match client.get_resource::<WgpuServer<AutoCompiler>>(h) {
            Ok(r) => Some(r),
            Err(_) => return Err(Box::new((x_c, w_c, g_c))),
        },
        None => None,
    };

    let x_bytes = (m as u64)
        .saturating_mul(d_in as u64)
        .saturating_mul(if x_is_f16 { 2 } else { 4 });
    let wf16_bytes = (d_in as u64).saturating_mul(d_out as u64).saturating_mul(2);
    let g_bytes = (m as u64)
        .saturating_mul(d_out as u64)
        .saturating_mul(if g_is_f16 { 2 } else { 4 });
    let dx_bytes = (m as u64)
        .saturating_mul(d_in as u64)
        .saturating_mul(dx_dtype.size() as u64);
    let dw_bytes = (d_in as u64).saturating_mul(d_out as u64).saturating_mul(4);
    let db_bytes = (d_out as u64).saturating_mul(4);

    if res_x.as_ref().is_some_and(|r| r.resource().size < x_bytes)
        || res_w
            .as_ref()
            .is_some_and(|r| r.resource().size < wf16_bytes)
        || res_g.resource().size < g_bytes
        || res_dx
            .as_ref()
            .is_some_and(|r| r.resource().size < dx_bytes)
        || res_dw
            .as_ref()
            .is_some_and(|r| r.resource().size < dw_bytes)
        || res_db
            .as_ref()
            .is_some_and(|r| r.resource().size < db_bytes)
    {
        return Err(Box::new((x_c, w_c, g_c)));
    }

    let x_off = res_x.as_ref().map(|r| r.resource().offset).unwrap_or(0);
    let w_off = res_w.as_ref().map(|r| r.resource().offset).unwrap_or(0);
    let g_off = res_g.resource().offset;
    let dx_off = res_dx.as_ref().map(|r| r.resource().offset).unwrap_or(0);
    let dw_off = res_dw.as_ref().map(|r| r.resource().offset).unwrap_or(0);
    let db_off = res_db.as_ref().map(|r| r.resource().offset).unwrap_or(0);
    if (g_off & 3) != 0
        || (res_x.is_some() && (x_off & 3) != 0)
        || (res_w.is_some() && (w_off & 3) != 0)
        || (res_dx.is_some() && (dx_off & 3) != 0)
        || (res_dw.is_some() && (dw_off & 3) != 0)
        || (res_db.is_some() && (db_off & 3) != 0)
    {
        return Err(Box::new((x_c, w_c, g_c)));
    }
    if client.flush().is_err() {
        return Err(Box::new((x_c, w_c, g_c)));
    }

    let px = res_x
        .as_ref()
        .and_then(|r| raw_mtl_ptr(&r.resource().buffer));
    let pw = res_w
        .as_ref()
        .and_then(|r| raw_mtl_ptr(&r.resource().buffer));
    let pg = raw_mtl_ptr(&res_g.resource().buffer);
    let pdx = res_dx
        .as_ref()
        .and_then(|r| raw_mtl_ptr(&r.resource().buffer));
    let pdw = res_dw
        .as_ref()
        .and_then(|r| raw_mtl_ptr(&r.resource().buffer));
    let pdb = res_db
        .as_ref()
        .and_then(|r| raw_mtl_ptr(&r.resource().buffer));
    let Some(pg) = pg else {
        return Err(Box::new((x_c, w_c, g_c)));
    };
    if (res_x.is_some() && px.is_none())
        || (res_w.is_some() && pw.is_none())
        || (res_dx.is_some() && pdx.is_none())
        || (res_dw.is_some() && pdw.is_none())
        || (res_db.is_some() && pdb.is_none())
    {
        return Err(Box::new((x_c, w_c, g_c)));
    }

    let exec_result = {
        let mut ctx = interop.ctx.lock().unwrap();
        let mut out_slices = Vec::with_capacity(3);
        if let (Some(r), Some(p)) = (res_dx.as_ref(), pdx) {
            out_slices.push((&r.resource().buffer, p, dx_off, dx_bytes));
        }
        if let (Some(r), Some(p)) = (res_dw.as_ref(), pdw) {
            out_slices.push((&r.resource().buffer, p, dw_off, dw_bytes));
        }
        if let (Some(r), Some(p)) = (res_db.as_ref(), pdb) {
            out_slices.push((&r.resource().buffer, p, db_off, db_bytes));
        }
        match ensure_out_slices_init(
            &interop,
            &mut ctx,
            &out_slices,
            "bellows_metal_init_amp_linear_bwd",
        ) {
            Ok(()) => unsafe {
                ctx.exec_amp_linear_bwd_raw(
                    m,
                    d_in,
                    d_out,
                    x_is_f16,
                    g_is_f16,
                    dx_is_f16,
                    store_t,
                    px.map(|p| (p, x_off)),
                    pw.map(|p| (p, w_off)),
                    pg,
                    g_off,
                    pdx.map(|p| (p, dx_off)),
                    pdw.map(|p| (p, dw_off)),
                    pdb.map(|p| (p, db_off)),
                    false,
                    Some(Box::new(move || {
                        drop(res_x);
                        drop(res_w);
                        drop(res_g);
                        drop(res_dx);
                        drop(res_dw);
                        drop(res_db);
                    })),
                )
            },
            Err(e) => Err(e),
        }
    };

    match exec_result {
        Ok(()) => {
            if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            record_amp_linear_bwd();
            Ok(AmpLinearBwdOut {
                dx: dx_out,
                dw: dw_out,
                db: db_out,
            })
        }
        Err(_) => Err(Box::new((x_c, w_c, g_c))),
    }
}

pub(crate) type AmpQkvFwdFallback = Box<(
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
    Option<[CubeTensor; 3]>,
)>;

pub(crate) type AmpQkvFwdOut = (
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
);

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_wgpu_metal_amp_qkv_attn_fwd(
    x: CubeTensor,
    wq: CubeTensor,
    wk: CubeTensor,
    wv: CubeTensor,
    biases: Option<[CubeTensor; 3]>,
    n_heads: usize,
) -> Result<AmpQkvFwdOut, AmpQkvFwdFallback> {
    let x_shape = x.shape();
    if x_shape.num_dims() != 3 {
        return Err(Box::new((x, wq, wk, wv, biases)));
    }
    let b = x_shape[0];
    let t = x_shape[1];
    let d = x_shape[2];
    if b == 0 || t == 0 || d == 0 || (d & 1) != 0 || n_heads == 0 || !d.is_multiple_of(n_heads) {
        return Err(Box::new((x, wq, wk, wv, biases)));
    }
    let dh = d / n_heads;
    if !matches!(dh, 16 | 32 | 64) {
        return Err(Box::new((x, wq, wk, wv, biases)));
    }
    let dd = Shape::new([d, d]);
    if x.dtype != DType::F16
        || wq.dtype != DType::F32
        || wk.dtype != DType::F32
        || wv.dtype != DType::F32
        || wq.shape() != dd
        || wk.shape() != dd
        || wv.shape() != dd
        || x.device != wq.device
        || x.device != wk.device
        || x.device != wv.device
        || x.client.is_capturing()
    {
        return Err(Box::new((x, wq, wk, wv, biases)));
    }
    if let Some(ref bs) = biases {
        for bi in bs {
            if bi.dtype != DType::F32 || bi.shape() != Shape::new([d]) || bi.device != x.device {
                return Err(Box::new((x, wq, wk, wv, biases)));
            }
        }
    }
    let Some(interop) = lookup_wgpu_interop(&x.device) else {
        return Err(Box::new((x, wq, wk, wv, biases)));
    };

    let x_c = ensure_contiguous_tracked(x);
    let wq_c = ensure_contiguous_tracked(wq);
    let wk_c = ensure_contiguous_tracked(wk);
    let wv_c = ensure_contiguous_tracked(wv);
    let bs_c = biases.map(|[bq, bk, bv]| {
        [
            ensure_contiguous_tracked(bq),
            ensure_contiguous_tracked(bk),
            ensure_contiguous_tracked(bv),
        ]
    });

    let m = b * t;
    let client = x_c.client.clone();
    let device = x_c.device.clone();
    let act_shape = Shape::new([b, t, d]);
    let lse_shape = Shape::new([b, n_heads, t]);
    let wqkv_shape = Shape::new([3 * d, d]);

    let wqkv_h = client.empty(3 * d * d * DType::F16.size());
    let q_h = client.empty(m * d * DType::F16.size());
    let k_h = client.empty(m * d * DType::F16.size());
    let v_h = client.empty(m * d * DType::F16.size());
    let o_h = client.empty(m * d * DType::F16.size());
    let o_f32_h = client.empty(m * d * DType::F32.size());
    let lse_h = client.empty(b * n_heads * t * DType::F32.size());

    let wqkv_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        wqkv_shape,
        wqkv_h.clone(),
        DType::F16,
    );
    let q_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        act_shape.clone(),
        q_h.clone(),
        DType::F16,
    );
    let k_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        act_shape.clone(),
        k_h.clone(),
        DType::F16,
    );
    let v_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        act_shape.clone(),
        v_h.clone(),
        DType::F16,
    );
    let o_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        act_shape.clone(),
        o_h.clone(),
        DType::F16,
    );
    let o_f32_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        act_shape,
        o_f32_h.clone(),
        DType::F32,
    );
    let lse_out =
        CubeTensor::new_contiguous(client.clone(), device, lse_shape, lse_h.clone(), DType::F32);

    let res_x = match client.get_resource::<WgpuServer<AutoCompiler>>(x_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, wq_c, wk_c, wv_c, bs_c))),
    };
    let res_wq = match client.get_resource::<WgpuServer<AutoCompiler>>(wq_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, wq_c, wk_c, wv_c, bs_c))),
    };
    let res_wk = match client.get_resource::<WgpuServer<AutoCompiler>>(wk_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, wq_c, wk_c, wv_c, bs_c))),
    };
    let res_wv = match client.get_resource::<WgpuServer<AutoCompiler>>(wv_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, wq_c, wk_c, wv_c, bs_c))),
    };
    let res_bs = match bs_c.as_ref() {
        Some([bq, bk, bv]) => {
            let rq = client.get_resource::<WgpuServer<AutoCompiler>>(bq.handle.clone());
            let rk = client.get_resource::<WgpuServer<AutoCompiler>>(bk.handle.clone());
            let rv = client.get_resource::<WgpuServer<AutoCompiler>>(bv.handle.clone());
            match (rq, rk, rv) {
                (Ok(rq), Ok(rk), Ok(rv)) => Some([rq, rk, rv]),
                _ => return Err(Box::new((x_c, wq_c, wk_c, wv_c, bs_c))),
            }
        }
        None => None,
    };
    let res_wqkv = match client.get_resource::<WgpuServer<AutoCompiler>>(wqkv_h) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, wq_c, wk_c, wv_c, bs_c))),
    };
    let res_q = match client.get_resource::<WgpuServer<AutoCompiler>>(q_h) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, wq_c, wk_c, wv_c, bs_c))),
    };
    let res_k = match client.get_resource::<WgpuServer<AutoCompiler>>(k_h) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, wq_c, wk_c, wv_c, bs_c))),
    };
    let res_v = match client.get_resource::<WgpuServer<AutoCompiler>>(v_h) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, wq_c, wk_c, wv_c, bs_c))),
    };
    let res_o = match client.get_resource::<WgpuServer<AutoCompiler>>(o_h) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, wq_c, wk_c, wv_c, bs_c))),
    };
    let res_o_f32 = match client.get_resource::<WgpuServer<AutoCompiler>>(o_f32_h) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, wq_c, wk_c, wv_c, bs_c))),
    };
    let res_lse = match client.get_resource::<WgpuServer<AutoCompiler>>(lse_h) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, wq_c, wk_c, wv_c, bs_c))),
    };

    let act_bytes = (m as u64).saturating_mul(d as u64).saturating_mul(2);
    let o_f32_bytes = (m as u64).saturating_mul(d as u64).saturating_mul(4);
    let w_bytes = (d as u64).saturating_mul(d as u64).saturating_mul(4);
    let wqkv_bytes = (d as u64).saturating_mul(d as u64).saturating_mul(6);
    let lse_bytes = (b as u64)
        .saturating_mul(n_heads as u64)
        .saturating_mul(t as u64)
        .saturating_mul(4);
    let b_bytes = (d as u64).saturating_mul(4);

    if res_x.resource().size < act_bytes
        || res_wq.resource().size < w_bytes
        || res_wk.resource().size < w_bytes
        || res_wv.resource().size < w_bytes
        || res_wqkv.resource().size < wqkv_bytes
        || res_q.resource().size < act_bytes
        || res_k.resource().size < act_bytes
        || res_v.resource().size < act_bytes
        || res_o.resource().size < act_bytes
        || res_o_f32.resource().size < o_f32_bytes
        || res_lse.resource().size < lse_bytes
        || res_bs
            .as_ref()
            .is_some_and(|arr| arr.iter().any(|r| r.resource().size < b_bytes))
    {
        return Err(Box::new((x_c, wq_c, wk_c, wv_c, bs_c)));
    }

    let x_off = res_x.resource().offset;
    let wq_off = res_wq.resource().offset;
    let wk_off = res_wk.resource().offset;
    let wv_off = res_wv.resource().offset;
    let wqkv_off = res_wqkv.resource().offset;
    let q_off = res_q.resource().offset;
    let k_off = res_k.resource().offset;
    let v_off = res_v.resource().offset;
    let o_off = res_o.resource().offset;
    let o_f32_off = res_o_f32.resource().offset;
    let lse_off = res_lse.resource().offset;
    if (x_off & 3) != 0
        || (wq_off & 3) != 0
        || (wk_off & 3) != 0
        || (wv_off & 3) != 0
        || (wqkv_off & 3) != 0
        || (q_off & 7) != 0
        || (k_off & 7) != 0
        || (v_off & 7) != 0
        || (o_off & 7) != 0
        || (o_f32_off & 15) != 0
        || (lse_off & 3) != 0
        || res_bs
            .as_ref()
            .is_some_and(|arr| arr.iter().any(|r| (r.resource().offset & 3) != 0))
    {
        return Err(Box::new((x_c, wq_c, wk_c, wv_c, bs_c)));
    }
    if client.flush().is_err() {
        return Err(Box::new((x_c, wq_c, wk_c, wv_c, bs_c)));
    }

    let px = raw_mtl_ptr(&res_x.resource().buffer);
    let pwq = raw_mtl_ptr(&res_wq.resource().buffer);
    let pwk = raw_mtl_ptr(&res_wk.resource().buffer);
    let pwv = raw_mtl_ptr(&res_wv.resource().buffer);
    let pbs = res_bs.as_ref().and_then(|arr| {
        Some([
            (
                raw_mtl_ptr(&arr[0].resource().buffer)?,
                arr[0].resource().offset,
            ),
            (
                raw_mtl_ptr(&arr[1].resource().buffer)?,
                arr[1].resource().offset,
            ),
            (
                raw_mtl_ptr(&arr[2].resource().buffer)?,
                arr[2].resource().offset,
            ),
        ])
    });
    let pwqkv = raw_mtl_ptr(&res_wqkv.resource().buffer);
    let pq = raw_mtl_ptr(&res_q.resource().buffer);
    let pk = raw_mtl_ptr(&res_k.resource().buffer);
    let pv = raw_mtl_ptr(&res_v.resource().buffer);
    let po = raw_mtl_ptr(&res_o.resource().buffer);
    let po_f32 = raw_mtl_ptr(&res_o_f32.resource().buffer);
    let plse = raw_mtl_ptr(&res_lse.resource().buffer);

    let (
        Some(px),
        Some(pwq),
        Some(pwk),
        Some(pwv),
        Some(pwqkv),
        Some(pq),
        Some(pk),
        Some(pv),
        Some(po),
        Some(po_f32),
        Some(plse),
    ) = (px, pwq, pwk, pwv, pwqkv, pq, pk, pv, po, po_f32, plse)
    else {
        return Err(Box::new((x_c, wq_c, wk_c, wv_c, bs_c)));
    };
    if res_bs.is_some() && pbs.is_none() {
        return Err(Box::new((x_c, wq_c, wk_c, wv_c, bs_c)));
    }

    let scale = 1.0_f32 / (dh as f32).sqrt();
    let exec_result = {
        let mut ctx = interop.ctx.lock().unwrap();
        let init_res = ensure_out_slices_init(
            &interop,
            &mut ctx,
            &[
                (&res_wqkv.resource().buffer, pwqkv, wqkv_off, wqkv_bytes),
                (&res_q.resource().buffer, pq, q_off, act_bytes),
                (&res_k.resource().buffer, pk, k_off, act_bytes),
                (&res_v.resource().buffer, pv, v_off, act_bytes),
                (&res_o.resource().buffer, po, o_off, act_bytes),
                (&res_o_f32.resource().buffer, po_f32, o_f32_off, o_f32_bytes),
                (&res_lse.resource().buffer, plse, lse_off, lse_bytes),
            ],
            "bellows_metal_init_amp_qkv_attn_fwd",
        );
        match init_res {
            Ok(()) => {
                let pin = Arc::new((
                    res_x, res_wq, res_wk, res_wv, res_bs, res_wqkv, res_q, res_k, res_v, res_o,
                    res_o_f32, res_lse,
                ));
                let pin1 = Arc::clone(&pin);
                let r1 = unsafe {
                    ctx.exec_amp_qkv_fwd_raw(
                        m,
                        d,
                        px,
                        x_off,
                        pwq,
                        wq_off,
                        pwk,
                        wk_off,
                        pwv,
                        wv_off,
                        pbs,
                        Some((pwqkv, wqkv_off)),
                        pq,
                        q_off,
                        pk,
                        k_off,
                        pv,
                        v_off,
                        false,
                        Some(Box::new(move || drop(pin1))),
                    )
                };
                match r1 {
                    Ok(()) => unsafe {
                        ctx.exec_causal_attn_fwd_f16_raw(
                            b,
                            t,
                            n_heads,
                            dh,
                            scale,
                            pq,
                            q_off,
                            pk,
                            k_off,
                            pv,
                            v_off,
                            po,
                            o_off,
                            plse,
                            lse_off,
                            Some((po_f32, o_f32_off)),
                            false,
                            Some(Box::new(move || drop(pin))),
                        )
                    },
                    Err(e) => Err(e),
                }
            }
            Err(e) => Err(e),
        }
    };

    match exec_result {
        Ok(()) => {
            if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            record_amp_qkv_fwd();
            record_metal_attn_f16_fwd();
            Ok((o_out, o_f32_out, lse_out, q_out, k_out, v_out, wqkv_out))
        }
        Err(_) => Err(Box::new((x_c, wq_c, wk_c, wv_c, bs_c))),
    }
}

pub(crate) type AmpQkvBwdFallback = Box<(
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
)>;

pub(crate) struct AmpQkvBwdOut {
    pub dx: CubeTensor,
    pub dwq: CubeTensor,
    pub dwk: CubeTensor,
    pub dwv: CubeTensor,
    pub db: Option<[CubeTensor; 3]>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_wgpu_metal_amp_qkv_attn_bwd(
    x: CubeTensor,
    wqkv_t: CubeTensor,
    q: CubeTensor,
    k: CubeTensor,
    v: CubeTensor,
    o: CubeTensor,
    lse: CubeTensor,
    grad_o: CubeTensor,
    n_heads: usize,
    want_bias: bool,
) -> Result<AmpQkvBwdOut, AmpQkvBwdFallback> {
    let x_shape = x.shape();
    if x_shape.num_dims() != 3
        || q.shape() != x_shape
        || k.shape() != x_shape
        || v.shape() != x_shape
        || o.shape() != x_shape
        || grad_o.shape() != x_shape
    {
        return Err(Box::new((x, wqkv_t, q, k, v, o, lse, grad_o)));
    }
    let b = x_shape[0];
    let t = x_shape[1];
    let d = x_shape[2];
    if b == 0
        || t == 0
        || d == 0
        || (d & 1) != 0
        || n_heads == 0
        || !d.is_multiple_of(n_heads)
        || wqkv_t.shape() != Shape::new([3 * d, d])
        || lse.shape() != Shape::new([b, n_heads, t])
    {
        return Err(Box::new((x, wqkv_t, q, k, v, o, lse, grad_o)));
    }
    let dh = d / n_heads;
    if !matches!(dh, 16 | 32 | 64) {
        return Err(Box::new((x, wqkv_t, q, k, v, o, lse, grad_o)));
    }
    let o_is_f32 = match o.dtype {
        DType::F32 => true,
        DType::F16 => false,
        _ => return Err(Box::new((x, wqkv_t, q, k, v, o, lse, grad_o))),
    };
    if x.dtype != DType::F16
        || wqkv_t.dtype != DType::F16
        || q.dtype != DType::F16
        || k.dtype != DType::F16
        || v.dtype != DType::F16
        || lse.dtype != DType::F32
        || grad_o.dtype != DType::F16
        || x.device != wqkv_t.device
        || x.device != q.device
        || x.device != k.device
        || x.device != v.device
        || x.device != o.device
        || x.device != lse.device
        || x.device != grad_o.device
        || x.client.is_capturing()
    {
        return Err(Box::new((x, wqkv_t, q, k, v, o, lse, grad_o)));
    }
    let Some(interop) = lookup_wgpu_interop(&x.device) else {
        return Err(Box::new((x, wqkv_t, q, k, v, o, lse, grad_o)));
    };

    let x_c = ensure_contiguous_tracked(x);
    let w_c = ensure_contiguous_tracked(wqkv_t);
    let q_c = ensure_contiguous_tracked(q);
    let k_c = ensure_contiguous_tracked(k);
    let v_c = ensure_contiguous_tracked(v);
    let o_c = ensure_contiguous_tracked(o);
    let lse_c = ensure_contiguous_tracked(lse);
    let do_c = ensure_contiguous_tracked(grad_o);

    let m = b * t;
    let client = x_c.client.clone();
    let device = x_c.device.clone();

    let act_bytes_u = m * d * DType::F16.size();
    let w_bytes_u = d * d * DType::F32.size();
    let b_bytes_u = d * DType::F32.size();

    let dq_h = client.empty(act_bytes_u);
    let dk_h = client.empty(act_bytes_u);
    let dv_h = client.empty(act_bytes_u);
    let dx_h = client.empty(act_bytes_u);
    let dwq_h = client.empty(w_bytes_u);
    let dwk_h = client.empty(w_bytes_u);
    let dwv_h = client.empty(w_bytes_u);
    let db_hs = want_bias.then(|| {
        [
            client.empty(b_bytes_u),
            client.empty(b_bytes_u),
            client.empty(b_bytes_u),
        ]
    });

    let dx_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        x_shape,
        dx_h.clone(),
        DType::F16,
    );
    let dwq_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        Shape::new([d, d]),
        dwq_h.clone(),
        DType::F32,
    );
    let dwk_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        Shape::new([d, d]),
        dwk_h.clone(),
        DType::F32,
    );
    let dwv_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        Shape::new([d, d]),
        dwv_h.clone(),
        DType::F32,
    );
    let db_out = db_hs.as_ref().map(|[hq, hk, hv]| {
        [
            CubeTensor::new_contiguous(
                client.clone(),
                device.clone(),
                Shape::new([d]),
                hq.clone(),
                DType::F32,
            ),
            CubeTensor::new_contiguous(
                client.clone(),
                device.clone(),
                Shape::new([d]),
                hk.clone(),
                DType::F32,
            ),
            CubeTensor::new_contiguous(
                client.clone(),
                device,
                Shape::new([d]),
                hv.clone(),
                DType::F32,
            ),
        ]
    });

    macro_rules! get_res {
        ($h:expr) => {
            match client.get_resource::<WgpuServer<AutoCompiler>>($h) {
                Ok(r) => r,
                Err(_) => return Err(Box::new((x_c, w_c, q_c, k_c, v_c, o_c, lse_c, do_c))),
            }
        };
    }

    let res_x = get_res!(x_c.handle.clone());
    let res_w = get_res!(w_c.handle.clone());
    let res_q = get_res!(q_c.handle.clone());
    let res_k = get_res!(k_c.handle.clone());
    let res_v = get_res!(v_c.handle.clone());
    let res_o = get_res!(o_c.handle.clone());
    let res_lse = get_res!(lse_c.handle.clone());
    let res_do = get_res!(do_c.handle.clone());
    let res_dq = get_res!(dq_h);
    let res_dk = get_res!(dk_h);
    let res_dv = get_res!(dv_h);
    let res_dx = get_res!(dx_h);
    let res_dwq = get_res!(dwq_h);
    let res_dwk = get_res!(dwk_h);
    let res_dwv = get_res!(dwv_h);
    let res_db = match db_hs {
        Some([hq, hk, hv]) => {
            let rq = get_res!(hq);
            let rk = get_res!(hk);
            let rv = get_res!(hv);
            Some([rq, rk, rv])
        }
        None => None,
    };

    let act_bytes = (m as u64).saturating_mul(d as u64).saturating_mul(2);
    let o_bytes = (m as u64)
        .saturating_mul(d as u64)
        .saturating_mul(if o_is_f32 { 4 } else { 2 });
    let wqkv_bytes = (d as u64).saturating_mul(d as u64).saturating_mul(6);
    let dw_bytes = (d as u64).saturating_mul(d as u64).saturating_mul(4);
    let lse_bytes = (b as u64)
        .saturating_mul(n_heads as u64)
        .saturating_mul(t as u64)
        .saturating_mul(4);
    let db_bytes = (d as u64).saturating_mul(4);

    if res_x.resource().size < act_bytes
        || res_w.resource().size < wqkv_bytes
        || res_q.resource().size < act_bytes
        || res_k.resource().size < act_bytes
        || res_v.resource().size < act_bytes
        || res_o.resource().size < o_bytes
        || res_lse.resource().size < lse_bytes
        || res_do.resource().size < act_bytes
        || res_dq.resource().size < act_bytes
        || res_dk.resource().size < act_bytes
        || res_dv.resource().size < act_bytes
        || res_dx.resource().size < act_bytes
        || res_dwq.resource().size < dw_bytes
        || res_dwk.resource().size < dw_bytes
        || res_dwv.resource().size < dw_bytes
        || res_db
            .as_ref()
            .is_some_and(|arr| arr.iter().any(|r| r.resource().size < db_bytes))
    {
        return Err(Box::new((x_c, w_c, q_c, k_c, v_c, o_c, lse_c, do_c)));
    }

    let x_off = res_x.resource().offset;
    let w_off = res_w.resource().offset;
    let q_off = res_q.resource().offset;
    let k_off = res_k.resource().offset;
    let v_off = res_v.resource().offset;
    let o_off = res_o.resource().offset;
    let lse_off = res_lse.resource().offset;
    let do_off = res_do.resource().offset;
    let dq_off = res_dq.resource().offset;
    let dk_off = res_dk.resource().offset;
    let dv_off = res_dv.resource().offset;
    let dx_off = res_dx.resource().offset;
    let dwq_off = res_dwq.resource().offset;
    let dwk_off = res_dwk.resource().offset;
    let dwv_off = res_dwv.resource().offset;
    if (x_off & 3) != 0
        || (w_off & 3) != 0
        || (q_off & 7) != 0
        || (k_off & 7) != 0
        || (v_off & 7) != 0
        || (o_off & (if o_is_f32 { 15 } else { 7 })) != 0
        || (do_off & 7) != 0
        || (lse_off & 3) != 0
        || (dq_off & 7) != 0
        || (dk_off & 7) != 0
        || (dv_off & 7) != 0
        || (dx_off & 3) != 0
        || (dwq_off & 3) != 0
        || (dwk_off & 3) != 0
        || (dwv_off & 3) != 0
        || res_db
            .as_ref()
            .is_some_and(|arr| arr.iter().any(|r| (r.resource().offset & 3) != 0))
    {
        return Err(Box::new((x_c, w_c, q_c, k_c, v_c, o_c, lse_c, do_c)));
    }
    if client.flush().is_err() {
        return Err(Box::new((x_c, w_c, q_c, k_c, v_c, o_c, lse_c, do_c)));
    }

    let px = raw_mtl_ptr(&res_x.resource().buffer);
    let pw = raw_mtl_ptr(&res_w.resource().buffer);
    let pq = raw_mtl_ptr(&res_q.resource().buffer);
    let pk = raw_mtl_ptr(&res_k.resource().buffer);
    let pv = raw_mtl_ptr(&res_v.resource().buffer);
    let po = raw_mtl_ptr(&res_o.resource().buffer);
    let plse = raw_mtl_ptr(&res_lse.resource().buffer);
    let pdo = raw_mtl_ptr(&res_do.resource().buffer);
    let pdq = raw_mtl_ptr(&res_dq.resource().buffer);
    let pdk = raw_mtl_ptr(&res_dk.resource().buffer);
    let pdv = raw_mtl_ptr(&res_dv.resource().buffer);
    let pdx = raw_mtl_ptr(&res_dx.resource().buffer);
    let pdwq = raw_mtl_ptr(&res_dwq.resource().buffer);
    let pdwk = raw_mtl_ptr(&res_dwk.resource().buffer);
    let pdwv = raw_mtl_ptr(&res_dwv.resource().buffer);
    let pdb = res_db.as_ref().and_then(|arr| {
        Some([
            (
                raw_mtl_ptr(&arr[0].resource().buffer)?,
                arr[0].resource().offset,
            ),
            (
                raw_mtl_ptr(&arr[1].resource().buffer)?,
                arr[1].resource().offset,
            ),
            (
                raw_mtl_ptr(&arr[2].resource().buffer)?,
                arr[2].resource().offset,
            ),
        ])
    });

    let (
        Some(px),
        Some(pw),
        Some(pq),
        Some(pk),
        Some(pv),
        Some(po),
        Some(plse),
        Some(pdo),
        Some(pdq),
        Some(pdk),
        Some(pdv),
        Some(pdx),
        Some(pdwq),
        Some(pdwk),
        Some(pdwv),
    ) = (
        px, pw, pq, pk, pv, po, plse, pdo, pdq, pdk, pdv, pdx, pdwq, pdwk, pdwv,
    )
    else {
        return Err(Box::new((x_c, w_c, q_c, k_c, v_c, o_c, lse_c, do_c)));
    };
    if res_db.is_some() && pdb.is_none() {
        return Err(Box::new((x_c, w_c, q_c, k_c, v_c, o_c, lse_c, do_c)));
    }

    let scale = 1.0_f32 / (dh as f32).sqrt();
    let exec_result = {
        let mut ctx = interop.ctx.lock().unwrap();
        let mut out_slices = vec![
            (&res_dx.resource().buffer, pdx, dx_off, act_bytes),
            (&res_dwq.resource().buffer, pdwq, dwq_off, dw_bytes),
            (&res_dwk.resource().buffer, pdwk, dwk_off, dw_bytes),
            (&res_dwv.resource().buffer, pdwv, dwv_off, dw_bytes),
        ];
        if let (Some(arr), Some(ptrs)) = (res_db.as_ref(), pdb) {
            for i in 0..3 {
                out_slices.push((&arr[i].resource().buffer, ptrs[i].0, ptrs[i].1, db_bytes));
            }
        }
        match ensure_out_slices_init(
            &interop,
            &mut ctx,
            &out_slices,
            "bellows_metal_init_amp_qkv_attn_bwd",
        ) {
            Ok(()) => {
                let pin = Arc::new((
                    res_x, res_w, res_q, res_k, res_v, res_o, res_lse, res_do, res_dq, res_dk,
                    res_dv, res_dx, res_dwq, res_dwk, res_dwv, res_db,
                ));
                let pin1 = Arc::clone(&pin);
                let r1 = unsafe {
                    ctx.exec_causal_attn_bwd_f16_raw(
                        b,
                        t,
                        n_heads,
                        dh,
                        scale,
                        o_is_f32,
                        pq,
                        q_off,
                        pk,
                        k_off,
                        pv,
                        v_off,
                        po,
                        o_off,
                        pdo,
                        do_off,
                        plse,
                        lse_off,
                        pdq,
                        dq_off,
                        pdk,
                        dk_off,
                        pdv,
                        dv_off,
                        pdb.map(|a| a[0]),
                        pdb.map(|a| a[1]),
                        pdb.map(|a| a[2]),
                        false,
                        Some(Box::new(move || drop(pin1))),
                    )
                };
                match r1 {
                    Ok(()) => unsafe {
                        ctx.exec_amp_qkv_bwd_raw(
                            m,
                            d,
                            Some((px, x_off)),
                            Some((pw, w_off)),
                            pdq,
                            dq_off,
                            pdk,
                            dk_off,
                            pdv,
                            dv_off,
                            Some((pdx, dx_off)),
                            Some((pdwq, dwq_off)),
                            Some((pdwk, dwk_off)),
                            Some((pdwv, dwv_off)),
                            None,
                            None,
                            None,
                            false,
                            Some(Box::new(move || drop(pin))),
                        )
                    },
                    Err(e) => Err(e),
                }
            }
            Err(e) => Err(e),
        }
    };

    match exec_result {
        Ok(()) => {
            if !skip_empty_submits() {
                interop.queue.submit([]);
            }
            record_metal_attn_f16_bwd();
            record_amp_qkv_bwd();
            Ok(AmpQkvBwdOut {
                dx: dx_out,
                dwq: dwq_out,
                dwk: dwk_out,
                dwv: dwv_out,
                db: db_out,
            })
        }
        Err(_) => Err(Box::new((x_c, w_c, q_c, k_c, v_c, o_c, lse_c, do_c))),
    }
}
