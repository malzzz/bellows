use std::str::FromStr;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use burn::backend::autodiff::{
    Autodiff, NodeId,
    checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind},
};
use burn::backend::ops::{FloatTensorOps, ModuleOps};
use burn::backend::tensor::FloatTensor;
use burn::backend::{Backend, Dispatch, Flex, TensorMetadata, backend_extension};
use burn::nn::Linear;
use burn::tensor::{Shape, Tensor};
use burn_cubecl::CubeBackend;
use serde::{Deserialize, Serialize};

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use std::collections::HashMap;
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use std::ffi::c_void;
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use bellows_metal::{
    GemmKind, GemmLayout, MetalExternalContext, RawGemmParams, select_dw_gemm_strategy,
};
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use burn::backend::Device as CubeDeviceTrait;
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use burn::tensor::DType;
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use burn_cubecl::cubecl::device::DeviceId;
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use burn_cubecl::tensor::CubeTensor;
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
use cubecl_wgpu::{
    AutoCompiler, AutoGraphicsApi, RuntimeOptions, WgpuDevice, WgpuDeviceKind, WgpuServer, wgpu,
};

/// Runtime linear acceleration strategy for Option A (`wgpu` host + raw Metal buffer interop).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum LinearAccelMode {
    /// Stock Burn `ModuleOps::linear` (WGSL / CubeCL default).
    Stock = 0,
    /// Milestone 1 strict-FP32 `MPS_F32` + `MPS_F32_SWAP_T` on `TN && M < N && N >= 1024`.
    Mps = 1,
    /// Milestone 2 strict-FP32 `MPS_F32` + `MPS_F32_SWAP_T` + `w64_f32` Split-K on small-output tall-K `dW`.
    MpsSplitK = 2,
}

impl LinearAccelMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stock => "stock",
            Self::Mps => "mps",
            Self::MpsSplitK => "mps-splitk",
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Mps,
            2 => Self::MpsSplitK,
            _ => Self::Stock,
        }
    }
}

impl FromStr for LinearAccelMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "stock" | "off" | "0" => Ok(Self::Stock),
            "mps" | "on" | "1" => Ok(Self::Mps),
            "mps-splitk" | "mps_splitk" | "splitk" | "hybrid" => Ok(Self::MpsSplitK),
            other => Err(format!(
                "invalid linear backend `{other}`; expected stock, mps, or mps-splitk"
            )),
        }
    }
}

static LINEAR_ACCEL_MODE: AtomicU8 = AtomicU8::new(0);

static STAT_MPS_FWD: AtomicU64 = AtomicU64::new(0);
static STAT_MPS_DX: AtomicU64 = AtomicU64::new(0);
static STAT_MPS_DW: AtomicU64 = AtomicU64::new(0);
static STAT_MPS_SWAP_T_DW: AtomicU64 = AtomicU64::new(0);
static STAT_W64_SPLITK_DW: AtomicU64 = AtomicU64::new(0);
static STAT_CONTIGUOUS_COPIES: AtomicU64 = AtomicU64::new(0);
static STAT_STOCK_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Snapshot of runtime dispatch counters proving which kernels executed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinearAccelStats {
    pub mps_f32_fwd: u64,
    pub mps_f32_dx: u64,
    pub mps_f32_dw: u64,
    pub mps_f32_swap_t_dw: u64,
    pub w64_splitk_dw: u64,
    pub contiguous_copies: u64,
    pub stock_fallbacks: u64,
}

impl LinearAccelStats {
    pub fn total_accelerated_calls(&self) -> u64 {
        self.mps_f32_fwd
            + self.mps_f32_dx
            + self.mps_f32_dw
            + self.mps_f32_swap_t_dw
            + self.w64_splitk_dw
    }
}

pub fn mps_linear_compiled() -> bool {
    cfg!(all(target_os = "macos", feature = "mps-linear"))
}

pub fn linear_accel_mode() -> LinearAccelMode {
    LinearAccelMode::from_u8(LINEAR_ACCEL_MODE.load(Ordering::Relaxed))
}

pub fn set_linear_accel_mode(mode: LinearAccelMode) -> Result<(), String> {
    if mode != LinearAccelMode::Stock && !mps_linear_compiled() {
        return Err(
            "mps linear acceleration requires macOS and `--features mps-linear` on bellows-train"
                .into(),
        );
    }
    LINEAR_ACCEL_MODE.store(mode as u8, Ordering::Relaxed);
    Ok(())
}

/// Read `BELLOWS_LINEAR_BACKEND` if present (defaulting to `Stock` when unset).
pub fn linear_accel_mode_from_env() -> Result<LinearAccelMode, String> {
    match std::env::var("BELLOWS_LINEAR_BACKEND") {
        Ok(val) if !val.trim().is_empty() => LinearAccelMode::from_str(&val),
        _ => Ok(LinearAccelMode::Stock),
    }
}

pub fn linear_accel_stats() -> LinearAccelStats {
    LinearAccelStats {
        mps_f32_fwd: STAT_MPS_FWD.load(Ordering::Relaxed),
        mps_f32_dx: STAT_MPS_DX.load(Ordering::Relaxed),
        mps_f32_dw: STAT_MPS_DW.load(Ordering::Relaxed),
        mps_f32_swap_t_dw: STAT_MPS_SWAP_T_DW.load(Ordering::Relaxed),
        w64_splitk_dw: STAT_W64_SPLITK_DW.load(Ordering::Relaxed),
        contiguous_copies: STAT_CONTIGUOUS_COPIES.load(Ordering::Relaxed),
        stock_fallbacks: STAT_STOCK_FALLBACKS.load(Ordering::Relaxed),
    }
}

pub fn reset_linear_accel_stats() {
    STAT_MPS_FWD.store(0, Ordering::Relaxed);
    STAT_MPS_DX.store(0, Ordering::Relaxed);
    STAT_MPS_DW.store(0, Ordering::Relaxed);
    STAT_MPS_SWAP_T_DW.store(0, Ordering::Relaxed);
    STAT_W64_SPLITK_DW.store(0, Ordering::Relaxed);
    STAT_CONTIGUOUS_COPIES.store(0, Ordering::Relaxed);
    STAT_STOCK_FALLBACKS.store(0, Ordering::Relaxed);
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
struct WgpuMetalInterop {
    device: wgpu::Device,
    queue: wgpu::Queue,
    ctx: Mutex<MetalExternalContext>,
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
fn interop_registry() -> &'static Mutex<HashMap<DeviceId, Arc<WgpuMetalInterop>>> {
    static REGISTRY: OnceLock<Mutex<HashMap<DeviceId, Arc<WgpuMetalInterop>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Pre-initialize the `wgpu` runtime for `DiscreteGpu(index)` so we retain a handle to its exact
/// `wgpu::Device` and `wgpu::Queue` (and therefore its underlying Metal `MTLCommandQueue`) for
/// zero-copy, same-queue MPS/Metal dispatch.
///
/// Safe to call multiple times for the same device index. If another caller already initialized
/// `wgpu` for this index outside this helper, registration is skipped gracefully and linear ops
/// fall back cleanly to stock CubeCL.
#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub fn ensure_wgpu_metal_interop(discrete_index: usize) -> Result<bool, String> {
    let wgpu_dev = WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(discrete_index));
    let dev_id = wgpu_dev.to_id();

    {
        let reg = interop_registry().lock().unwrap();
        if reg.contains_key(&dev_id) {
            return Ok(true);
        }
    }

    let options = RuntimeOptions::try_default().map_err(|e| e.to_string())?;
    let setup = match cubecl_wgpu::try_init_setup::<AutoGraphicsApi>(&wgpu_dev, options) {
        Ok(setup) => setup,
        Err(cubecl_wgpu::WgpuInitError::Registration { .. }) => {
            // Runtime was already registered earlier without capturing WgpuSetup.
            return Ok(false);
        }
        Err(err) => return Err(err.to_string()),
    };

    if setup.backend != wgpu::Backend::Metal {
        return Ok(false);
    }

    let ctx = unsafe {
        let raw_dev_ptr = {
            let Some(hal_dev) = setup.device.as_hal::<wgpu_hal::api::Metal>() else {
                return Ok(false);
            };
            (&**hal_dev.raw_device()) as *const _ as *mut c_void
        };
        let raw_queue_ptr = {
            let Some(hal_queue) = setup.queue.as_hal::<wgpu_hal::api::Metal>() else {
                return Ok(false);
            };
            hal_queue.as_raw() as *const _ as *mut c_void
        };
        MetalExternalContext::from_raw_device_and_queue(raw_dev_ptr, raw_queue_ptr)?
    };

    let entry = Arc::new(WgpuMetalInterop {
        device: setup.device,
        queue: setup.queue,
        ctx: Mutex::new(ctx),
    });

    let mut reg = interop_registry().lock().unwrap();
    reg.entry(dev_id).or_insert(entry);
    Ok(true)
}

#[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
pub fn ensure_wgpu_metal_interop(_discrete_index: usize) -> Result<bool, String> {
    Ok(false)
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub fn wgpu_metal_interop_registered(discrete_index: usize) -> bool {
    let wgpu_dev = WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(discrete_index));
    let reg = interop_registry().lock().unwrap();
    reg.contains_key(&wgpu_dev.to_id())
}

#[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
pub fn wgpu_metal_interop_registered(_discrete_index: usize) -> bool {
    false
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
pub fn wgpu_metal_async_error_count(discrete_index: usize) -> u64 {
    let wgpu_dev = WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(discrete_index));
    let interop = {
        let reg = interop_registry().lock().unwrap();
        reg.get(&wgpu_dev.to_id()).cloned()
    };
    interop
        .map(|entry| entry.ctx.lock().unwrap().async_error_count())
        .unwrap_or(0)
}

#[cfg(not(all(target_os = "macos", feature = "mps-linear")))]
pub fn wgpu_metal_async_error_count(_discrete_index: usize) -> u64 {
    0
}

#[cfg(any(feature = "fusion", all(target_os = "macos", feature = "mps-linear")))]
fn linear_output_shape(x_shape: &Shape, weight_shape: &Shape) -> Shape {
    let mut out = x_shape.clone();
    let rank = out.num_dims();
    assert!(rank >= 2, "linear input must have rank >= 2, got {rank}");
    assert_eq!(
        weight_shape.num_dims(),
        2,
        "linear weight must be 2D, got {:?}",
        weight_shape
    );
    assert_eq!(
        x_shape[rank - 1],
        weight_shape[0],
        "linear contraction mismatch: x {:?} vs weight {:?}",
        x_shape,
        weight_shape
    );
    out[rank - 1] = weight_shape[1];
    out
}

#[cfg(any(feature = "fusion", all(target_os = "macos", feature = "mps-linear")))]
fn linear_x_backward_shape(weight_shape: &Shape, grad_shape: &Shape) -> Shape {
    let mut out = grad_shape.clone();
    let rank = out.num_dims();
    assert!(rank >= 2, "linear grad must have rank >= 2, got {rank}");
    assert_eq!(
        weight_shape.num_dims(),
        2,
        "linear weight must be 2D, got {:?}",
        weight_shape
    );
    assert_eq!(
        grad_shape[rank - 1],
        weight_shape[1],
        "linear_x_backward mismatch: grad {:?} vs weight {:?}",
        grad_shape,
        weight_shape
    );
    out[rank - 1] = weight_shape[0];
    out
}

#[cfg(any(feature = "fusion", all(target_os = "macos", feature = "mps-linear")))]
fn linear_weight_backward_shape(x_shape: &Shape, grad_shape: &Shape) -> Shape {
    let x_rank = x_shape.num_dims();
    let g_rank = grad_shape.num_dims();
    assert!(x_rank >= 2 && g_rank >= 2);
    Shape::new([x_shape[x_rank - 1], grad_shape[g_rank - 1]])
}

fn unsqueeze_bias_shape(d_output: usize, target_rank: usize) -> Shape {
    let mut dims = vec![1usize; target_rank];
    dims[target_rank - 1] = d_output;
    Shape::from(dims)
}

#[backend_extension(Autodiff, Cube, Flex)]
pub trait BellowsLinearBackend: Backend {
    fn bellows_linear_no_bias(x: FloatTensor<Self>, weight: FloatTensor<Self>)
    -> FloatTensor<Self>;

    fn bellows_linear_with_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    fn bellows_linear_x_backward(
        weight: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    fn bellows_linear_weight_backward(
        x: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    fn bellows_linear_xw_backward(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}

impl BellowsLinearBackend for Flex {
    fn bellows_linear_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        <Flex as ModuleOps<Flex>>::linear(x, weight, None)
    }

    fn bellows_linear_with_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        <Flex as ModuleOps<Flex>>::linear(x, weight, Some(bias))
    }

    fn bellows_linear_x_backward(
        weight: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        <Flex as ModuleOps<Flex>>::linear_x_backward(weight, output_grad)
    }

    fn bellows_linear_weight_backward(
        x: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        <Flex as ModuleOps<Flex>>::linear_weight_backward(x, output_grad)
    }

    fn bellows_linear_xw_backward(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        let dx = <Flex as ModuleOps<Flex>>::linear_x_backward(weight, output_grad.clone());
        let dw = <Flex as ModuleOps<Flex>>::linear_weight_backward(x, output_grad);
        (dx, dw)
    }
}

impl<B: BellowsLinearBackend, C: CheckpointStrategy> BellowsLinearBackend for Autodiff<B, C> {
    fn bellows_linear_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct BellowsLinearNoBiasBackward;

        impl<B: BellowsLinearBackend> Backward<B, 2> for BellowsLinearNoBiasBackward {
            type State = (Option<NodeId>, Option<NodeId>);

            fn backward(
                self,
                ops: Ops<Self::State, 2>,
                grads: &mut Gradients,
                checkpointer: &mut Checkpointer,
            ) {
                let [node_x, node_weight] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);

                let (x_state, weight_state) = ops.state;
                let x = x_state
                    .map(|id| checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(id));
                let weight = weight_state
                    .map(|id| checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(id));

                match (node_x, node_weight) {
                    (Some(nx), Some(nw)) => {
                        let (grad_x, grad_w) =
                            B::bellows_linear_xw_backward(x.unwrap(), weight.unwrap(), grad);
                        grads.register::<B>(nx.id, grad_x);
                        grads.register::<B>(nw.id, grad_w);
                    }
                    (Some(nx), None) => {
                        let grad_x = B::bellows_linear_x_backward(weight.unwrap(), grad);
                        grads.register::<B>(nx.id, grad_x);
                    }
                    (None, Some(nw)) => {
                        let grad_w = B::bellows_linear_weight_backward(x.unwrap(), grad);
                        grads.register::<B>(nw.id, grad_w);
                    }
                    (None, None) => {}
                }
            }
        }

        let x_tracked = x.is_tracked();
        let weight_tracked = weight.is_tracked();

        match BellowsLinearNoBiasBackward
            .prepare::<C>([x.node(), weight.node()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(mut prep) => {
                let x_state = weight_tracked.then(|| prep.checkpoint(&x));
                let weight_state = x_tracked.then(|| prep.checkpoint(&weight));
                prep.finish(
                    (x_state, weight_state),
                    B::bellows_linear_no_bias(x.into_primitive(), weight.into_primitive()),
                )
            }
            OpsKind::UnTracked(prep) => prep.finish(B::bellows_linear_no_bias(
                x.into_primitive(),
                weight.into_primitive(),
            )),
        }
    }

    fn bellows_linear_with_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct BellowsLinearWithBiasBackward;

        impl<B: BellowsLinearBackend> Backward<B, 3> for BellowsLinearWithBiasBackward {
            type State = (Option<NodeId>, Option<NodeId>);

            fn backward(
                self,
                ops: Ops<Self::State, 3>,
                grads: &mut Gradients,
                checkpointer: &mut Checkpointer,
            ) {
                let [node_x, node_weight, node_bias] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);

                let (x_state, weight_state) = ops.state;
                let x = x_state
                    .map(|id| checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(id));
                let weight = weight_state
                    .map(|id| checkpointer.retrieve_node_output::<B::FloatTensorPrimitive>(id));

                if let Some(node_b) = node_bias {
                    match (node_x, node_weight) {
                        (Some(nx), Some(nw)) => {
                            let (grad_x, grad_w) = B::bellows_linear_xw_backward(
                                x.unwrap(),
                                weight.unwrap(),
                                grad.clone(),
                            );
                            grads.register::<B>(nx.id, grad_x);
                            grads.register::<B>(nw.id, grad_w);
                        }
                        (Some(nx), None) => {
                            let grad_x =
                                B::bellows_linear_x_backward(weight.unwrap(), grad.clone());
                            grads.register::<B>(nx.id, grad_x);
                        }
                        (None, Some(nw)) => {
                            let grad_w =
                                B::bellows_linear_weight_backward(x.unwrap(), grad.clone());
                            grads.register::<B>(nw.id, grad_w);
                        }
                        (None, None) => {}
                    }
                    let grad_b = B::linear_bias_backward(grad);
                    grads.register::<B>(node_b.id, grad_b);
                } else {
                    match (node_x, node_weight) {
                        (Some(nx), Some(nw)) => {
                            let (grad_x, grad_w) =
                                B::bellows_linear_xw_backward(x.unwrap(), weight.unwrap(), grad);
                            grads.register::<B>(nx.id, grad_x);
                            grads.register::<B>(nw.id, grad_w);
                        }
                        (Some(nx), None) => {
                            let grad_x = B::bellows_linear_x_backward(weight.unwrap(), grad);
                            grads.register::<B>(nx.id, grad_x);
                        }
                        (None, Some(nw)) => {
                            let grad_w = B::bellows_linear_weight_backward(x.unwrap(), grad);
                            grads.register::<B>(nw.id, grad_w);
                        }
                        (None, None) => {}
                    }
                }
            }
        }

        let x_tracked = x.is_tracked();
        let weight_tracked = weight.is_tracked();

        match BellowsLinearWithBiasBackward
            .prepare::<C>([x.node(), weight.node(), bias.node()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(mut prep) => {
                let x_state = weight_tracked.then(|| prep.checkpoint(&x));
                let weight_state = x_tracked.then(|| prep.checkpoint(&weight));
                prep.finish(
                    (x_state, weight_state),
                    B::bellows_linear_with_bias(
                        x.into_primitive(),
                        weight.into_primitive(),
                        bias.into_primitive(),
                    ),
                )
            }
            OpsKind::UnTracked(prep) => prep.finish(B::bellows_linear_with_bias(
                x.into_primitive(),
                weight.into_primitive(),
                bias.into_primitive(),
            )),
        }
    }

    fn bellows_linear_x_backward(
        _weight: FloatTensor<Self>,
        _output_grad: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        panic!("Cannot differentiate bellows_linear_x_backward.");
    }

    fn bellows_linear_weight_backward(
        _x: FloatTensor<Self>,
        _output_grad: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        panic!("Cannot differentiate bellows_linear_weight_backward.");
    }

    fn bellows_linear_xw_backward(
        _x: FloatTensor<Self>,
        _weight: FloatTensor<Self>,
        _output_grad: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        panic!("Cannot differentiate bellows_linear_xw_backward.");
    }
}

#[cfg(feature = "fusion")]
impl<B: burn_fusion::FusionBackend + BellowsLinearBackend> BellowsLinearBackend
    for burn_fusion::Fusion<B>
{
    fn bellows_linear_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        use burn_fusion::custom as fusion;
        let out_shape = linear_output_shape(&x.shape, &weight.shape);
        let out_dtype = x.dtype;
        let client = x.client.clone();
        let x_ir = x.into_ir();
        let w_ir = weight.into_ir();
        let out_id = client.create_empty_handle();
        let out_ir = fusion::TensorIr::uninit(out_id, out_shape, out_dtype);
        let desc = fusion::CustomOpIr {
            id: "bellows_linear_no_bias".into(),
            inputs: vec![x_ir.clone(), w_ir.clone()],
            outputs: vec![out_ir],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let x_t = handles.get_float_tensor::<B>(&x_ir);
                let w_t = handles.get_float_tensor::<B>(&w_ir);
                let out = B::bellows_linear_no_bias(x_t, w_t);
                handles.register_float_tensor::<B>(&out_id, out);
                Ok(())
            },
        );
        let mut outputs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        outputs.next().expect("bellows_linear_no_bias output")
    }

    fn bellows_linear_with_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        // Decompose bias add in Fusion IR so bias addition can fuse with downstream
        // elementwise ops (e.g., GELU or residual add) while keeping the GEMM opaque.
        let target_rank = x.shape.num_dims();
        let d_output = weight.shape[1];
        let y = <Self as BellowsLinearBackend>::bellows_linear_no_bias(x, weight);
        let bias = <Self as FloatTensorOps<Self>>::float_reshape(
            bias,
            unsqueeze_bias_shape(d_output, target_rank),
        );
        <Self as FloatTensorOps<Self>>::float_add(y, bias)
    }

    fn bellows_linear_x_backward(
        weight: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        use burn_fusion::custom as fusion;
        let out_shape = linear_x_backward_shape(&weight.shape, &output_grad.shape);
        let out_dtype = output_grad.dtype;
        let client = output_grad.client.clone();
        let w_ir = weight.into_ir();
        let g_ir = output_grad.into_ir();
        let out_id = client.create_empty_handle();
        let out_ir = fusion::TensorIr::uninit(out_id, out_shape, out_dtype);
        let desc = fusion::CustomOpIr {
            id: "bellows_linear_x_backward".into(),
            inputs: vec![w_ir.clone(), g_ir.clone()],
            outputs: vec![out_ir],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let w_t = handles.get_float_tensor::<B>(&w_ir);
                let g_t = handles.get_float_tensor::<B>(&g_ir);
                let out = B::bellows_linear_x_backward(w_t, g_t);
                handles.register_float_tensor::<B>(&out_id, out);
                Ok(())
            },
        );
        let mut outputs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        outputs.next().expect("bellows_linear_x_backward output")
    }

    fn bellows_linear_weight_backward(
        x: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        use burn_fusion::custom as fusion;
        let out_shape = linear_weight_backward_shape(&x.shape, &output_grad.shape);
        let out_dtype = output_grad.dtype;
        let client = output_grad.client.clone();
        let x_ir = x.into_ir();
        let g_ir = output_grad.into_ir();
        let out_id = client.create_empty_handle();
        let out_ir = fusion::TensorIr::uninit(out_id, out_shape, out_dtype);
        let desc = fusion::CustomOpIr {
            id: "bellows_linear_weight_backward".into(),
            inputs: vec![x_ir.clone(), g_ir.clone()],
            outputs: vec![out_ir],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let x_t = handles.get_float_tensor::<B>(&x_ir);
                let g_t = handles.get_float_tensor::<B>(&g_ir);
                let out = B::bellows_linear_weight_backward(x_t, g_t);
                handles.register_float_tensor::<B>(&out_id, out);
                Ok(())
            },
        );
        let mut outputs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        outputs
            .next()
            .expect("bellows_linear_weight_backward output")
    }

    fn bellows_linear_xw_backward(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        use burn_fusion::custom as fusion;
        let dx_shape = linear_x_backward_shape(&weight.shape, &output_grad.shape);
        let dw_shape = linear_weight_backward_shape(&x.shape, &output_grad.shape);
        let out_dtype = output_grad.dtype;
        let client = output_grad.client.clone();
        let x_ir = x.into_ir();
        let w_ir = weight.into_ir();
        let g_ir = output_grad.into_ir();
        let dx_id = client.create_empty_handle();
        let dw_id = client.create_empty_handle();
        let dx_ir = fusion::TensorIr::uninit(dx_id, dx_shape, out_dtype);
        let dw_ir = fusion::TensorIr::uninit(dw_id, dw_shape, out_dtype);
        let desc = fusion::CustomOpIr {
            id: "bellows_linear_xw_backward".into(),
            inputs: vec![x_ir.clone(), w_ir.clone(), g_ir.clone()],
            outputs: vec![dx_ir, dw_ir],
            scalars: Vec::new(),
        };
        let op = fusion::OperationFn(
            move |handles: &mut fusion::HandleContainer<
                <B::FusionRuntime as burn_fusion::FusionRuntime>::FusionHandle,
            >| {
                let x_t = handles.get_float_tensor::<B>(&x_ir);
                let w_t = handles.get_float_tensor::<B>(&w_ir);
                let g_t = handles.get_float_tensor::<B>(&g_ir);
                let (dx, dw) = B::bellows_linear_xw_backward(x_t, w_t, g_t);
                handles.register_float_tensor::<B>(&dx_id, dx);
                handles.register_float_tensor::<B>(&dw_id, dw);
                Ok(())
            },
        );
        let mut outputs = client
            .register(
                fusion::StreamId::current(),
                fusion::OperationIr::Custom(desc),
                op,
            )
            .into_iter();
        let dx = outputs.next().expect("bellows_linear_xw_backward dx");
        let dw = outputs.next().expect("bellows_linear_xw_backward dw");
        (dx, dw)
    }
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
fn lookup_wgpu_interop(device: &burn_cubecl::CubeDevice) -> Option<Arc<WgpuMetalInterop>> {
    let burn_cubecl::CubeDevice::Wgpu(wgpu_dev) = device else {
        return None;
    };
    let reg = interop_registry().lock().unwrap();
    reg.get(&wgpu_dev.to_id()).cloned()
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
fn ensure_contiguous_tracked(tensor: CubeTensor) -> CubeTensor {
    if !tensor.meta.is_tiled() && tensor.is_contiguous() {
        return tensor;
    }
    STAT_CONTIGUOUS_COPIES.fetch_add(1, Ordering::Relaxed);
    burn_cubecl::kernel::into_contiguous(tensor)
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
#[allow(clippy::too_many_arguments)]
fn try_wgpu_metal_gemm(
    a: CubeTensor,
    b: CubeTensor,
    out_shape: Shape,
    layout: GemmLayout,
    m: usize,
    n: usize,
    k: usize,
    kind: GemmKind,
    split_k: usize,
) -> Result<CubeTensor, Box<(CubeTensor, CubeTensor)>> {
    if m == 0 || n == 0 || k == 0 {
        return Err(Box::new((a, b)));
    }
    if a.dtype != DType::F32 || b.dtype != DType::F32 {
        return Err(Box::new((a, b)));
    }
    if a.device != b.device || a.client.is_capturing() {
        return Err(Box::new((a, b)));
    }
    let Some(interop) = lookup_wgpu_interop(&a.device) else {
        return Err(Box::new((a, b)));
    };

    let a_c = ensure_contiguous_tracked(a);
    let b_c = ensure_contiguous_tracked(b);

    let client = a_c.client.clone();
    let device = a_c.device.clone();
    let out_elems = out_shape.num_elements();
    let out_handle = client.empty(out_elems * DType::F32.size());
    let out = CubeTensor::new_contiguous(
        client.clone(),
        device,
        out_shape,
        out_handle.clone(),
        DType::F32,
    );

    let res_a = match client.get_resource::<WgpuServer<AutoCompiler>>(a_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((a_c, b_c))),
    };
    let res_b = match client.get_resource::<WgpuServer<AutoCompiler>>(b_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((a_c, b_c))),
    };
    let res_c = match client.get_resource::<WgpuServer<AutoCompiler>>(out_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((a_c, b_c))),
    };

    let a_bytes = (m as u64)
        .checked_mul(k as u64)
        .and_then(|v| v.checked_mul(4));
    let b_bytes = (k as u64)
        .checked_mul(n as u64)
        .and_then(|v| v.checked_mul(4));
    let c_bytes = (m as u64)
        .checked_mul(n as u64)
        .and_then(|v| v.checked_mul(4));
    let (Some(a_bytes), Some(b_bytes), Some(c_bytes)) = (a_bytes, b_bytes, c_bytes) else {
        return Err(Box::new((a_c, b_c)));
    };
    if res_a.resource().size < a_bytes
        || res_b.resource().size < b_bytes
        || res_c.resource().size < c_bytes
    {
        return Err(Box::new((a_c, b_c)));
    }

    let a_offset = res_a.resource().offset;
    let b_offset = res_b.resource().offset;
    let c_offset = res_c.resource().offset;

    // Select final kind respecting 16-byte alignment requirement for w64_f32 float4 loads.
    let (eff_kind, eff_split_k) = if kind.supports_split_k()
        && ((a_offset & 15) != 0 || (b_offset & 15) != 0 || (c_offset & 15) != 0)
    {
        if layout == GemmLayout::TN && m < n && n >= 1024 {
            (GemmKind::MpsF32SwapT, 1)
        } else {
            (GemmKind::MpsF32, 1)
        }
    } else {
        (kind, split_k)
    };

    let params = RawGemmParams::contiguous(
        eff_kind,
        layout,
        m,
        n,
        k,
        a_offset,
        b_offset,
        c_offset,
        eff_split_k,
    );

    // Order prior CubeCL compute passes onto the shared Metal command queue before our
    // MPS/Metal command buffer.
    if client.flush().is_err() {
        return Err(Box::new((a_c, b_c)));
    }

    // Extract raw id<MTLBuffer> pointers sequentially (one as_hal guard at a time so we never
    // hold wgpu's per-device SnatchLock recursively). The buffers remain alive and non-destroyed
    // via ManagedResource pins (res_a, res_b, res_c) until Metal completes the command buffer.
    let raw_ptrs = unsafe {
        let ptr_a = res_a
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let ptr_b = res_b
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let ptr_c = res_c
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        (ptr_a, ptr_b, ptr_c)
    };

    let c_clear_len = ((m as u64) * (n as u64) * 4).next_multiple_of(4);
    let exec_result = match raw_ptrs {
        (Some(ptr_a), Some(ptr_b), Some(ptr_c)) => {
            let mut ctx = interop.ctx.lock().unwrap();
            // Only emit wgpu clear_buffer once per uninitialized output slice (during warmup on
            // newly allocated CubeCL pool pages). In steady state this hits the associated-object
            // interval cache and skips clear_buffer completely.
            let c_already_init = unsafe { ctx.buffer_range_is_init(ptr_c, c_offset, c_clear_len) };
            if !c_already_init {
                let mut enc =
                    interop
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("bellows_mps_init_buf_c"),
                        });
                enc.clear_buffer(&res_c.resource().buffer, c_offset, Some(c_clear_len));
                interop.queue.submit([enc.finish()]);
                unsafe { ctx.buffer_mark_range_init(ptr_c, c_offset, c_clear_len) };
            } else {
                // Flush any staged wgpu::Queue::write_buffer copies when tasks_count == 0.
                interop.queue.submit([]);
            }
            unsafe {
                ctx.exec_gemm_raw(
                    &params,
                    ptr_a,
                    ptr_b,
                    ptr_c,
                    false,
                    Some(Box::new(move || {
                        drop(res_a);
                        drop(res_b);
                        drop(res_c);
                    })),
                )
            }
        }
        _ => Err("wgpu buffer is not backed by Metal HAL".into()),
    };

    match exec_result {
        Ok(()) => {
            // Advance wgpu's internal completion fence past our committed Metal command buffer
            // so Device::sync() / client.sync() waits for it even without a trailing WGSL pass.
            interop.queue.submit([]);
            match (layout, eff_kind) {
                (GemmLayout::NN, _) => {
                    STAT_MPS_FWD.fetch_add(1, Ordering::Relaxed);
                }
                (GemmLayout::NT, _) => {
                    STAT_MPS_DX.fetch_add(1, Ordering::Relaxed);
                }
                (GemmLayout::TN, GemmKind::MpsF32) => {
                    STAT_MPS_DW.fetch_add(1, Ordering::Relaxed);
                }
                (GemmLayout::TN, GemmKind::MpsF32SwapT) => {
                    STAT_MPS_SWAP_T_DW.fetch_add(1, Ordering::Relaxed);
                }
                (GemmLayout::TN, _) => {
                    STAT_W64_SPLITK_DW.fetch_add(1, Ordering::Relaxed);
                }
            }
            Ok(out)
        }
        Err(_) => Err(Box::new((a_c, b_c))),
    }
}

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
type XwBackwardFallback = Box<(CubeTensor, CubeTensor, CubeTensor)>;

#[cfg(all(target_os = "macos", feature = "mps-linear"))]
#[allow(clippy::too_many_arguments)]
fn try_wgpu_metal_xw_backward(
    x: CubeTensor,
    weight: CubeTensor,
    output_grad: CubeTensor,
    dx_shape: Shape,
    dw_shape: Shape,
    m_tok: usize,
    d_in: usize,
    d_out: usize,
    allow_splitk: bool,
) -> Result<(CubeTensor, CubeTensor), XwBackwardFallback> {
    if m_tok == 0 || d_in == 0 || d_out == 0 {
        return Err(Box::new((x, weight, output_grad)));
    }
    if x.dtype != DType::F32 || weight.dtype != DType::F32 || output_grad.dtype != DType::F32 {
        return Err(Box::new((x, weight, output_grad)));
    }
    if x.device != weight.device || x.device != output_grad.device || x.client.is_capturing() {
        return Err(Box::new((x, weight, output_grad)));
    }
    let Some(interop) = lookup_wgpu_interop(&x.device) else {
        return Err(Box::new((x, weight, output_grad)));
    };

    let x_c = ensure_contiguous_tracked(x);
    let w_c = ensure_contiguous_tracked(weight);
    let g_c = ensure_contiguous_tracked(output_grad);

    let client = x_c.client.clone();
    let device = x_c.device.clone();
    let dx_handle = client.empty(dx_shape.num_elements() * DType::F32.size());
    let dw_handle = client.empty(dw_shape.num_elements() * DType::F32.size());
    let dx_out = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        dx_shape,
        dx_handle.clone(),
        DType::F32,
    );
    let dw_out = CubeTensor::new_contiguous(
        client.clone(),
        device,
        dw_shape,
        dw_handle.clone(),
        DType::F32,
    );

    let res_x = match client.get_resource::<WgpuServer<AutoCompiler>>(x_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, g_c))),
    };
    let res_w = match client.get_resource::<WgpuServer<AutoCompiler>>(w_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, g_c))),
    };
    let res_g = match client.get_resource::<WgpuServer<AutoCompiler>>(g_c.handle.clone()) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, g_c))),
    };
    let res_dx = match client.get_resource::<WgpuServer<AutoCompiler>>(dx_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, g_c))),
    };
    let res_dw = match client.get_resource::<WgpuServer<AutoCompiler>>(dw_handle) {
        Ok(r) => r,
        Err(_) => return Err(Box::new((x_c, w_c, g_c))),
    };

    let x_bytes = (m_tok as u64)
        .checked_mul(d_in as u64)
        .and_then(|v| v.checked_mul(4));
    let w_bytes = (d_in as u64)
        .checked_mul(d_out as u64)
        .and_then(|v| v.checked_mul(4));
    let g_bytes = (m_tok as u64)
        .checked_mul(d_out as u64)
        .and_then(|v| v.checked_mul(4));
    let (Some(x_bytes), Some(w_bytes), Some(g_bytes)) = (x_bytes, w_bytes, g_bytes) else {
        return Err(Box::new((x_c, w_c, g_c)));
    };
    if res_x.resource().size < x_bytes
        || res_w.resource().size < w_bytes
        || res_g.resource().size < g_bytes
        || res_dx.resource().size < x_bytes
        || res_dw.resource().size < w_bytes
    {
        return Err(Box::new((x_c, w_c, g_c)));
    }

    let x_off = res_x.resource().offset;
    let w_off = res_w.resource().offset;
    let g_off = res_g.resource().offset;
    let dx_off = res_dx.resource().offset;
    let dw_off = res_dw.resource().offset;

    let offsets_aligned_16 = (x_off & 15) == 0 && (g_off & 15) == 0 && (dw_off & 15) == 0;
    let (dw_kind, dw_split_k) =
        select_dw_gemm_strategy(d_in, d_out, m_tok, allow_splitk, offsets_aligned_16);

    // Op 1: dX[m_tok, d_in] = G[m_tok, d_out] * W[d_in, d_out]^T (NT)
    let params_dx = RawGemmParams::contiguous(
        GemmKind::MpsF32,
        GemmLayout::NT,
        m_tok,
        d_in,
        d_out,
        g_off,
        w_off,
        dx_off,
        1,
    );
    // Op 2: dW[d_in, d_out] = X[m_tok, d_in]^T * G[m_tok, d_out] (TN)
    let params_dw = RawGemmParams::contiguous(
        dw_kind,
        GemmLayout::TN,
        d_in,
        d_out,
        m_tok,
        x_off,
        g_off,
        dw_off,
        dw_split_k,
    );

    if client.flush().is_err() {
        return Err(Box::new((x_c, w_c, g_c)));
    }

    let raw_ptrs = unsafe {
        let px = res_x
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pw = res_w
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pg = res_g
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pdx = res_dx
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        let pdw = res_dw
            .resource()
            .buffer
            .as_hal::<wgpu_hal::api::Metal>()
            .map(|h| h.raw_handle() as *const _ as *mut c_void);
        (px, pw, pg, pdx, pdw)
    };

    let dx_clear_len = ((m_tok as u64) * (d_in as u64) * 4).next_multiple_of(4);
    let dw_clear_len = ((d_in as u64) * (d_out as u64) * 4).next_multiple_of(4);

    let exec_result = match raw_ptrs {
        (Some(px), Some(pw), Some(pg), Some(pdx), Some(pdw)) => {
            let mut ctx = interop.ctx.lock().unwrap();
            let dx_init = unsafe { ctx.buffer_range_is_init(pdx, dx_off, dx_clear_len) };
            let dw_init = unsafe { ctx.buffer_range_is_init(pdw, dw_off, dw_clear_len) };
            if !dx_init || !dw_init {
                let mut enc =
                    interop
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("bellows_mps_init_dx_dw"),
                        });
                if !dx_init {
                    enc.clear_buffer(&res_dx.resource().buffer, dx_off, Some(dx_clear_len));
                }
                if !dw_init {
                    enc.clear_buffer(&res_dw.resource().buffer, dw_off, Some(dw_clear_len));
                }
                interop.queue.submit([enc.finish()]);
                if !dx_init {
                    unsafe { ctx.buffer_mark_range_init(pdx, dx_off, dx_clear_len) };
                }
                if !dw_init {
                    unsafe { ctx.buffer_mark_range_init(pdw, dw_off, dw_clear_len) };
                }
            } else {
                interop.queue.submit([]);
            }
            unsafe {
                ctx.exec_gemm_pair_raw(
                    &params_dx,
                    pg,
                    pw,
                    pdx,
                    &params_dw,
                    px,
                    pg,
                    pdw,
                    false,
                    Some(Box::new(move || {
                        drop(res_x);
                        drop(res_w);
                        drop(res_g);
                        drop(res_dx);
                        drop(res_dw);
                    })),
                )
            }
        }
        _ => Err("wgpu buffer is not backed by Metal HAL".into()),
    };

    match exec_result {
        Ok(()) => {
            interop.queue.submit([]);
            STAT_MPS_DX.fetch_add(1, Ordering::Relaxed);
            match dw_kind {
                GemmKind::MpsF32 => {
                    STAT_MPS_DW.fetch_add(1, Ordering::Relaxed);
                }
                GemmKind::MpsF32SwapT => {
                    STAT_MPS_SWAP_T_DW.fetch_add(1, Ordering::Relaxed);
                }
                _ => {
                    STAT_W64_SPLITK_DW.fetch_add(1, Ordering::Relaxed);
                }
            }
            Ok((dx_out, dw_out))
        }
        Err(_) => Err(Box::new((x_c, w_c, g_c))),
    }
}

impl BellowsLinearBackend for CubeBackend {
    fn bellows_linear_no_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            if linear_accel_mode() != LinearAccelMode::Stock {
                let x_shape = x.shape();
                let w_shape = weight.shape();
                let rank = x_shape.num_dims();
                if rank >= 2 && w_shape.num_dims() == 2 && x_shape[rank - 1] == w_shape[0] {
                    let k = x_shape[rank - 1];
                    let n = w_shape[1];
                    let m = x_shape.num_elements().checked_div(k).unwrap_or(0);
                    let out_shape = linear_output_shape(&x_shape, &w_shape);
                    match try_wgpu_metal_gemm(
                        x,
                        weight,
                        out_shape,
                        GemmLayout::NN,
                        m,
                        n,
                        k,
                        GemmKind::MpsF32,
                        1,
                    ) {
                        Ok(out) => return out,
                        Err(boxed) => {
                            let (x, weight) = *boxed;
                            STAT_STOCK_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                            return <CubeBackend as ModuleOps<CubeBackend>>::linear(
                                x, weight, None,
                            );
                        }
                    }
                }
            }
        }
        STAT_STOCK_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        <CubeBackend as ModuleOps<CubeBackend>>::linear(x, weight, None)
    }

    fn bellows_linear_with_bias(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        bias: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        if linear_accel_mode() == LinearAccelMode::Stock || !mps_linear_compiled() {
            STAT_STOCK_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            return <CubeBackend as ModuleOps<CubeBackend>>::linear(x, weight, Some(bias));
        }
        let target_rank = x.shape().num_dims();
        let d_output = weight.shape()[1];
        let y = <CubeBackend as BellowsLinearBackend>::bellows_linear_no_bias(x, weight);
        let bias = <CubeBackend as FloatTensorOps<CubeBackend>>::float_reshape(
            bias,
            unsqueeze_bias_shape(d_output, target_rank),
        );
        <CubeBackend as FloatTensorOps<CubeBackend>>::float_add(y, bias)
    }

    fn bellows_linear_x_backward(
        weight: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            if linear_accel_mode() != LinearAccelMode::Stock {
                let g_shape = output_grad.shape();
                let w_shape = weight.shape();
                let rank = g_shape.num_dims();
                if rank >= 2 && w_shape.num_dims() == 2 && g_shape[rank - 1] == w_shape[1] {
                    let k = g_shape[rank - 1]; // d_output
                    let n = w_shape[0]; // d_input
                    let m = g_shape.num_elements().checked_div(k).unwrap_or(0);
                    let out_shape = linear_x_backward_shape(&w_shape, &g_shape);
                    // dX[M, d_input] = G[M, d_output] * W[d_input, d_output]^T (NT)
                    match try_wgpu_metal_gemm(
                        output_grad,
                        weight,
                        out_shape,
                        GemmLayout::NT,
                        m,
                        n,
                        k,
                        GemmKind::MpsF32,
                        1,
                    ) {
                        Ok(out) => return out,
                        Err(boxed) => {
                            let (output_grad, weight) = *boxed;
                            STAT_STOCK_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                            return <CubeBackend as ModuleOps<CubeBackend>>::linear_x_backward(
                                weight,
                                output_grad,
                            );
                        }
                    }
                }
            }
        }
        STAT_STOCK_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        <CubeBackend as ModuleOps<CubeBackend>>::linear_x_backward(weight, output_grad)
    }

    fn bellows_linear_weight_backward(
        x: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            let mode = linear_accel_mode();
            if mode != LinearAccelMode::Stock {
                let x_shape = x.shape();
                let g_shape = output_grad.shape();
                let xr = x_shape.num_dims();
                let gr = g_shape.num_dims();
                if xr >= 2 && gr >= 2 {
                    let m = x_shape[xr - 1]; // d_input
                    let n = g_shape[gr - 1]; // d_output
                    let kx = x_shape.num_elements().checked_div(m).unwrap_or(0);
                    let kg = g_shape.num_elements().checked_div(n).unwrap_or(0);
                    if kx == kg && kx > 0 {
                        let out_shape = linear_weight_backward_shape(&x_shape, &g_shape);
                        let allow_splitk = mode == LinearAccelMode::MpsSplitK;
                        let (kind, split_k) = select_dw_gemm_strategy(m, n, kx, allow_splitk, true);
                        // dW[d_input, d_output] = X[M_tok, d_input]^T * G[M_tok, d_output] (TN)
                        match try_wgpu_metal_gemm(
                            x,
                            output_grad,
                            out_shape,
                            GemmLayout::TN,
                            m,
                            n,
                            kx,
                            kind,
                            split_k,
                        ) {
                            Ok(out) => return out,
                            Err(boxed) => {
                                let (x, output_grad) = *boxed;
                                STAT_STOCK_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                                return <CubeBackend as ModuleOps<CubeBackend>>::linear_weight_backward(
                                    x,
                                    output_grad,
                                );
                            }
                        }
                    }
                }
            }
        }
        STAT_STOCK_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        <CubeBackend as ModuleOps<CubeBackend>>::linear_weight_backward(x, output_grad)
    }

    fn bellows_linear_xw_backward(
        x: FloatTensor<Self>,
        weight: FloatTensor<Self>,
        output_grad: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>) {
        #[cfg(all(target_os = "macos", feature = "mps-linear"))]
        {
            let mode = linear_accel_mode();
            if mode != LinearAccelMode::Stock {
                let x_shape = x.shape();
                let w_shape = weight.shape();
                let g_shape = output_grad.shape();
                let xr = x_shape.num_dims();
                let gr = g_shape.num_dims();
                if xr >= 2
                    && gr >= 2
                    && w_shape.num_dims() == 2
                    && x_shape[xr - 1] == w_shape[0]
                    && g_shape[gr - 1] == w_shape[1]
                {
                    let d_in = w_shape[0];
                    let d_out = w_shape[1];
                    let m_x = x_shape.num_elements().checked_div(d_in).unwrap_or(0);
                    let m_g = g_shape.num_elements().checked_div(d_out).unwrap_or(0);
                    if m_x == m_g && m_x > 0 {
                        let dx_shape = linear_x_backward_shape(&w_shape, &g_shape);
                        let dw_shape = linear_weight_backward_shape(&x_shape, &g_shape);
                        let allow_splitk = mode == LinearAccelMode::MpsSplitK;
                        match try_wgpu_metal_xw_backward(
                            x,
                            weight,
                            output_grad,
                            dx_shape,
                            dw_shape,
                            m_x,
                            d_in,
                            d_out,
                            allow_splitk,
                        ) {
                            Ok(pair) => return pair,
                            Err(boxed) => {
                                let (x, weight, output_grad) = *boxed;
                                STAT_STOCK_FALLBACKS.fetch_add(2, Ordering::Relaxed);
                                let dx = <CubeBackend as ModuleOps<CubeBackend>>::linear_x_backward(
                                    weight,
                                    output_grad.clone(),
                                );
                                let dw =
                                    <CubeBackend as ModuleOps<CubeBackend>>::linear_weight_backward(
                                        x,
                                        output_grad,
                                    );
                                return (dx, dw);
                            }
                        }
                    }
                }
            }
        }
        STAT_STOCK_FALLBACKS.fetch_add(2, Ordering::Relaxed);
        let dx =
            <CubeBackend as ModuleOps<CubeBackend>>::linear_x_backward(weight, output_grad.clone());
        let dw = <CubeBackend as ModuleOps<CubeBackend>>::linear_weight_backward(x, output_grad);
        (dx, dw)
    }
}

/// Public tensor-level entry point invoking our `#[backend_extension]` directly.
pub fn bellows_linear_tensor<const D: usize>(
    input: Tensor<D>,
    weight: Tensor<2>,
    bias: Option<Tensor<1>>,
) -> Tensor<D> {
    let out = match bias {
        Some(b) => Dispatch::bellows_linear_with_bias(
            input.into_dispatch(),
            weight.into_dispatch(),
            b.into_dispatch(),
        ),
        None => Dispatch::bellows_linear_no_bias(input.into_dispatch(), weight.into_dispatch()),
    };
    Tensor::from_dispatch(out)
}

/// Reversible linear forward used by `CausalLm`.
///
/// When `linear_accel_mode() == LinearAccelMode::Stock`, delegates directly to Burn's stock
/// `Linear::forward` with zero extension dispatch overhead.
pub fn linear_forward<const D: usize>(linear: &Linear, input: Tensor<D>) -> Tensor<D> {
    if linear_accel_mode() == LinearAccelMode::Stock {
        return linear.forward(input);
    }
    let weight = linear.weight.val();
    let [d_input, _] = weight.dims();
    let dims = input.dims();
    assert_eq!(
        dims[D - 1],
        d_input,
        "linear input last dim ({}) != weight d_input ({d_input})",
        dims[D - 1]
    );
    bellows_linear_tensor(input, weight, linear.bias.as_ref().map(|b| b.val()))
}
