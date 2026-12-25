use crate::{
    compute::context::MetalContext,
    compute::stream::MetalStreamBackend,
    memory::{MetalBufferHandle, MetalStorage},
};
use cubecl_common::{
    bytes::Bytes,
    profile::{Duration, Instant, ProfileDuration, ProfileTicks},
};
use cubecl_core::server::ServerStorage;
use cubecl_core::{
    MemoryConfiguration,
    prelude::*,
    server::{
        BufferBinding, CopyDescriptor, IoError, KernelArguments, KernelResource, ProfileError,
        ProfilingToken, ServerCommunication, ServerError, ServerUtilities,
    },
};
use cubecl_environment::future::DynFut;
use cubecl_environment::stream::StreamId;
use cubecl_server::memory_management::Cleanup;
use cubecl_server::memory_management::PageUpdate;
use cubecl_server::{
    dry_run::LaunchMode,
    kernel::CubeKernel,
    logging::ServerLogger,
    memory_management::{
        ManagedMemoryHandle,
        relocation::{RelocatingStreams, RelocationNeed, RelocationReason},
    },
    server::Server,
    storage::{ComputeStorage, ManagedResource},
    stream::{
        EventStreamBackend, ExecuteScope, FailureStore, MultiStream, ResolvedStreams, WriteScoped,
        failed_writing,
    },
    timestamp_profiler::TimestampProfiler,
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLDevice, MTLResourceOptions,
};
use std::sync::Arc;

enum DispatchInfo {
    Static(u32, u32, u32),
    Dynamic(BufferBinding),
}

const MIN_STAGING_BYTES: usize = 64 * 1024;
const MAX_POOLED_STAGING_BYTES: usize = 64 * 1024 * 1024;
const MAX_POOLED_STAGING_BUFFERS: usize = 8;
const MAX_POOLED_TOTAL_BYTES: usize = 128 * 1024 * 1024;

/// Reusable pool of `StorageModeShared` staging buffers for discrete GPUs whose
/// device buffers live in `StorageModePrivate` VRAM.
#[derive(Debug)]
struct StagingPool {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    buffers: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    total_pooled_bytes: usize,
}

impl StagingPool {
    fn new(device: Retained<ProtocolObject<dyn MTLDevice>>) -> Self {
        Self {
            device,
            buffers: Vec::new(),
            total_pooled_bytes: 0,
        }
    }

    fn acquire(&mut self, min_bytes: usize) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, IoError> {
        let needed = min_bytes.max(1);
        let mut best_idx: Option<usize> = None;
        let mut best_len = usize::MAX;
        for (i, buf) in self.buffers.iter().enumerate() {
            let len = buf.length();
            if len >= needed && len < best_len {
                best_idx = Some(i);
                best_len = len;
            }
        }
        if let Some(idx) = best_idx {
            let buf = self.buffers.swap_remove(idx);
            self.total_pooled_bytes = self.total_pooled_bytes.saturating_sub(buf.length());
            return Ok(buf);
        }

        let max_buf = (*self.device).maxBufferLength();
        if needed > max_buf {
            return Err(IoError::Unknown {
                description: format!(
                    "staging buffer request ({needed} bytes) exceeds device maxBufferLength ({max_buf} bytes)"
                ),
                backtrace: cubecl_environment::backtrace::BackTrace::capture(),
            });
        }

        let alloc_len = needed
            .max(MIN_STAGING_BYTES)
            .checked_next_power_of_two()
            .unwrap_or(max_buf)
            .min(max_buf);

        (*self.device)
            .newBufferWithLength_options(alloc_len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| IoError::Unknown {
                description: format!("Failed to allocate Metal staging buffer of size {alloc_len}"),
                backtrace: cubecl_environment::backtrace::BackTrace::capture(),
            })
    }

    fn release(&mut self, buf: Retained<ProtocolObject<dyn MTLBuffer>>) {
        let len = buf.length();
        if len > MAX_POOLED_STAGING_BYTES
            || self.buffers.len() >= MAX_POOLED_STAGING_BUFFERS
            || self.total_pooled_bytes.saturating_add(len) > MAX_POOLED_TOTAL_BYTES
        {
            return;
        }
        self.total_pooled_bytes += len;
        self.buffers.push(buf);
    }

    fn clear(&mut self) {
        self.buffers.clear();
        self.total_pooled_bytes = 0;
    }
}

/// Collapse pitched row-major geometry to `(rows, width_bytes, pitch_bytes)`.
/// Contiguous tensors collapse to `(1, total_bytes, total_bytes)`.
fn pitched_geometry(shape: &[usize], strides: &[usize], elem_size: usize) -> (usize, usize, usize) {
    let total = shape.iter().product::<usize>() * elem_size;
    if total == 0 {
        return (0, 0, 0);
    }
    let rank = shape.len();
    if rank <= 1 {
        return (1, total, total);
    }
    let width = shape[rank - 1] * elem_size;
    let rows = shape[..rank - 1].iter().product::<usize>();
    let pitch = strides[rank - 2] * elem_size;
    if pitch == width {
        (1, total, total)
    } else {
        (rows, width, pitch)
    }
}

/// Metal compute server.
#[derive(Debug)]
pub struct MetalServer {
    context: MetalContext,
    streams: MultiStream<MetalStreamBackend>,
    pub(crate) utilities: Arc<ServerUtilities>,
    timestamps: TimestampProfiler,
    has_unified_memory: bool,
    staging_pool: StagingPool,
}

impl MetalServer {
    pub fn new(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        mem_props: cubecl_ir::MemoryDeviceProperties,
        mem_config: MemoryConfiguration,
        utilities: Arc<ServerUtilities>,
    ) -> Self {
        let logger = utilities.logger.clone();
        let has_unified_memory = (*device).hasUnifiedMemory();

        let mut compilation_options = cubecl_cpp::shared::CompilationOptions::default();
        compilation_options.warp_size = utilities.properties.hardware.plane_size_max as usize;
        // Metal honors per-op fast math via the `fast::` namespace (MSL 3+).
        compilation_options.supports_features.fast_math = true;
        let context = MetalContext::new(device.clone(), compilation_options);
        let staging_pool = StagingPool::new(device.clone());

        let backend = MetalStreamBackend::new(device, mem_props, mem_config, logger.clone());

        let config = {
            use cubecl_server::config::RuntimeConfig;
            cubecl_server::config::CubeClRuntimeConfig::get()
        };
        let max_streams = config.streaming.max_streams;

        Self {
            context,
            streams: MultiStream::new(logger, backend, max_streams),
            utilities,
            timestamps: TimestampProfiler::default(),
            has_unified_memory,
            staging_pool,
        }
    }
}

// SAFETY: Only accessed from the server thread. GPU work is serialized through command queue ordering.
unsafe impl Send for MetalServer {}

/// Resolves a binding's GPU resource from its origin stream ([`Binding::stream`]),
/// not the stream issuing work. Each stream owns its own `memory_management`, so a
/// buffer only lives in its origin's manager.
fn resolve_origin_resource(
    resolved: &mut ResolvedStreams<'_, MetalStreamBackend>,
    binding: &BufferBinding,
) -> Result<(MetalBufferHandle, u64), IoError> {
    let stream = resolved.get(&binding.stream);

    let mut storage_handle = stream
        .memory_management
        .get_storage(binding.memory.clone())?;
    if let Some(offset) = binding.offset_start {
        storage_handle = storage_handle.offset_start(offset);
    }
    if let Some(offset) = binding.offset_end {
        storage_handle = storage_handle.offset_end(offset);
    }

    let offset = storage_handle.offset();
    let resource = stream.memory_management.storage().get(&storage_handle)?;

    Ok((resource, offset))
}

/// Reads a pitched row-major buffer into packed bytes. `can_read_tensor` keeps the pitch at
/// the row level, so the copy collapses to 2D: a contiguous inner row, `pitch` bytes apart.
fn read_pitched(src: *const u8, shape: &[usize], strides: &[usize], elem_size: usize) -> Vec<u8> {
    let rank = shape.len();
    let total = shape.iter().product::<usize>() * elem_size;
    if rank <= 1 {
        return unsafe { std::slice::from_raw_parts(src, total) }.to_vec();
    }

    let width = shape[rank - 1] * elem_size;
    let rows = shape[..rank - 1].iter().product::<usize>();
    let pitch = strides[rank - 2] * elem_size;

    let mut out = vec![0u8; rows * width];
    for row in 0..rows {
        let src_row = unsafe { std::slice::from_raw_parts(src.add(row * pitch), width) };
        out[row * width..(row + 1) * width].copy_from_slice(src_row);
    }
    out
}

/// Writes packed bytes into a pitched row-major buffer — the inverse of [`read_pitched`].
fn write_pitched(dst: *mut u8, data: &[u8], shape: &[usize], strides: &[usize], elem_size: usize) {
    let rank = shape.len();
    if rank <= 1 {
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len()) };
        return;
    }

    let width = shape[rank - 1] * elem_size;
    let rows = shape[..rank - 1].iter().product::<usize>();
    let pitch = strides[rank - 2] * elem_size;

    for row in 0..rows {
        let src_row = &data[row * width..(row + 1) * width];
        unsafe { std::ptr::copy_nonoverlapping(src_row.as_ptr(), dst.add(row * pitch), width) };
    }
}

impl MetalServer {
    /// Mark every open profile invalid: a failure inside a profiling window
    /// invalidates the measurement. A no-op with no profile open.
    fn profile_failure(&mut self, error: &ServerError) {
        self.timestamps.failure(error);
    }
}

impl ServerCommunication for MetalServer {}

impl WriteScoped for MetalServer {
    type Streams = MultiStream<MetalStreamBackend>;

    fn write_streams(&mut self) -> &mut Self::Streams {
        &mut self.streams
    }

    fn on_failure(&mut self, _stream: StreamId, error: &ServerError) {
        // Measured per device on this backend, so the scope's stream does not
        // narrow which measurement a failure invalidates.
        self.profile_failure(error);
    }
}

impl Server for MetalServer {
    fn logger(&self) -> Arc<ServerLogger> {
        self.utilities.logger.clone()
    }

    fn utilities(&self) -> Arc<ServerUtilities> {
        self.utilities.clone()
    }

    fn staging(
        &mut self,
        _sizes: &[usize],
        _stream_id: StreamId,
    ) -> Result<Vec<Bytes>, ServerError> {
        // Unnecessary: shared storage gives direct CPU access to GPU buffers.
        Err(IoError::UnsupportedIoOperation {
            backtrace: cubecl_environment::backtrace::BackTrace::capture(),
        }
        .into())
    }

    fn initialize_memory(
        &mut self,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        let mut resolved = self
            .streams
            .resolve(stream_id, std::iter::empty())
            .expect("creating a Metal stream never fails");
        let cursor = resolved.cursor;
        Relocating(&mut resolved).relocate_when_wanted();
        let (stream, failures) = resolved.current_and_failures();
        let allocated = stream
            .memory_management
            .reserve(size, PageUpdate::Allow, failures)
            .and_then(|reserved| {
                stream
                    .memory_management
                    .bind(reserved, memory.clone(), cursor, failures)
            });
        if let Err(err) = allocated {
            // Nothing to allocate: the buffer carries the error instead.
            let err = ServerError::from(err);
            failures.fail_unallocated(&memory, err.clone());
            return Err(err);
        }
        Ok(())
    }

    fn read(
        &mut self,
        descriptors: Vec<CopyDescriptor>,
        stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        // Buffers another stream wrote are only as good as the work that wrote
        // them; see `FailureStore::ensure_written`.
        if let Err(err) = self
            .streams
            .ensure_written(descriptors.iter().map(|d| &d.handle))
        {
            return Box::pin(async move { Err(err) });
        }

        if self.has_unified_memory {
            let mut resolved = self
                .streams
                .resolve(stream_id, descriptors.iter().map(|d| &d.handle))
                .expect("creating a Metal stream never fails");

            // Flush, wait, then read directly from shared memory.
            let (stream, failures) = resolved.current_and_failures();
            let event = MetalStreamBackend::flush(stream, failures);

            if let Err(e) = MetalStreamBackend::wait_event_sync(event) {
                return Box::pin(async move { Err(e) });
            }

            let results: Result<Vec<_>, ServerError> = descriptors
                .iter()
                .map(|descriptor| {
                    let (resource, offset) =
                        resolve_origin_resource(&mut resolved, &descriptor.handle)
                            .map_err(ServerError::from)?;

                    let buffer = resource.inner();
                    let protocol_obj: &ProtocolObject<dyn MTLBuffer> = buffer.as_ref();
                    let base_ptr = protocol_obj.contents().as_ptr() as *const u8;
                    let src_ptr = unsafe { base_ptr.add(offset as usize) };
                    let bytes = read_pitched(
                        src_ptr,
                        &descriptor.shape,
                        &descriptor.strides,
                        descriptor.elem_size,
                    );

                    Ok(Bytes::from_bytes_vec(bytes))
                })
                .collect();

            return Box::pin(async move { results });
        }

        // Discrete GPU path: blit from StorageModePrivate HBM2 into pooled shared staging.
        let (queue, event, resolved_items) = {
            let mut resolved = self
                .streams
                .resolve(stream_id, descriptors.iter().map(|d| &d.handle))
                .expect("creating a Metal stream never fails");

            let mut items = Vec::with_capacity(descriptors.len());
            for descriptor in &descriptors {
                match resolve_origin_resource(&mut resolved, &descriptor.handle) {
                    Ok((resource, offset)) => {
                        let (rows, width, pitch) = pitched_geometry(
                            &descriptor.shape,
                            &descriptor.strides,
                            descriptor.elem_size,
                        );
                        items.push((resource, offset as usize, rows, width, pitch));
                    }
                    Err(err) => {
                        let err = ServerError::from(err);
                        return Box::pin(async move { Err(err) });
                    }
                }
            }

            let (stream, failures) = resolved.current_and_failures();
            let queue = stream.queue.clone();
            let event = MetalStreamBackend::flush(stream, failures);
            (queue, event, items)
        };

        let total_non_empty: usize = resolved_items
            .iter()
            .map(|&(_, _, rows, width, _)| rows * width)
            .sum();

        if total_non_empty == 0 {
            if let Err(e) = MetalStreamBackend::wait_event_sync(event) {
                return Box::pin(async move { Err(e) });
            }
            let empty = descriptors
                .iter()
                .map(|_| Bytes::from_bytes_vec(Vec::new()))
                .collect();
            return Box::pin(async move { Ok(empty) });
        }

        // Partition multi-descriptor readbacks so pooled staging stays bounded and
        // multi-tensor batches whose sum exceeds maxBufferLength still succeed.
        let read_result: Result<Vec<Bytes>, ServerError> = (|| {
            let mut out = Vec::with_capacity(resolved_items.len());
            let mut event_opt = Some(event);
            let mut idx = 0usize;

            while idx < resolved_items.len() {
                let mut chunk_offsets: Vec<(usize, usize, usize)> = Vec::new();
                let mut chunk_bytes = 0usize;

                while idx < resolved_items.len() {
                    let (_, _, rows, width, _) = resolved_items[idx];
                    let len = rows * width;
                    let aligned_off = chunk_bytes.next_multiple_of(256);
                    let next_bytes = aligned_off.saturating_add(len);
                    if !chunk_offsets.is_empty() && next_bytes > MAX_POOLED_STAGING_BYTES {
                        break;
                    }
                    chunk_offsets.push((idx, aligned_off, len));
                    chunk_bytes = next_bytes;
                    idx += 1;
                }

                if chunk_bytes == 0 {
                    for _ in 0..chunk_offsets.len() {
                        out.push(Bytes::from_bytes_vec(Vec::new()));
                    }
                    continue;
                }

                let staging = self
                    .staging_pool
                    .acquire(chunk_bytes)
                    .map_err(ServerError::Io)?;

                let blit_res: Result<(), ServerError> = (|| {
                    let cmd_buf = queue.commandBuffer().ok_or_else(|| ServerError::Generic {
                        reason: "Metal refused a command buffer for readback blit".into(),
                        backtrace: cubecl_environment::backtrace::BackTrace::capture(),
                    })?;
                    let blit = cmd_buf
                        .blitCommandEncoder()
                        .ok_or_else(|| ServerError::Generic {
                            reason: "Metal refused a blit encoder for readback".into(),
                            backtrace: cubecl_environment::backtrace::BackTrace::capture(),
                        })?;

                    let dst_buf: &ProtocolObject<dyn MTLBuffer> = staging.as_ref();
                    for &(item_idx, stg_off, len) in &chunk_offsets {
                        if len == 0 {
                            continue;
                        }
                        let (resource, offset, rows, width, pitch) = &resolved_items[item_idx];
                        let src_buf: &ProtocolObject<dyn MTLBuffer> = resource.inner().as_ref();
                        if *rows == 1 {
                            unsafe {
                                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                                    src_buf, *offset, dst_buf, stg_off, len,
                                );
                            }
                        } else {
                            for row in 0..*rows {
                                unsafe {
                                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                                        src_buf,
                                        *offset + row * *pitch,
                                        dst_buf,
                                        stg_off + row * *width,
                                        *width,
                                    );
                                }
                            }
                        }
                    }

                    blit.endEncoding();
                    cmd_buf.commit();
                    cmd_buf.waitUntilCompleted();

                    // Check compute fault first so upstream error attribution stays intact.
                    if let Some(ev) = event_opt.take() {
                        MetalStreamBackend::wait_event_sync(ev)?;
                    }

                    if cmd_buf.status() == MTLCommandBufferStatus::Error {
                        let reason = match cmd_buf.error() {
                            Some(err) => {
                                format!("Metal readback blit failed: {}", err.localizedDescription())
                            }
                            None => "Metal readback blit failed".to_string(),
                        };
                        return Err(ServerError::Generic {
                            reason,
                            backtrace: cubecl_environment::backtrace::BackTrace::capture(),
                        });
                    }

                    let base_ptr = staging.contents().as_ptr() as *const u8;
                    for &(_, stg_off, len) in &chunk_offsets {
                        let slice =
                            unsafe { std::slice::from_raw_parts(base_ptr.add(stg_off), len) };
                        out.push(Bytes::from_bytes_vec(slice.to_vec()));
                    }
                    Ok(())
                })();

                self.staging_pool.release(staging);
                blit_res?;
            }

            if let Some(ev) = event_opt.take() {
                MetalStreamBackend::wait_event_sync(ev)?;
            }
            Ok(out)
        })();

        Box::pin(async move { read_result })
    }

    fn write(&mut self, descriptors: Vec<(CopyDescriptor, Bytes)>, stream_id: StreamId) {
        let mut resolved = self
            .streams
            .resolve(stream_id, descriptors.iter().map(|(d, _)| &d.handle))
            .expect("creating a Metal stream never fails");

        let (stream, failures) = resolved.current_and_failures();
        let event = MetalStreamBackend::flush(stream, failures);
        if let Err(err) = MetalStreamBackend::wait_event_sync(event) {
            core::mem::drop(resolved);
            // Nothing is copied, so every destination this call was given is
            // left as it was - taint them, or a read of one on another
            // logical stream finds no failure to fail on and copies stale
            // bytes.
            let mut written = self.write_set();
            written.extend(descriptors.iter().map(|(desc, _)| desc.handle.clone()));
            failed_writing(self, stream_id, written, err);
            return;
        }
        core::mem::drop(resolved);

        for (descriptor, data) in descriptors {
            // Each copy runs in its own scope over its destination: the copy
            // fills it, which is what releases an earlier failure's hold on
            // it - a caller recovers by writing from the host as much as by
            // relaunching - and a failure leaves it as it was, which is what
            // a later read of it has to fail on.
            let mut written = self.write_set();
            written.push(descriptor.handle.clone());
            ExecuteScope::over(self, stream_id, written).execute(|server| {
                let (resource, offset, queue) = {
                    let mut resolved = server
                        .streams
                        .resolve(stream_id, [&descriptor.handle].into_iter())
                        .expect("creating a Metal stream never fails");
                    let (resource, offset) =
                        resolve_origin_resource(&mut resolved, &descriptor.handle)
                            .map_err(ServerError::Io)?;
                    let queue = resolved.current().queue.clone();
                    (resource, offset, queue)
                };

                if server.has_unified_memory {
                    let buffer = resource.inner();
                    let protocol_obj: &ProtocolObject<dyn MTLBuffer> = buffer.as_ref();
                    let base_ptr = protocol_obj.contents().as_ptr() as *mut u8;
                    let dst_ptr = unsafe { base_ptr.add(offset as usize) };

                    write_pitched(
                        dst_ptr,
                        &data,
                        &descriptor.shape,
                        &descriptor.strides,
                        descriptor.elem_size,
                    );
                    return Ok(());
                }

                // Discrete GPU path: stage host bytes in shared buffer and blit to private VRAM.
                let (rows, width, pitch) =
                    pitched_geometry(&descriptor.shape, &descriptor.strides, descriptor.elem_size);
                let total = rows * width;
                if total == 0 {
                    return Ok(());
                }
                if data.len() < total {
                    return Err(ServerError::Io(IoError::Unknown {
                        description: format!(
                            "write buffer too short: {} bytes < expected {} bytes",
                            data.len(),
                            total
                        ),
                        backtrace: cubecl_environment::backtrace::BackTrace::capture(),
                    }));
                }

                let staging = server
                    .staging_pool
                    .acquire(total)
                    .map_err(ServerError::Io)?;

                let blit_res: Result<(), ServerError> = (|| {
                    let stg_ptr = staging.contents().as_ptr() as *mut u8;
                    unsafe {
                        std::ptr::copy_nonoverlapping(data.as_ptr(), stg_ptr, total);
                    }

                    let cmd_buf = queue.commandBuffer().ok_or_else(|| ServerError::Generic {
                        reason: "Metal refused a command buffer for upload blit".into(),
                        backtrace: cubecl_environment::backtrace::BackTrace::capture(),
                    })?;
                    let blit = cmd_buf
                        .blitCommandEncoder()
                        .ok_or_else(|| ServerError::Generic {
                            reason: "Metal refused a blit encoder for upload".into(),
                            backtrace: cubecl_environment::backtrace::BackTrace::capture(),
                        })?;

                    let src_buf: &ProtocolObject<dyn MTLBuffer> = staging.as_ref();
                    let dst_buf: &ProtocolObject<dyn MTLBuffer> = resource.inner().as_ref();
                    let dst_off = offset as usize;
                    if rows == 1 {
                        unsafe {
                            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                                src_buf, 0, dst_buf, dst_off, total,
                            );
                        }
                    } else {
                        for row in 0..rows {
                            unsafe {
                                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                                    src_buf,
                                    row * width,
                                    dst_buf,
                                    dst_off + row * pitch,
                                    width,
                                );
                            }
                        }
                    }

                    blit.endEncoding();
                    cmd_buf.commit();
                    cmd_buf.waitUntilCompleted();

                    if cmd_buf.status() == MTLCommandBufferStatus::Error {
                        let reason = match cmd_buf.error() {
                            Some(err) => {
                                format!("Metal upload blit failed: {}", err.localizedDescription())
                            }
                            None => "Metal upload blit failed".to_string(),
                        };
                        return Err(ServerError::Generic {
                            reason,
                            backtrace: cubecl_environment::backtrace::BackTrace::capture(),
                        });
                    }
                    Ok(())
                })();

                server.staging_pool.release(staging);
                blit_res
            });
        }
    }

    unsafe fn launch(
        &mut self,
        kernel: Box<dyn CubeKernel>,
        count: CubeCount,
        bindings: KernelArguments,
        stream_id: StreamId,
        launch_mode: LaunchMode,
    ) {
        use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLDevice, MTLResourceOptions};

        // Compilation comes first — memoized, so a launch after the first
        // pays a map lookup — because the write scope stages what the
        // compiled kernel says it writes. A kernel that fails to compile has
        // no IR and no compiled answer, so the caller's declared IO decides:
        // only the declared outputs are left carrying the failure, never the
        // buffers the kernel was only going to read — tainting those would
        // refuse every later launch that shares them, an autotune sweep
        // above all.
        //
        // A dry run stages none either way. It was never going to write, so a
        // failure in it leaves nothing stale, and tainting its buffers would
        // fail unrelated reads of memory the run deliberately left alone.
        let kernel_id = kernel.id();
        let compiled = (|| {
            cubecl_server::validation::validate_cube_dim(&self.utilities.properties, &kernel_id)?;
            cubecl_server::validation::validate_units(&self.utilities.properties, &kernel_id)?;
            self.context.compile_kernel(
                &kernel_id,
                kernel,
                self.utilities.properties.hardware.max_shared_memory_size,
                self.utilities.logger.clone(),
            )
        })();
        let compiled = match compiled {
            Ok(compiled) => compiled,
            Err(err) => {
                if !launch_mode.is_skipped() {
                    let mut written = self.write_set();
                    written.extend(bindings.buffers_written(None).cloned());
                    failed_writing(self, stream_id, written, ServerError::Launch(err));
                } else {
                    self.profile_failure(&ServerError::Launch(err));
                }
                return;
            }
        };
        if launch_mode.is_skipped() {
            return;
        }
        let io = compiled.io.clone();

        // The scope claims what the launch writes until the body proves the
        // work enqueued, so a failure — or a panic — anywhere in it leaves a
        // read of those buffers failing on the error rather than copying
        // bytes nothing wrote. An input that already carries a failure skips
        // the launch instead, and the scope settles that too.
        let mut written = self.write_set();
        written.extend(bindings.buffers_written(io.as_deref()).cloned());
        // A dynamic count travels outside `resources`, so `buffers_read`
        // never names it — yet the dispatch reads it as its grid dimensions,
        // which is exactly the garbage-as-cube-count read the skip exists to
        // prevent.
        let count_read = match &count {
            CubeCount::Dynamic(binding) => Some(binding),
            CubeCount::Static(..) => None,
        };
        ExecuteScope::launching(
            self,
            kernel_id,
            stream_id,
            bindings.buffers_read(io.as_deref()).chain(count_read),
            written,
        )
        .execute(|server| {
            let dispatch_info = match count {
                CubeCount::Static(x, y, z) => DispatchInfo::Static(x, y, z),
                CubeCount::Dynamic(binding) => DispatchInfo::Dynamic(binding),
            };

            // Resolve every binding (including the dynamic count) so the current stream
            // waits on each binding's origin stream before dispatching.
            let mut resolved = server.streams.resolve(
                stream_id,
                bindings
                    .resources
                    .iter()
                    .map(|res| match res {
                        KernelResource::Buffer(binding) => binding,
                        KernelResource::TensorMap(_) => {
                            panic!("Tensor maps not supported on Metal")
                        }
                    })
                    .chain(match &dispatch_info {
                        DispatchInfo::Dynamic(binding) => Some(binding),
                        DispatchInfo::Static(..) => None,
                    }),
            )
            .expect("creating a Metal stream never fails");

            let mut resources = Vec::with_capacity(bindings.resources.len());
            let mut total_buffer_bytes: usize = 0;
            for binding in bindings.resources.iter() {
                let binding = match binding {
                    KernelResource::Buffer(binding) => binding,
                    KernelResource::TensorMap(_) => {
                        panic!("Tensor maps not supported on Metal")
                    }
                };
                let (resource, offset) = resolve_origin_resource(&mut resolved, binding)
                    .map_err(ServerError::Io)?;

                total_buffer_bytes += binding.size_in_used() as usize;

                resources.push((resource, offset));
            }

            // The indirect count buffer is read GPU-side, so it too comes from its origin stream.
            let indirect_buffer_info = match &dispatch_info {
                DispatchInfo::Dynamic(binding) => Some(
                    resolve_origin_resource(&mut resolved, binding).map_err(ServerError::Io)?,
                ),
                _ => None,
            };

            // Work is issued on the current stream; resources above came from their origins.
            let (stream, failures) = resolved.current_and_failures();

            let device = stream.device.clone();
            let active = stream.get_or_create_encoder();
            let encoder = &active.encoder;

            (*encoder).setComputePipelineState(&compiled.pipeline);

            for (index, (resource, offset)) in resources.iter().enumerate() {
                let buffer: &ProtocolObject<dyn MTLBuffer> = resource.inner().as_ref();
                unsafe {
                    (*encoder).setBuffer_offset_atIndex(Some(buffer), *offset as usize, index);
                }
            }

            let buffer_index = resources.len();

            if !bindings.info.data.is_empty() {
                let info_bytes: &[u8] = bytemuck::cast_slice(&bindings.info.data);
                if info_bytes.len() <= 4096 {
                    use std::ptr::NonNull;
                    unsafe {
                        (*encoder).setBytes_length_atIndex(
                            NonNull::new(info_bytes.as_ptr() as *mut _).unwrap(),
                            info_bytes.len(),
                            buffer_index,
                        );
                    }
                } else {
                    use std::ptr::NonNull;
                    let info_buffer = unsafe {
                        (*device).newBufferWithBytes_length_options(
                            NonNull::new(info_bytes.as_ptr() as *mut _).unwrap(),
                            info_bytes.len(),
                            MTLResourceOptions::StorageModeShared,
                        )
                    };
                    match info_buffer {
                        Some(buf) => {
                            unsafe {
                                (*encoder).setBuffer_offset_atIndex(Some(&buf), 0, buffer_index);
                            }
                            active.temporaries.push(buf);
                        }
                        None => {
                            return Err(ServerError::Generic {
                                reason: format!(
                                    "failed to allocate a {} B Metal buffer for the kernel's \
                                     metadata",
                                    info_bytes.len()
                                ),
                                backtrace: cubecl_environment::backtrace::BackTrace::capture(),
                            });
                        }
                    }
                }
            }

            let cube_dim = compiled.cube_dim;
            let threads_per_threadgroup = objc2_metal::MTLSize {
                width: cube_dim.x as usize,
                height: cube_dim.y as usize,
                depth: cube_dim.z as usize,
            };

            match dispatch_info {
                DispatchInfo::Static(grid_x, grid_y, grid_z) => {
                    let threadgroups = objc2_metal::MTLSize {
                        width: grid_x as usize,
                        height: grid_y as usize,
                        depth: grid_z as usize,
                    };

                    (*encoder).dispatchThreadgroups_threadsPerThreadgroup(
                        threadgroups,
                        threads_per_threadgroup,
                    );
                }
                DispatchInfo::Dynamic(_) => {
                    let (resource, offset) = indirect_buffer_info.unwrap();
                    let buffer: &ProtocolObject<dyn MTLBuffer> = resource.inner().as_ref();

                    unsafe {
                        (*encoder)
                            .dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                                buffer,
                                offset as usize,
                                threads_per_threadgroup,
                            );
                    }
                }
            }

            stream.batch_ops += 1;
            stream.batch_bytes += total_buffer_bytes;

            let needs_flush = stream.batch_ops > stream.max_ops_per_batch
                || (stream.batch_bytes >> 20) > stream.max_mb_per_batch;

            if needs_flush {
                MetalStreamBackend::flush(stream, failures);
            }

            Ok(())
        });
    }

    fn sync(
        &mut self,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        // The claim check a read would have made, without the read; claims
        // are set at enqueue time, so they are already in place.
        if let Err(err) = self.streams.ensure_written(handles.iter()) {
            return Box::pin(async move { Err(err) });
        }
        let mut resolved = self
            .streams
            .resolve(stream_id, std::iter::empty())
            .expect("creating a Metal stream never fails");
        let (stream, failures) = resolved.current_and_failures();
        let fence = MetalStreamBackend::flush(stream, failures);

        Box::pin(async move { MetalStreamBackend::wait_event_sync(fence) })
    }

    fn check(
        &mut self,
        handles: Vec<BufferBinding>,
        _stream_id: StreamId,
    ) -> Result<(), ServerError> {
        self.streams.ensure_written(handles.iter())
    }

    fn flush(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        // A flush reports nothing: a failure lives on the buffers the work
        // left unwritten, and a read of one of them is what surfaces it.
        let mut resolved = self
            .streams
            .resolve(stream_id, std::iter::empty())
            .expect("creating a Metal stream never fails");
        let (stream, failures) = resolved.current_and_failures();
        MetalStreamBackend::flush(stream, failures);
        Ok(())
    }

    fn start_profile(&mut self, stream_id: StreamId) -> Result<ProfilingToken, ServerError> {
        // Drain prior work so the window only contains command buffers committed from here on.
        if let Err(err) = cubecl_environment::future::block_on(self.sync(Vec::new(), stream_id)) {
            log::warn!("{err}");
        }
        // Begin collecting this window's work-bearing command buffers on the stream.
        self.streams
            .resolve(stream_id, std::iter::empty())
            .expect("creating a Metal stream never fails")
            .current()
            .profiling = Some(Vec::new());
        Ok(self.timestamps.start())
    }

    fn end_profile(
        &mut self,
        stream_id: StreamId,
        token: ProfilingToken,
    ) -> Result<ProfileDuration, ProfileError> {
        // Flush the final encoder and wait for GPU completion so timestamps are valid.
        if let Err(err) = cubecl_environment::future::block_on(self.sync(Vec::new(), stream_id)) {
            // Drop any collected buffers so a retry can't accumulate stale work.
            self.streams
                .resolve(stream_id, std::iter::empty())
                .expect("creating a Metal stream never fails")
                .current()
                .profiling = None;
            self.timestamps.failure(&err);
        }

        // The collector disarms whatever the token says below: left armed, it
        // would retain every later flush's command buffer until the next
        // start_profile — and a failed profile is exactly when the token
        // errors, since a failure anywhere in the window lands in it.
        let buffers = self
            .streams
            .resolve(stream_id, std::iter::empty())
            .expect("creating a Metal stream never fails")
            .current()
            .profiling
            .take()
            .unwrap_or_default();

        // Clear the token (propagates any recorded profiling error). Its system-time result
        // is discarded in favor of GPU timestamps below.
        self.timestamps.stop(token)?;

        // `sync()` waits on the stream's shared event, which can be signaled slightly before
        // a command buffer reaches `Completed` status. `GPUStartTime`/`GPUEndTime` are only
        // valid once completed, so wait explicitly before reading them.
        for buffer in &buffers {
            buffer.waitUntilCompleted();
        }

        // GPU wall-time of the window: latest end minus earliest start across the
        // work-bearing command buffers. Empty window => zero, still device-timed.
        let mut start_s = f64::INFINITY;
        let mut end_s = f64::NEG_INFINITY;
        for buffer in &buffers {
            start_s = start_s.min(buffer.GPUStartTime());
            end_s = end_s.max(buffer.GPUEndTime());
        }

        let span = if buffers.is_empty() {
            Duration::ZERO
        } else if !start_s.is_finite() || !end_s.is_finite() {
            log::warn!(
                "Metal device profiling read non-finite GPU timestamps (start={start_s}, end={end_s}); reporting zero"
            );
            Duration::ZERO
        } else {
            Duration::from_secs_f64((end_s - start_s).max(0.0))
        };

        let base = Instant::now();
        let ticks = ProfileTicks::from_start_end(base, base + span);
        Ok(ProfileDuration::new_device_time(async move { ticks }))
    }

    fn abandon_profile(&mut self, stream_id: StreamId, token: ProfilingToken) {
        // Disarm the collector and drop what it has retained: left armed it
        // would hold every later flush's command buffers until the next
        // `start_profile`. No sync, which is the whole difference from
        // `end_profile`: nothing is going to read these timestamps.
        self.streams
            .resolve(stream_id, std::iter::empty())
            .expect("creating a Metal stream never fails")
            .current()
            .profiling = None;
        self.timestamps.abandon(token);
    }

    fn memory_report(
        &mut self,
        stream_id: StreamId,
    ) -> Option<cubecl_server::memory_management::StreamMemoryReport> {
        let mut resolved = self
            .streams
            .resolve(stream_id, std::iter::empty())
            .expect("creating a Metal stream never fails");
        Some(cubecl_server::memory_management::StreamMemoryReport {
            stream: stream_id,
            pools: resolved.current().memory_management.memory_report(),
            auxiliary: Vec::new(),
        })
    }

    fn memory_cleanup(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.staging_pool.clear();
        let mut resolved = self
            .streams
            .resolve(stream_id, std::iter::empty())
            .expect("creating a Metal stream never fails");
        Relocating(&mut resolved).reclaim()
    }

    fn allocation_mode(
        &mut self,
        mode: cubecl_server::memory_management::MemoryAllocationMode,
        stream_id: StreamId,
    ) {
        let mut resolved = self
            .streams
            .resolve(stream_id, std::iter::empty())
            .expect("creating a Metal stream never fails");
        resolved.current().memory_management.mode(mode);
    }
}

/// A command's streams, as relocating the current stream's memory needs them.
struct Relocating<'r, 'a>(&'r mut ResolvedStreams<'a, MetalStreamBackend>);

impl RelocatingStreams for Relocating<'_, '_> {
    /// Never: Metal records no graphs.
    fn recording(&mut self) -> bool {
        false
    }

    fn has_outdated(&mut self) -> bool {
        self.0.current().memory_management.has_outdated()
    }

    fn relocation_need(&mut self) -> RelocationNeed {
        self.0.current().memory_management.relocation_need()
    }

    fn bytes_allocated(&mut self) -> u64 {
        self.0
            .all()
            .map(|stream| stream.memory_management.bytes_allocated())
            .sum()
    }

    /// Commit every stream's open batch and wait for everything it submitted.
    fn finish(&mut self) {
        for stream in self.0.all() {
            stream.finish();
        }
    }

    fn cleanup_memory(&mut self) {
        let (stream, failures) = self.0.current_and_failures();
        stream
            .memory_management
            .cleanup(Cleanup::Explicit, failures);
    }

    fn relocate_memory(&mut self, reason: RelocationReason) {
        let (stream, failures) = self.0.current_and_failures();
        stream.relocate(reason, failures);
    }

    fn device_has_outdated(&mut self) -> bool {
        self.0
            .all()
            .any(|stream| stream.memory_management.has_outdated())
    }

    fn relocate_device_memory(&mut self, reason: RelocationReason) {
        for stream_id in self.0.stream_ids() {
            let (stream, failures) = self.0.get_and_failures(&stream_id);
            if stream.memory_management.has_outdated() {
                stream.relocate(reason, failures);
            }
        }
    }
}

#[cfg(test)]
mod pitched_tests {
    use super::{read_pitched, write_pitched};

    #[test]
    fn pitched_round_trip() {
        // A [2, 3] tensor with a row pitch of 4 (one element of padding per row).
        let shape = [2usize, 3];
        let strides = [4usize, 1];
        let packed = [10u8, 20, 30, 40, 50, 60];

        let mut buffer = vec![0u8; 2 * 4];
        write_pitched(buffer.as_mut_ptr(), &packed, &shape, &strides, 1);
        // Rows land at offsets 0 and 4; the padding bytes (3, 7) stay zero.
        assert_eq!(buffer, [10, 20, 30, 0, 40, 50, 60, 0]);

        let read_back = read_pitched(buffer.as_ptr(), &shape, &strides, 1);
        assert_eq!(read_back, packed);
    }
}

impl ServerStorage for MetalServer {
    type Storage = MetalStorage;

    fn get_resource(
        &mut self,
        binding: BufferBinding,
        stream_id: StreamId,
    ) -> Result<ManagedResource<<MetalStorage as ComputeStorage>::Resource>, ServerError> {
        // The same claim check a read makes: a buffer a failed launch never
        // filled reports the failure rather than handing back a pointer to
        // whatever was there before.
        self.streams.ensure_written([&binding].into_iter())?;
        let mut resolved = self
            .streams
            .resolve(stream_id, std::iter::once(&binding))
            .expect("creating a Metal stream never fails");
        // Resolve from the binding's origin stream; see `resolve_origin_resource`.
        let stream = resolved.get(&binding.stream);

        Ok(stream.memory_management.managed_resource(
            binding.memory,
            binding.offset_start,
            binding.offset_end,
        )?)
    }
}
