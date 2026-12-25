#![cfg(feature = "metal")]

use burn::tensor::{Tensor, TensorData};
use cubecl::device::MetalDevice;
use cubecl::prelude::*;
use cubecl::server::{CopyDescriptor, LaunchError, ResourceLimitError, ServerError};
use cubecl::zspace::{Shape, Strides};

use bellows_train::telemetry::{make_metal_device, probe_device};

const HEADLESS_VEGA_REG_ID: u64 = 0x0000_0001_0000_0c47;

fn headless_metal_client() -> cubecl::client::Client {
    let client = cubecl::Device::Metal(MetalDevice::DiscreteGpu(0)).client();
    let reg = client
        .properties()
        .identity
        .physical
        .as_ref()
        .and_then(|p| p.registry_entry_id)
        .map(|r| r.get());
    assert_eq!(
        reg,
        Some(HEADLESS_VEGA_REG_ID),
        "DiscreteGpu(0) must resolve to headless Vega II 0x0000000100000c47"
    );
    client
}

#[cube(launch_unchecked)]
fn add_one_kernel(input: &[u32], output: &mut [u32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + 1;
    }
}

#[cube(launch_unchecked)]
fn copy_kernel(input: &[u32], output: &mut [u32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS];
    }
}

#[cube(launch)]
fn oversized_smem_kernel(output: &mut [u32], #[comptime] shared_size: usize) {
    let mut shared = Shared::new_slice(shared_size);
    let idx = output[0] as usize;
    shared[idx] = output[0];
    sync_cube();
    output[0] = shared[idx + 1];
}

#[cube(launch_unchecked)]
fn expm1_kernel(input: &[f32], output: &mut [f32]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS].exp_m1();
    }
}

#[test]
#[ignore = "GPU test: run sequentially on headless Vega II 0x0000000100000c47 with --features metal -- --ignored --test-threads=1"]
fn gpu_cubecl_metal_fix1_fix2_properties_on_vega() {
    let dev = make_metal_device(0);
    let info = probe_device(&dev, "metal", Some(0));
    assert_eq!(info.registry_entry_id_dec, Some(HEADLESS_VEGA_REG_ID));
    assert_eq!(info.plane_size_min, Some(64));
    assert_eq!(info.plane_size_max, Some(64));
    assert_eq!(info.cmma_count, Some(0));
}

#[test]
#[ignore = "GPU test: run sequentially on headless Vega II 0x0000000100000c47 with --features metal -- --ignored --test-threads=1"]
fn gpu_cubecl_metal_fix3_storage_private_pitched_empty_and_multibatch_io() {
    let client = headless_metal_client();

    // 1. Empty 0-byte buffer allocation, read, and write
    let empty_handle = client.empty(0);
    let empty_bytes = client
        .read_one(empty_handle)
        .expect("reading 0-byte private buffer must succeed");
    assert!(empty_bytes.is_empty());

    // 2. Odd-byte 1D u8 round-trip (non-multiple-of-4 size: 5 bytes)
    let odd_u8 = vec![0x11u8, 0x22, 0x33, 0x44, 0x55];
    let h_odd = client.create_from_slice(&odd_u8);
    let got_odd = client
        .read_one(h_odd.clone())
        .expect("odd-byte u8 read failed");
    assert_eq!(&*got_odd, odd_u8.as_slice());

    // 3. Pitched 2D u8 round-trip (rows=3, width=5, pitch=7 -> odd offsets & odd lengths!)
    let mut padded_u8 = vec![0xEEu8; 3 * 7];
    let mut pitched_u8_in = Vec::with_capacity(15);
    for r in 0..3 {
        for c in 0..5 {
            let v = (r * 5 + c + 1) as u8;
            padded_u8[r * 7 + c] = v;
            pitched_u8_in.push(v);
        }
    }
    let h_pitched_u8 = client.empty(padded_u8.len());
    client.write(
        &h_pitched_u8,
        cubecl::bytes::Bytes::from_bytes_vec(padded_u8),
    );
    let got_pitched_u8 = client
        .read_tensor(vec![CopyDescriptor::new(
            h_pitched_u8.binding(),
            Shape::from([3, 5]),
            Strides::from([7, 1]),
            1,
        )])
        .expect("pitched 2D u8 read failed");
    assert_eq!(&*got_pitched_u8[0], pitched_u8_in.as_slice());

    // 4. Pitched 3D f32 round-trip (shape [2, 3, 5], strides [24, 8, 1])
    let mut padded_f32 = vec![999.0f32; 2 * 3 * 8];
    let mut pitched_f32_in = Vec::with_capacity(30);
    for d0 in 0..2 {
        for d1 in 0..3 {
            for d2 in 0..5 {
                let idx = (d0 * 3 + d1) * 5 + d2;
                let v = (idx as f32) * 1.25 - 7.5;
                padded_f32[d0 * 24 + d1 * 8 + d2] = v;
                pitched_f32_in.push(v);
            }
        }
    }
    let h_pitched_f32 = client.create_from_slice(f32::as_bytes(&padded_f32));
    let got_pitched_f32 = client
        .read_tensor(vec![CopyDescriptor::new(
            h_pitched_f32.clone().binding(),
            Shape::from([2, 3, 5]),
            Strides::from([24, 8, 1]),
            size_of::<f32>(),
        )])
        .expect("pitched 3D f32 read failed");
    assert_eq!(
        f32::from_bytes(&got_pitched_f32[0]),
        pitched_f32_in.as_slice()
    );

    // 5. Mixed multi-descriptor batched read (empty + odd u8 + pitched 3D f32)
    let empty_handle_2 = client.empty(0);
    let multi = client
        .read_tensor(vec![
            CopyDescriptor::new(
                empty_handle_2.binding(),
                Shape::from([0]),
                Strides::from([1]),
                4,
            ),
            CopyDescriptor::new(h_odd.binding(), Shape::from([5]), Strides::from([1]), 1),
            CopyDescriptor::new(
                h_pitched_f32.clone().binding(),
                Shape::from([2, 3, 5]),
                Strides::from([24, 8, 1]),
                size_of::<f32>(),
            ),
        ])
        .expect("mixed multi-descriptor read failed");
    assert_eq!(multi.len(), 3);
    assert!(multi[0].is_empty());
    assert_eq!(&*multi[1], odd_u8.as_slice());
    assert_eq!(f32::from_bytes(&multi[2]), pitched_f32_in.as_slice());

    // 6. Multi-descriptor read exceeding MAX_POOLED_STAGING_BYTES (64 MiB) exercises chunked blits
    let chunk_elems = 10 * 1024 * 1024; // 40 MiB each -> 2 tensors = 80 MiB > 64 MiB
    let mut big_a = vec![0.0f32; chunk_elems];
    let mut big_b = vec![0.0f32; chunk_elems];
    big_a[0] = 1.5;
    big_a[chunk_elems - 1] = -2.25;
    big_b[0] = 7.75;
    big_b[chunk_elems - 1] = 42.0;
    let h_big_a = client.create_from_slice(f32::as_bytes(&big_a));
    let h_big_b = client.create_from_slice(f32::as_bytes(&big_b));
    let big_reads = client
        .read_tensor(vec![
            CopyDescriptor::new(
                h_big_a.binding(),
                Shape::from([chunk_elems]),
                Strides::from([1]),
                size_of::<f32>(),
            ),
            CopyDescriptor::new(
                h_big_b.binding(),
                Shape::from([chunk_elems]),
                Strides::from([1]),
                size_of::<f32>(),
            ),
        ])
        .expect("chunked >64 MiB multi-descriptor read failed");
    let got_a = f32::from_bytes(&big_reads[0]);
    let got_b = f32::from_bytes(&big_reads[1]);
    assert_eq!(got_a[0], 1.5);
    assert_eq!(got_a[chunk_elems - 1], -2.25);
    assert_eq!(got_b[0], 7.75);
    assert_eq!(got_b[chunk_elems - 1], 42.0);

    // 7. Memory cleanup clears pooled staging buffers; subsequent staged reads/writes still work.
    client
        .memory_cleanup()
        .expect("memory_cleanup must succeed");
    let after_cleanup = client.create_from_slice(f32::as_bytes(&[3.5f32, -2.25, 9.0]));
    let got_after = client
        .read_one(after_cleanup)
        .expect("read after memory_cleanup failed");
    assert_eq!(f32::from_bytes(&got_after), &[3.5f32, -2.25, 9.0]);
}

#[test]
#[ignore = "GPU test: run sequentially on headless Vega II 0x0000000100000c47 with --features metal -- --ignored --test-threads=1"]
fn gpu_cubecl_metal_multistream_and_dynamic_dispatch_on_vega() {
    let client = headless_metal_client();

    // 1. Cross-thread binding read on another stream
    let input = {
        let client = client.clone();
        std::thread::spawn(move || client.create_from_slice(u32::as_bytes(&[10, 20, 30, 40])))
            .join()
            .unwrap()
    };
    let output = client.empty(4 * size_of::<u32>());
    unsafe {
        add_one_kernel::launch_unchecked(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(64),
            BufferArg::from_raw_parts(input, 4),
            BufferArg::from_raw_parts(output.clone(), 4),
        );
    }
    let bytes = client.read_one(output).expect("cross-thread read failed");
    assert_eq!(u32::from_bytes(&bytes), &[11, 21, 31, 41]);

    // 2. Iterated cross-thread producer -> consumer + reverse cross-thread readback
    let n = 256usize;
    for iter in 0..50u32 {
        let expected: Vec<u32> = (0..n as u32).map(|i| i.wrapping_add(iter * 7)).collect();
        let input = {
            let client = client.clone();
            let data = expected.clone();
            std::thread::spawn(move || client.create_from_slice(u32::as_bytes(&data)))
                .join()
                .unwrap()
        };
        let output = client.empty(n * size_of::<u32>());
        unsafe {
            copy_kernel::launch_unchecked(
                &client,
                CubeCount::Static(n.div_ceil(64) as u32, 1, 1),
                CubeDim::new_1d(64),
                BufferArg::from_raw_parts(input, n),
                BufferArg::from_raw_parts(output.clone(), n),
            );
        }
        // Read the output from a THIRD thread to exercise cross-stream read() on StorageModePrivate!
        let bytes = {
            let client = client.clone();
            std::thread::spawn(move || client.read_one(output))
                .join()
                .unwrap()
                .expect("cross-stream readback failed")
        };
        assert_eq!(
            u32::from_bytes(&bytes),
            expected.as_slice(),
            "cross-stream mismatch at iter {iter}"
        );
    }

    // 3. Cross-thread dynamic indirect cube count
    let n = 128usize;
    let groups = n.div_ceil(64) as u32;
    for iter in 0..25u32 {
        let data: Vec<u32> = (0..n as u32).map(|i| i.wrapping_add(iter * 13)).collect();
        let (input, count) = {
            let client = client.clone();
            let data = data.clone();
            std::thread::spawn(move || {
                let input = client.create_from_slice(u32::as_bytes(&data));
                let count = client.create_from_slice(u32::as_bytes(&[groups, 1, 1]));
                (input, count)
            })
            .join()
            .unwrap()
        };
        let output = client.empty(n * size_of::<u32>());
        unsafe {
            copy_kernel::launch_unchecked(
                &client,
                CubeCount::Dynamic(count.binding()),
                CubeDim::new_1d(64),
                BufferArg::from_raw_parts(input, n),
                BufferArg::from_raw_parts(output.clone(), n),
            );
        }
        let bytes = client
            .read_one(output)
            .expect("dynamic dispatch read failed");
        assert_eq!(
            u32::from_bytes(&bytes),
            data.as_slice(),
            "dynamic dispatch mismatch at iter {iter}"
        );
    }
}

#[test]
#[ignore = "GPU test: run sequentially on headless Vega II 0x0000000100000c47 with --features metal -- --ignored --test-threads=1"]
fn gpu_cubecl_metal_launch_errors_and_expm1_on_vega() {
    let client = headless_metal_client();

    // 1. Oversized shared memory must surface as LaunchError::TooManyResources on read
    let max = client.properties().hardware.max_shared_memory_size;
    let shared_size = (max + 1).div_ceil(size_of::<u32>());
    let requested_bytes = shared_size * size_of::<u32>();
    let handle = client.create_from_slice(u32::as_bytes(&[0]));
    oversized_smem_kernel::launch(
        &client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(handle.clone(), 1) },
        shared_size,
    );
    client.flush().expect("launch error must not fail flush");
    let err = client
        .read_one(handle)
        .expect_err("read of unwritten buffer must fail");
    let unwrapped = match err {
        ServerError::Several { mut errors, .. } => {
            assert_eq!(errors.len(), 1, "expected 1 error, got: {errors:?}");
            errors.remove(0)
        }
        other => other,
    };
    let ServerError::Unwritten { root, .. } = unwrapped else {
        panic!("expected ServerError::Unwritten, got: {unwrapped}");
    };
    match *root {
        ServerError::Launch(LaunchError::TooManyResources(ResourceLimitError::SharedMemory {
            requested,
            max: reported_max,
            ..
        })) => {
            assert_eq!(requested, requested_bytes);
            assert_eq!(reported_max, max);
        }
        other => panic!("expected SharedMemory resource limit error, got: {other}"),
    }

    // 2. expm1 numerical extreme-input test
    let input = [0.0f32, 1e-7, 10.0, 88.0, 100.0, -100.0];
    let n = input.len();
    let input_handle = client.create_from_slice(f32::as_bytes(&input));
    let output_handle = client.empty(n * size_of::<f32>());
    unsafe {
        expm1_kernel::launch_unchecked(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(n as u32),
            BufferArg::from_raw_parts(input_handle, n),
            BufferArg::from_raw_parts(output_handle.clone(), n),
        );
    }
    let bytes = client.read_one(output_handle).expect("expm1 read failed");
    let actual = f32::from_bytes(&bytes);
    for (i, &x) in input.iter().enumerate() {
        let a = actual[i];
        let expected = x.exp_m1();
        assert!(!a.is_nan(), "expm1({x}) produced NaN");
        if expected.is_infinite() {
            assert!(a.is_infinite() && a.is_sign_positive());
        } else if expected < f32::MAX / 16.0 {
            let rel = (a - expected).abs() / expected.abs().max(1e-7);
            assert!(rel < 1e-5, "expm1({x}) = {a}, expected {expected}");
        }
    }

    // 3. Burn Tensor strided slice roundtrip on native Metal StorageModePrivate
    let burn_dev = make_metal_device(0).without_autodiff();
    let data: Vec<f32> = (0..24).map(|i| i as f32).collect();
    let full = Tensor::<2>::from_data(TensorData::new(data, [4, 6]), &burn_dev);
    let sliced = full.slice([1..3, 2..5]);
    let got = sliced
        .to_data()
        .try_to_vec::<f32>()
        .expect("slice readback");
    assert_eq!(got, vec![8.0, 9.0, 10.0, 14.0, 15.0, 16.0]);
}
