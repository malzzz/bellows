use bellows_ctl::{
    ENVELOPE_VERSION, EnvelopeError, ExpectedTarget, FLAG_COMPACT, FLAG_FINISHED, FLAG_HAS_DRAFT,
    FLAG_HAS_SPEC, FLAG_HAS_Y0, FLAG_HYBRID, FLAG_KV_UNIFIED, FLAG_PARTIAL_ONLY, HostEnvelopeStore,
    LLAMA_STATE_SEQ_FLAGS_COMPACT, LLAMA_STATE_SEQ_FLAGS_NONE, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY,
    LayoutGeometry, RestorePolicy, StateEnvelope, StateEnvelopeHeader, StopReason, TransferReceipt,
    ZERO_DIGEST, compute_token_digest, digest_from_hex, digest_to_hex, sha256_bytes,
};

/// Mirrors `make_fixture()` in `bellows-llama/tests/test-server-component.cpp` verbatim
/// to verify byte-exact C++ <-> Rust binary wire parity.
fn make_canonical_fixture() -> (ExpectedTarget, StateEnvelope) {
    let checkpoint_sha256 = sha256_bytes(b"ckpt-nemochonk-v1");
    let tokenizer_sha256 = sha256_bytes(b"tok-nemochonk-v1");
    let geom = LayoutGeometry {
        arch: "nemochonk".to_string(),
        backend_kind: "metal".to_string(),
        n_layer: 40,
        n_embd: 3072,
        n_head: 24,
        n_head_kv: 4,
        n_embd_k_gqa: 512,
        n_embd_v_gqa: 512,
        n_ctx_train: 131072,
        n_ctx_slot: 16384,
        type_k: 1,
        type_v: 1,
        n_swa: 0,
        n_rs_seq: 0,
        n_state_cells: 5,
        source_tp_width: 4,
        state_flags: LLAMA_STATE_SEQ_FLAGS_NONE,
    };
    let target = ExpectedTarget {
        checkpoint_sha256,
        tokenizer_sha256,
        geometry: geom.clone(),
        is_recurrent: false,
        is_hybrid: true,
        kv_unified: true,
        has_draft: false,
        n_vocab: 131072,
    };
    let mut env = StateEnvelope {
        header: StateEnvelopeHeader {
            version: ENVELOPE_VERSION,
            flags: FLAG_HAS_Y0 | FLAG_HYBRID | FLAG_KV_UNIFIED,
            checkpoint_sha256,
            tokenizer_sha256,
            prompt_token_digest: ZERO_DIGEST,
            all_tokens_digest: ZERO_DIGEST,
            parent_envelope_sha256: ZERO_DIGEST,
            geometry: geom,
            receipt: TransferReceipt {
                session_id: 77,
                branch_id: 1,
                n_prompt_tokens: 4,
                n_decoded_tokens: 2,
                pos_next: 5,
                y0: 60,
                stop_reason: StopReason::None,
                rng_seed: 20261227,
                rng_step: 2,
                sampler_config_sha256: sha256_bytes(b"temp=0.7,top_k=40"),
            },
            payload_sha256: ZERO_DIGEST,
        },
        tokens: vec![10, 20, 30, 40, 50],
        target_state: vec![0xde, 0xad, 0xbe, 0xef, 0x01, 0x02, 0x03, 0x04],
        draft_state: Vec::new(),
        spec_state: Vec::new(),
        rng_state: Vec::new(),
    };
    env.finalize().expect("fixture finalize");
    (target, env)
}

#[test]
fn sha256_nist_vectors_and_hex_roundtrip() {
    assert_eq!(
        digest_to_hex(&sha256_bytes(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        digest_to_hex(&sha256_bytes(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    let parsed =
        digest_from_hex("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
            .expect("valid hex");
    assert_eq!(parsed, sha256_bytes(b"abc"));
    assert!(digest_from_hex("abcd").is_err());
    assert!(digest_from_hex(&"z".repeat(64)).is_err());

    let d1 = compute_token_digest(&[10, 20, 30, 40]);
    let d2 = compute_token_digest(&[10, 20, 30]);
    assert_ne!(d1, d2);
}

#[test]
fn canonical_roundtrip_and_corruption_fail_closed() {
    let (target, mut env) = make_canonical_fixture();
    let bytes = env.to_bytes().expect("serialize");
    assert_eq!(&bytes[0..8], b"BLLWST01");
    assert_eq!(env.to_bytes_validated().expect("validated encode"), bytes);

    let decoded = StateEnvelope::from_bytes(&bytes).expect("deserialize");
    assert_eq!(decoded, env);

    let policy = RestorePolicy {
        expected_prompt_digest: Some(env.header.prompt_token_digest),
        expected_rng_seed: Some(20261227),
        expected_sampler_config: Some(env.header.receipt.sampler_config_sha256),
        ..RestorePolicy::default()
    };
    decoded.validate(&target, &policy).expect("exact validate");

    // Cross-TP allowed by default (ggml_backend_meta gathers/scatters unsharded KV).
    let mut tp2 = target.clone();
    tp2.geometry.source_tp_width = 2;
    decoded.validate(&tp2, &policy).expect("cross-TP allowed");
    let strict_tp = RestorePolicy {
        require_same_tp_width: true,
        ..policy.clone()
    };
    assert!(matches!(
        decoded.validate(&tp2, &strict_tp),
        Err(EnvelopeError::IncompatibleTarget(_))
    ));

    // Bad magic
    let mut bad = bytes.clone();
    bad[0] = b'X';
    assert_eq!(
        StateEnvelope::from_bytes(&bad),
        Err(EnvelopeError::BadMagic)
    );

    // Unsupported version
    let mut bad = bytes.clone();
    bad[8] = 2;
    assert_eq!(
        StateEnvelope::from_bytes(&bad),
        Err(EnvelopeError::UnsupportedVersion(2))
    );

    // Unknown flag bit
    let mut bad = bytes.clone();
    bad[15] = 0x80;
    assert!(matches!(
        StateEnvelope::from_bytes(&bad),
        Err(EnvelopeError::UnknownFlags(_))
    ));

    // Truncated at multiple offsets
    for cut in [0usize, 7, 16, 128, bytes.len() - 1] {
        assert!(
            matches!(
                StateEnvelope::from_bytes(&bytes[..cut]),
                Err(EnvelopeError::Truncated(_)) | Err(EnvelopeError::PayloadChecksumMismatch)
            ),
            "cut={cut} must fail closed"
        );
    }

    // Trailing byte rejected (caught either by payload_sha256 or trailing check)
    let mut bad = bytes.clone();
    bad.push(0x00);
    assert!(StateEnvelope::from_bytes(&bad).is_err());

    // Payload bit flip caught by payload_sha256
    let mut bad = bytes.clone();
    let idx = bad.len() - 3;
    bad[idx] ^= 0x01;
    assert_eq!(
        StateEnvelope::from_bytes(&bad),
        Err(EnvelopeError::PayloadChecksumMismatch)
    );
}

#[test]
fn fail_closed_target_and_receipt_validation_matrix() {
    let (target, env) = make_canonical_fixture();
    let policy = RestorePolicy::default();

    // Checkpoint hash mismatch
    let mut bad_tgt = target.clone();
    bad_tgt.checkpoint_sha256[0] ^= 0xff;
    assert!(env.validate(&bad_tgt, &policy).is_err());

    // Tokenizer hash mismatch
    let mut bad_tgt = target.clone();
    bad_tgt.tokenizer_sha256[31] ^= 0xff;
    assert!(env.validate(&bad_tgt, &policy).is_err());

    // Geometry mismatches
    for mutate in [
        Box::new(|t: &mut ExpectedTarget| t.geometry.n_layer = 32)
            as Box<dyn Fn(&mut ExpectedTarget)>,
        Box::new(|t: &mut ExpectedTarget| t.geometry.n_embd = 4096),
        Box::new(|t: &mut ExpectedTarget| t.geometry.type_k = 8),
        Box::new(|t: &mut ExpectedTarget| t.geometry.n_swa = 4096),
        Box::new(|t: &mut ExpectedTarget| t.geometry.n_rs_seq = 3),
        Box::new(|t: &mut ExpectedTarget| t.geometry.arch = "qwen35moe".to_string()),
        Box::new(|t: &mut ExpectedTarget| t.is_hybrid = false),
        Box::new(|t: &mut ExpectedTarget| t.geometry.n_ctx_slot = 4),
        Box::new(|t: &mut ExpectedTarget| t.n_vocab = 55), // y0=60 out of range
    ] {
        let mut t = target.clone();
        mutate(&mut t);
        assert!(env.validate(&t, &policy).is_err());
    }

    // Backend mismatch fails closed under default policy, passes when opted out
    let mut cpu_tgt = target.clone();
    cpu_tgt.geometry.backend_kind = "cpu".to_string();
    assert!(env.validate(&cpu_tgt, &policy).is_err());
    let cross_be = RestorePolicy {
        require_same_backend: false,
        ..policy.clone()
    };
    assert!(env.validate(&cpu_tgt, &cross_be).is_ok());

    // Compact / partial rejected by default
    let mut compact = env.clone();
    compact.header.flags |= FLAG_COMPACT;
    compact.header.geometry.state_flags |= LLAMA_STATE_SEQ_FLAGS_COMPACT;
    assert!(compact.validate(&target, &policy).is_err());
    let allow_c = RestorePolicy {
        allow_compact: true,
        ..policy.clone()
    };
    assert!(compact.validate(&target, &allow_c).is_ok());

    let mut partial = env.clone();
    partial.header.flags |= FLAG_PARTIAL_ONLY;
    partial.header.geometry.state_flags |= LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    assert!(partial.validate(&target, &policy).is_err());

    // Draft present without destination draft context
    let mut with_draft = env.clone();
    with_draft.header.flags |= FLAG_HAS_DRAFT;
    with_draft.draft_state = vec![1, 2, 3, 4];
    with_draft.finalize().expect("draft finalize");
    assert!(with_draft.validate(&target, &policy).is_err());
    let mut dft_tgt = target.clone();
    dft_tgt.has_draft = true;
    assert!(with_draft.validate(&dft_tgt, &policy).is_ok());

    // Spec-only state without destination draft context must fail closed unless allow_drop_draft=true
    let mut with_spec = env.clone();
    with_spec.header.flags |= FLAG_HAS_SPEC;
    with_spec.spec_state = vec![9, 8, 7, 6];
    with_spec.finalize().expect("spec finalize");
    assert!(with_spec.validate(&target, &policy).is_err());
    let drop_pol = RestorePolicy {
        allow_drop_draft: true,
        ..policy.clone()
    };
    assert!(with_spec.validate(&target, &drop_pol).is_ok());

    // Finished receipt invariant checks
    let mut bad_fin = env.clone();
    bad_fin.header.flags |= FLAG_FINISHED;
    assert!(bad_fin.validate_self_consistent().is_err());
    bad_fin.header.receipt.stop_reason = StopReason::Eos;
    assert!(bad_fin.validate_self_consistent().is_ok());
    let no_fin = RestorePolicy {
        allow_finished: false,
        ..policy.clone()
    };
    assert!(bad_fin.validate(&target, &no_fin).is_err());
}

#[test]
fn branching_and_host_ram_store_lru_eviction() {
    let (_, mut parent) = make_canonical_fixture();
    let parent_bytes = parent.to_bytes().expect("parent bytes");
    let parent_sha = sha256_bytes(&parent_bytes);

    let mut child = parent.branch(99, 2).expect("branch");
    assert_eq!(child.header.parent_envelope_sha256, parent_sha);
    assert_eq!(child.header.receipt.session_id, 99);
    assert_eq!(child.header.receipt.branch_id, 2);

    let child_bytes = child.to_bytes().expect("child bytes");
    let cap = parent_bytes.len() + child_bytes.len() - 1;
    let mut store = HostEnvelopeStore::new(cap);

    let (s1, n1) = store.put("env-parent", &mut parent).expect("put parent");
    assert_eq!(s1, parent_sha);
    assert_eq!(n1, parent_bytes.len());
    assert_eq!(store.len(), 1);

    // Putting second envelope evicts LRU parent.
    let (_, n2) = store.put("env-child", &mut child).expect("put child");
    assert_eq!(store.len(), 1);
    assert_eq!(store.used_bytes(), n2);
    assert!(store.get_bytes("env-parent").is_none());
    let loaded = store.load_envelope("env-child").expect("load child");
    assert_eq!(loaded.header.parent_envelope_sha256, parent_sha);

    // Oversized store budget fails closed.
    let mut tiny = HostEnvelopeStore::new(16);
    assert!(tiny.put("too-big", &mut child).is_err());

    // usize::MAX budget must not overflow on eviction arithmetic.
    let mut huge = HostEnvelopeStore::new(usize::MAX);
    assert!(huge.put("ok-max", &mut child).is_ok());
    assert_eq!(huge.len(), 1);
}

#[test]
fn adversarial_state_flags_huge_lengths_and_non_utf8_fail_closed() {
    let (_, mut env) = make_canonical_fixture();
    let raw = env.to_bytes().expect("serialize");

    // ON_DEVICE and unknown state_flags bits must fail closed on both validate and from_bytes.
    let mut on_dev = env.clone();
    on_dev.header.geometry.state_flags = bellows_ctl::LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
    assert!(on_dev.validate_self_consistent().is_err());
    on_dev.header.geometry.state_flags = 0x8000_0000;
    assert!(on_dev.validate_self_consistent().is_err());

    // Locate header size so we can craft arbitrary wire payloads with valid payload_sha256.
    let payload_len = 8
        + env.tokens.len() * 4
        + 32
        + env.target_state.len()
        + env.draft_state.len()
        + env.spec_state.len()
        + env.rng_state.len();
    let header_len = raw.len() - payload_len;

    let build_with_payload = |fake_payload: &[u8]| -> Vec<u8> {
        let mut buf = raw[..header_len].to_vec();
        let sha = sha256_bytes(fake_payload);
        buf[header_len - 32..header_len].copy_from_slice(&sha);
        buf.extend_from_slice(fake_payload);
        buf
    };

    // 1) n_tokens = u64::MAX -> rejected without OOM or panic.
    let crafted_max_toks = build_with_payload(&[0xffu8; 40]);
    assert!(matches!(
        StateEnvelope::from_bytes(&crafted_max_toks),
        Err(EnvelopeError::Truncated("tokens"))
    ));

    // 2) n_tokens = MAX_TOKENS_CAP + 1 -> rejected safely.
    let mut over_cap = Vec::new();
    over_cap.extend_from_slice(&((16u64 * 1024 * 1024) + 1).to_le_bytes());
    over_cap.extend_from_slice(&[0u8; 32]);
    let crafted_over_cap = build_with_payload(&over_cap);
    assert!(matches!(
        StateEnvelope::from_bytes(&crafted_over_cap),
        Err(EnvelopeError::Truncated("tokens"))
    ));

    // 3) n_tokens = 0, target_state blob len = u64::MAX -> rejected safely.
    let mut huge_blob = Vec::new();
    huge_blob.extend_from_slice(&0u64.to_le_bytes());
    huge_blob.extend_from_slice(&u64::MAX.to_le_bytes());
    let crafted_huge_blob = build_with_payload(&huge_blob);
    assert!(matches!(
        StateEnvelope::from_bytes(&crafted_huge_blob),
        Err(EnvelopeError::Truncated("target_state"))
    ));

    // 4) Non-UTF8 byte in arch string -> rejected cleanly.
    let mut non_utf8 = raw.clone();
    // Magic(8) + ver(4) + flags(4) + 5*32(160) = 176; arch_len(4) at 176..180; arch bytes at 180..
    non_utf8[180] = 0xff;
    assert!(matches!(
        StateEnvelope::from_bytes(&non_utf8),
        Err(EnvelopeError::InvalidHeader(_))
    ));
}
