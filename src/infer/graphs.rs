//! Hand-built ONNX graphs — a tiny protobuf writer and the models built with it.
//!
//! These exist so the runtime tests need no fixture files and CI stays offline: a few
//! hundred bytes of hand-assembled protobuf is a *real* ONNX model that ONNX Runtime will
//! load and execute, which is exactly what is needed to test the loader, the tensor
//! binding and the pipeline without shipping a trained network.
//!
//! Test-only by construction — nothing here is a model anyone should score a recording
//! with, and the module is gated so it cannot become one by accident.


// ── Minimal protobuf encoder.  Field numbers are from `onnx.proto`. ──

fn varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 { out.push(b | 0x80); } else { out.push(b); break; }
    }
}
fn key(field: u32, wire: u8, out: &mut Vec<u8>) { varint(((field << 3) | wire as u32) as u64, out); }
fn pb_varint(field: u32, v: u64, out: &mut Vec<u8>) { key(field, 0, out); varint(v, out); }
fn pb_bytes(field: u32, b: &[u8], out: &mut Vec<u8>) {
    key(field, 2, out); varint(b.len() as u64, out); out.extend_from_slice(b);
}
fn pb_str(field: u32, s: &str, out: &mut Vec<u8>) { pb_bytes(field, s.as_bytes(), out); }

/// One tensor axis: a fixed length, or a symbolic name.  The batch axis must be symbolic —
/// a fixed `N` would reject every batch after the first.
#[derive(Clone, Copy)]
pub(crate) enum Dim { Fixed(i64), Sym(&'static str) }

fn tensor_shape(dims: &[Dim]) -> Vec<u8> {
    let mut s = Vec::new();
    for d in dims {
        let mut dv = Vec::new();
        match d {
            Dim::Fixed(v) => pb_varint(1, *v as u64, &mut dv),  // Dimension.dim_value
            Dim::Sym(n)   => pb_str(2, n, &mut dv),             // Dimension.dim_param
        }
        pb_bytes(1, &dv, &mut s);
    }
    s
}

fn value_info(name: &str, dims: &[Dim]) -> Vec<u8> {
    value_info_typed(name, 1, dims)
}

/// An `AttributeProto` holding a list of ints (e.g. `axes = [2]`).
fn attr_ints(name: &str, vals: &[i64]) -> Vec<u8> {
    let mut a = Vec::new();
    pb_str(1, name, &mut a);                         // AttributeProto.name
    for &v in vals { pb_varint(8, v as u64, &mut a); }  // .ints (repeated)
    pb_varint(20, 7, &mut a);                        // .type = INTS
    a
}

/// An `AttributeProto` holding a single int (e.g. `keepdims = 0`).
fn attr_int(name: &str, val: i64) -> Vec<u8> {
    let mut a = Vec::new();
    pb_str(1, name, &mut a);
    pb_varint(3, val as u64, &mut a);                // .i
    pb_varint(20, 2, &mut a);                        // .type = INT
    a
}

/// A single-input, single-output node.
fn node1(op: &str, src: &str, dst: &str, attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut n = Vec::new();
    pb_str(1, src, &mut n);                          // NodeProto.input
    pb_str(2, dst, &mut n);                          // NodeProto.output
    pb_str(4, op, &mut n);                           // NodeProto.op_type
    for a in attrs { pb_bytes(5, a, &mut n); }       // NodeProto.attribute
    n
}

/// Assemble a `ModelProto` from finished node/input/output blocks.
fn model(nodes: Vec<Vec<u8>>, inputs: Vec<Vec<u8>>, outputs: Vec<Vec<u8>>) -> Vec<u8> {
    let mut graph = Vec::new();
    for n in &nodes { pb_bytes(1, n, &mut graph); }      // GraphProto.node
    pb_str(2, "m", &mut graph);                          // GraphProto.name
    for i in &inputs  { pb_bytes(11, i, &mut graph); }   // GraphProto.input
    for o in &outputs { pb_bytes(12, o, &mut graph); }   // GraphProto.output
    let mut opset = Vec::new();
    pb_varint(2, 13, &mut opset);                        // opset 13: ReduceMean takes
                                                         // `axes` as an attribute
    let mut m = Vec::new();
    pb_varint(1, 7, &mut m);                             // ModelProto.ir_version
    pb_bytes(8, &opset, &mut m);                         // .opset_import
    pb_bytes(7, &graph, &mut m);                         // .graph
    m
}

/// The simplest valid model: `Identity`, input `x` → output `y`.
pub(crate) fn identity_bytes(dims: &[i64]) -> Vec<u8> {
    let dims: Vec<Dim> = dims.iter().map(|&d| Dim::Fixed(d)).collect();
    model(vec![node1("Identity", "x", "y", &[])],
          vec![value_info("x", &dims)], vec![value_info("y", &dims)])
}

/// `Identity` graph in IEEE-754 `FLOAT16` (ONNX `elem_type = 10`).
pub(crate) fn identity_f16_bytes(dims: &[i64]) -> Vec<u8> {
    let dims: Vec<Dim> = dims.iter().map(|&d| Dim::Fixed(d)).collect();
    model(vec![node1("Identity", "x", "y", &[])],
          vec![value_info_typed("x", 10, &dims)], vec![value_info_typed("y", 10, &dims)])
}

/// A `[N,C,T] → ReduceMean(axis=2) → [N,C]` classifier, so a test can predict the
/// output by hand from signed input.
pub(crate) fn mean_classifier_bytes(channels: i64, time: i64) -> Vec<u8> {
    let inp = [Dim::Sym("N"), Dim::Fixed(channels), Dim::Fixed(time)];
    let out = [Dim::Sym("N"), Dim::Fixed(channels)];
    model(vec![node1("ReduceMean", "x", "y",
                     &[attr_ints("axes", &[2]), attr_int("keepdims", 0)])],
          vec![value_info("x", &inp)], vec![value_info("y", &out)])
}

/// `FLOAT16` variant of [`mean_classifier_bytes`] (`Cast` to F32 for `ReduceMean` so CPU EP
/// executes it identically across opsets, then `Cast` back to `FLOAT16` output).
pub(crate) fn mean_classifier_f16_bytes(channels: i64, time: i64) -> Vec<u8> {
    let inp = [Dim::Sym("N"), Dim::Fixed(channels), Dim::Fixed(time)];
    let out = [Dim::Sym("N"), Dim::Fixed(channels)];
    model(
        vec![
            node1("Cast", "x", "x_f32", &[attr_int("to", 1)]),
            node1("ReduceMean", "x_f32", "y_f32", &[attr_ints("axes", &[2]), attr_int("keepdims", 0)]),
            node1("Cast", "y_f32", "y", &[attr_int("to", 10)]),
        ],
        vec![value_info_typed("x", 10, &inp)],
        vec![value_info_typed("y", 10, &out)],
    )
}

/// Two `[N,C,T]` inputs, each reduced over time then summed — stands in for a multimodal
/// graph that takes one tensor per modality.
pub(crate) fn two_input_bytes(channels: i64, time: i64) -> Vec<u8> {
    let inp = [Dim::Sym("N"), Dim::Fixed(channels), Dim::Fixed(time)];
    let out = [Dim::Sym("N"), Dim::Fixed(channels)];
    let reduce = |src: &str, dst: &str| node1("ReduceMean", src, dst,
                                              &[attr_ints("axes", &[2]), attr_int("keepdims", 0)]);
    let mut add = Vec::new();
    pb_str(1, "ra", &mut add);                       // Add takes two inputs…
    pb_str(1, "rb", &mut add);
    pb_str(2, "y", &mut add);
    pb_str(4, "Add", &mut add);
    model(vec![reduce("a", "ra"), reduce("b", "rb"), add],
          vec![value_info("a", &inp), value_info("b", &inp)],
          vec![value_info("y", &out)])
}

/// Typed `ValueInfoProto` helper (elem_type: 1 = FLOAT, 9 = BOOL).
fn value_info_typed(name: &str, elem_type: u64, dims: &[Dim]) -> Vec<u8> {
    let mut tt = Vec::new();
    pb_varint(1, elem_type, &mut tt);
    pb_bytes(2, &tensor_shape(dims), &mut tt);
    let mut t = Vec::new();
    pb_bytes(1, &tt, &mut t);
    let mut v = Vec::new();
    pb_str(1, name, &mut v);
    pb_bytes(2, &t, &mut v);
    v
}

/// Synthetic v2 per-group encoder: `[N, C, T] → ReduceMean(axis=1, keepdims=1) → [N, 1, T]`,
/// optionally declaring a `BOOL` channel mask input `[N, C]`.
pub(crate) fn group_encoder_bytes(time: i64, with_bool_mask: bool) -> Vec<u8> {
    let inp = [Dim::Sym("N"), Dim::Sym("C"), Dim::Fixed(time)];
    let out = [Dim::Sym("N"), Dim::Fixed(1), Dim::Fixed(time)];
    let mut inputs = vec![value_info("x", &inp)];
    if with_bool_mask {
        inputs.push(value_info_typed("mask", 9, &[Dim::Sym("N"), Dim::Sym("C")]));
    }
    model(
        vec![node1("ReduceMean", "x", "embedding",
                   &[attr_ints("axes", &[1]), attr_int("keepdims", 1)])],
        inputs,
        vec![value_info("embedding", &out)],
    )
}

/// Synthetic v2 sequence head: `[1, G, S, D]` (+ f32 `mask` `[1, G, S]`) →
/// `ReduceMean(axis=1, keepdims=0)` → `[1, S, D]`.
pub(crate) fn sequence_head_bytes(dim: i64) -> Vec<u8> {
    let inp = [Dim::Fixed(1), Dim::Sym("G"), Dim::Sym("S"), Dim::Fixed(dim)];
    let msk = [Dim::Fixed(1), Dim::Sym("G"), Dim::Sym("S")];
    let out = [Dim::Fixed(1), Dim::Sym("S"), Dim::Fixed(dim)];
    model(
        vec![node1("ReduceMean", "x", "logits",
                   &[attr_ints("axes", &[1]), attr_int("keepdims", 0)])],
        vec![value_info("x", &inp), value_info("mask", &msk)],
        vec![value_info("logits", &out)],
    )
}
