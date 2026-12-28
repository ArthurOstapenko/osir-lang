//! Importador binario sin dependencias de grafos **ONNX** (wire-format Protobuf) → [`ModelSpec`].
//!
//! Decodifica `ModelProto → GraphProto → NodeProto` directamente desde los bytes protobuf:
//! soporta `MatMul`, `Gemm`, `Add`, `Sub`, `Mul`, `Relu`, `Sigmoid`, `Silu`, `Gelu`, `Softmax`,
//! `LayerNormalization` y `RMSNormalization`. Se guarda también lo que hace falta para rechazar lo que
//! se calcularía mal: la versión, el dominio, las formas declaradas y los atributos de cada nodo.

use super::spec::*;

pub(super) struct ProtoReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ProtoReader<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub(super) fn eof(&self) -> bool {
        self.pos >= self.data.len()
    }

    pub(super) fn varint(&mut self) -> Result<u64, String> {
        let mut out = 0u64;
        let mut shift = 0u32;
        while self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            out |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(out);
            }
            shift += 7;
            if shift >= 64 {
                return Err("varint ONNX desbordado".into());
            }
        }
        Err("varint ONNX truncado".into())
    }

    pub(super) fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.data.len() - self.pos {
            return Err(format!("ONNX truncado en byte {}", self.pos));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    pub(super) fn bytes(&mut self) -> Result<&'a [u8], String> {
        let len = self.varint()? as usize;
        self.take(len)
    }

    pub(super) fn string(&mut self) -> Result<String, String> {
        let b = self.bytes()?;
        String::from_utf8(b.to_vec()).map_err(|_| "cadena ONNX no UTF-8".to_string())
    }

    pub(super) fn skip(&mut self, wire: u64) -> Result<(), String> {
        match wire {
            0 => {
                let _ = self.varint()?;
            }
            1 => {
                let _ = self.take(8)?;
            }
            2 => {
                let _ = self.bytes()?;
            }
            5 => {
                let _ = self.take(4)?;
            }
            other => return Err(format!("wire-type protobuf desconocido: {other}")),
        }
        Ok(())
    }
}

/// Nombre de un atributo y su valor, si es un número decimal, un entero o un texto.
type Attr = (String, Option<f64>, Option<i64>, Option<String>);

fn parse_attr(data: &[u8]) -> Result<Attr, String> {
    let mut r = ProtoReader::new(data);
    let mut name = String::new();
    let mut fval: Option<f64> = None;
    let mut ival: Option<i64> = None;
    let mut sval: Option<String> = None;
    while !r.eof() {
        let tag = r.varint()?;
        let field = tag >> 3;
        let wire = tag & 7;
        match (field, wire) {
            (1, 2) => name = r.string()?,
            (2, 5) => {
                let b = r.take(4)?;
                fval = Some(f64::from(f32::from_le_bytes(b.try_into().unwrap())));
            }
            (3, 0) => ival = Some(r.varint()? as i64),
            (4, 2) => sval = Some(r.string()?),
            _ => r.skip(wire)?,
        }
    }
    Ok((name, fval, ival, sval))
}

fn parse_node(data: &[u8]) -> Result<OnnxNodeSpec, String> {
    let mut r = ProtoReader::new(data);
    let mut node = OnnxNodeSpec {
        op_type: String::new(),
        domain: String::new(),
        name: String::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        eps: 1e-5,
        alpha: 1.0,
        beta: 1.0,
        trans_a: false,
        trans_b: false,
        axis: None,
        stash_type: 1,
        approximate: "none".into(),
        attrs: Vec::new(),
    };
    while !r.eof() {
        let tag = r.varint()?;
        let field = tag >> 3;
        let wire = tag & 7;
        match (field, wire) {
            (1, 2) => node.inputs.push(r.string()?),
            (2, 2) => node.outputs.push(r.string()?),
            (3, 2) => node.name = r.string()?,
            (4, 2) => node.op_type = r.string()?,
            (5, 2) => {
                let ab = r.bytes()?;
                let (aname, fv, iv, sv) = parse_attr(ab)?;
                match aname.as_str() {
                    "epsilon" => node.eps = fv.unwrap_or(node.eps),
                    "alpha" => node.alpha = fv.unwrap_or(node.alpha),
                    "beta" => node.beta = fv.unwrap_or(node.beta),
                    // Un cero puede venir sin valor: en protobuf es lo mismo.
                    "transA" => node.trans_a = iv.unwrap_or(0) != 0,
                    "transB" => node.trans_b = iv.unwrap_or(0) != 0,
                    "axis" => node.axis = Some(iv.unwrap_or(0)),
                    "stash_type" => node.stash_type = iv.unwrap_or(0),
                    "approximate" => node.approximate = sv.unwrap_or_default(),
                    _ => {}
                }
                node.attrs.push(aname);
            }
            (7, 2) => node.domain = r.string()?,
            _ => r.skip(wire)?,
        }
    }
    Ok(node)
}

/// El último campo `field` con contenido de un mensaje.
fn submessage(data: &[u8], field: u64) -> Result<Option<&[u8]>, String> {
    let mut r = ProtoReader::new(data);
    let mut found = None;
    while !r.eof() {
        let tag = r.varint()?;
        if tag == (field << 3) | 2 {
            found = Some(r.bytes()?);
        } else {
            r.skip(tag & 7)?;
        }
    }
    Ok(found)
}

/// `TensorShapeProto`: cada dimensión es un número, un nombre o nada (`?`).
fn parse_shape(data: &[u8]) -> Result<Vec<String>, String> {
    let mut r = ProtoReader::new(data);
    let mut dims = Vec::new();
    while !r.eof() {
        let tag = r.varint()?;
        if tag != (1 << 3) | 2 {
            r.skip(tag & 7)?;
            continue;
        }
        let mut d = ProtoReader::new(r.bytes()?);
        let mut dim = "?".to_string();
        while !d.eof() {
            let tag = d.varint()?;
            match (tag >> 3, tag & 7) {
                (1, 0) => dim = d.varint()?.to_string(),
                (2, 2) => dim = d.string()?,
                (_, wire) => d.skip(wire)?,
            }
        }
        dims.push(dim);
    }
    Ok(dims)
}

/// `ValueInfoProto`: el nombre y la forma, si la declara.
fn parse_value_info(data: &[u8]) -> Result<(String, Option<Vec<String>>), String> {
    let name = match submessage(data, 1)? {
        Some(b) => String::from_utf8(b.to_vec()).map_err(|e| format!("ONNX: nombre que no es UTF-8: {e}"))?,
        None => String::new(),
    };
    let mut shape = submessage(data, 2)?;
    for field in [1, 2] {
        shape = match shape {
            Some(b) => submessage(b, field)?,
            None => None,
        };
    }
    Ok((name, shape.map(parse_shape).transpose()?))
}

/// `TensorProto`: el nombre y la forma de un peso, sin leer sus datos.
fn parse_initializer(data: &[u8]) -> Result<(String, Vec<String>), String> {
    let mut r = ProtoReader::new(data);
    let mut name = String::new();
    let mut dims = Vec::new();
    while !r.eof() {
        let tag = r.varint()?;
        match (tag >> 3, tag & 7) {
            (1, 0) => dims.push(r.varint()?.to_string()),
            (1, 2) => {
                let mut d = ProtoReader::new(r.bytes()?);
                while !d.eof() {
                    dims.push(d.varint()?.to_string());
                }
            }
            (8, 2) => name = r.string()?,
            (_, wire) => r.skip(wire)?,
        }
    }
    Ok((name, dims))
}

fn parse_graph(data: &[u8]) -> Result<OnnxGraphSpec, String> {
    let mut r = ProtoReader::new(data);
    let mut g = OnnxGraphSpec {
        name: "onnx_graph".into(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        nodes: Vec::new(),
        opset: 0,
        shapes: Default::default(),
    };
    while !r.eof() {
        let tag = r.varint()?;
        let field = tag >> 3;
        let wire = tag & 7;
        match (field, wire) {
            (1, 2) => g.nodes.push(parse_node(r.bytes()?)?),
            (2, 2) => g.name = r.string()?,
            (5, 2) => {
                let (n, shape) = parse_initializer(r.bytes()?)?;
                g.shapes.insert(n, shape);
            }
            // Entradas, salidas y valores intermedios.
            (11..=13, 2) => {
                let (n, shape) = parse_value_info(r.bytes()?)?;
                if n.is_empty() {
                    continue;
                }
                if let Some(shape) = shape {
                    g.shapes.insert(n.clone(), shape);
                }
                match field {
                    11 => g.inputs.push(n),
                    12 => g.outputs.push(n),
                    _ => {}
                }
            }
            _ => r.skip(wire)?,
        }
    }
    Ok(g)
}

/// Parsea un fichero binario `.onnx` (`ModelProto`) y construye su [`ModelSpec`].
pub fn parse_onnx(bytes: &[u8], name_hint: &str) -> Result<ModelSpec, String> {
    let mut r = ProtoReader::new(bytes);
    let mut graph: Option<OnnxGraphSpec> = None;
    let mut opset = 0;
    while !r.eof() {
        let tag = r.varint()?;
        let field = tag >> 3;
        let wire = tag & 7;
        match (field, wire) {
            (7, 2) => graph = Some(parse_graph(r.bytes()?)?),
            // `OperatorSetIdProto`: dominio y versión.
            (8, 2) => {
                let mut o = ProtoReader::new(r.bytes()?);
                let (mut domain, mut version) = (String::new(), 0);
                while !o.eof() {
                    let tag = o.varint()?;
                    match (tag >> 3, tag & 7) {
                        (1, 2) => domain = o.string()?,
                        (2, 0) => version = o.varint()? as i64,
                        (_, wire) => o.skip(wire)?,
                    }
                }
                if domain.is_empty() || domain == "ai.onnx" {
                    opset = version;
                }
            }
            _ => r.skip(wire)?,
        }
    }
    let mut g = graph.ok_or_else(|| "ONNX inválido: falta `ModelProto.graph` (campo 7)".to_string())?;
    g.opset = opset;
    if g.nodes.is_empty() {
        return Err("ONNX inválido: el grafo no contiene nodos".into());
    }
    let clean_name: String = if g.name.is_empty() { name_hint } else { &g.name }
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    Ok(ModelSpec {
        name: clean_name,
        family: ArchFamily::OnnxGraph,
        onnx: Some(g),
        ..ModelSpec::default()
    })
}
