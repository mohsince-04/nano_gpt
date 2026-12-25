use std::collections::HashMap;
use std::fs;

#[derive(Debug)]
pub struct Header {
    pub vocab_size: u32,
    pub block_size: u32,
    pub embed_dim: u32,
    pub num_heads: u32,
    pub num_layers: u32,
    pub num_tensors: u32,
}

pub struct TensorMeta {
    pub shape: Vec<usize>,
    pub offset_bytes: usize,
    pub len_elems: usize,
}

pub struct WeightsBin {
    pub header: Header,
    pub vocab: Vec<String>,
    pub data: Vec<u8>,
    pub tensors: HashMap<String, TensorMeta>,
}

fn read_u32_le(buf: &[u8], pos: &mut usize) -> Result<u32, String> {
    let end = pos.checked_add(4).ok_or("offset overflow")?;
    let slice = buf.get(*pos..end).ok_or("unexpected EOF while reading u32")?;
    let arr: [u8; 4] = slice.try_into().map_err(|_| "invalid u32 slice")?;
    *pos = end;
    Ok(u32::from_le_bytes(arr))
}

fn read_bytes<'a>(buf: &'a [u8], pos: &mut usize, len: usize, label: &str) -> Result<&'a [u8], String> {
    let end = pos.checked_add(len).ok_or_else(|| format!("offset overflow in {label}"))?;
    let slice = buf
        .get(*pos..end)
        .ok_or_else(|| format!("unexpected EOF in {label}"))?;
    *pos = end;
    Ok(slice)
}

pub fn load_weights_bin(path: &str) -> Result<WeightsBin, String> {
    let data = fs::read(path).map_err(|e| e.to_string())?;
    let mut pos = 0;

    let magic = read_bytes(&data, &mut pos, 8, "magic")?;
    if magic != b"NGPT0001" {
        return Err("bad magic".into());
    }

    let header = Header {
        vocab_size: read_u32_le(&data, &mut pos)?,
        block_size: read_u32_le(&data, &mut pos)?,
        embed_dim: read_u32_le(&data, &mut pos)?,
        num_heads: read_u32_le(&data, &mut pos)?,
        num_layers: read_u32_le(&data, &mut pos)?,
        num_tensors: read_u32_le(&data, &mut pos)?,
    };
    let _flags = read_u32_le(&data, &mut pos)?;

    let mut vocab = Vec::with_capacity(header.vocab_size as usize);
    for _ in 0..header.vocab_size {
        let len = read_u32_le(&data, &mut pos)? as usize;
        let bytes = read_bytes(&data, &mut pos, len, "vocab entry")?;
        let s = std::str::from_utf8(bytes).map_err(|e| e.to_string())?.to_string();
        vocab.push(s);
    }

    let mut tensors = HashMap::with_capacity(header.num_tensors as usize);
    for _ in 0..header.num_tensors {
        let name_len = read_u32_le(&data, &mut pos)? as usize;
        let name_bytes = read_bytes(&data, &mut pos, name_len, "tensor name")?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|e| e.to_string())?
            .to_string();

        let ndim = read_u32_le(&data, &mut pos)? as usize;
        let mut shape = Vec::with_capacity(ndim);
        let mut len_elems = 1usize;
        for _ in 0..ndim {
            let d = read_u32_le(&data, &mut pos)? as usize;
            len_elems = len_elems
                .checked_mul(d)
                .ok_or_else(|| format!("shape overflow for {name}"))?;
            shape.push(d);
        }

        let byte_len = len_elems
            .checked_mul(4)
            .ok_or_else(|| format!("byte length overflow for {name}"))?;
        let offset_bytes = pos;
        let _ = read_bytes(&data, &mut pos, byte_len, &name)?;

        let expected_elems: usize = shape.iter().product();
        if expected_elems != len_elems {
            return Err(format!(
                "shape mismatch for {name}: shape={shape:?} product={expected_elems} len_elems={len_elems}"
            ));
        }

        tensors.insert(
            name,
            TensorMeta {
                shape,
                offset_bytes,
                len_elems,
            },
        );
    }

    if pos != data.len() {
        return Err(format!(
            "trailing/short bytes: pos={pos}, len={}",
            data.len()
        ));
    }

    Ok(WeightsBin {
        header,
        vocab,
        data,
        tensors,
    })
}

impl WeightsBin {
    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor: {name}"))?;
        let byte_len = meta
            .len_elems
            .checked_mul(4)
            .ok_or_else(|| format!("byte length overflow: {name}"))?;
        let end = meta
            .offset_bytes
            .checked_add(byte_len)
            .ok_or_else(|| format!("offset overflow: {name}"))?;
        let slice = self
            .data
            .get(meta.offset_bytes..end)
            .ok_or_else(|| format!("tensor out of bounds: {name}"))?;

        let mut out = Vec::with_capacity(meta.len_elems);
        for chunk in slice.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(*chunk));
        }
        Ok(out)
    }

    pub fn tensor_f32_checked(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Vec<f32>, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor: {name}"))?;
        if meta.shape.as_slice() != expected_shape {
            return Err(format!(
                "tensor shape mismatch for {name}: got {:?}, expected {:?}",
                meta.shape, expected_shape
            ));
        }
        self.tensor_f32(name)
    }
}
