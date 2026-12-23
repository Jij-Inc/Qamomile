//! Project the historical semantic image from retained canonical wire bytes.
//!
//! Only debug-bearing envelopes are traversed. Untouched fields retain their
//! exact canonical encoding; Prost owns wire decoding and span serialization.

use prost::{DecodeError, Message, encoding};

use crate::wire;

#[derive(Debug, thiserror::Error)]
pub(super) enum ProjectionError {
    #[error(transparent)]
    Wire(#[from] DecodeError),
    #[error("truncated semantic envelope")]
    Truncated,
}

pub(super) fn package_bytes(payload: &[u8]) -> Result<Vec<u8>, ProjectionError> {
    let mut encoder = SemanticEncoder {
        bytes: Vec::with_capacity(payload.len()),
        span: super::semantic_span().encode_to_vec(),
    };
    encoder.project(payload, Envelope::Package)?;
    Ok(encoder.bytes)
}

#[derive(Clone, Copy)]
enum Envelope {
    Package,
    Function,
    Parameter,
    Value,
    Block,
    Operation,
    Region,
    Terminator,
}

// Every transformed envelope is pinned for schema review. Untouched messages
// are copied whole, so their fields require no second encoding implementation.
macro_rules! review_schema {
    ($name:ident { $($field:ident),* $(,)? }) => {
        const _: fn(wire::$name) = |wire::$name { $($field: _),* }| {};
    };
}
review_schema!(QCorePackageProto {
    schema_major,
    schema_minor,
    artifact_kind,
    module_name,
    functions,
    constants,
    entrypoint,
    const_bindings,
    package_digest,
});
review_schema!(FunctionProto {
    symbol,
    parameters,
    result_type,
    body,
    span,
    asserted_kind,
    external,
    intent,
});
review_schema!(ParameterProto {
    name,
    value,
    default_value,
    has_default
});
review_schema!(ValueProto {
    id,
    r#type,
    hint,
    region,
    has_region
});
review_schema!(BlockProto {
    arguments,
    operations,
    terminator
});
review_schema!(OperationProto {
    opcode,
    operands,
    results,
    attributes,
    regions,
    span,
    intent
});
review_schema!(RegionProto { blocks });
review_schema!(TerminatorProto {
    kind,
    operands,
    attributes,
    span
});

impl Envelope {
    fn child(self, tag: u32) -> Option<Self> {
        match (self, tag) {
            (Self::Package, 5) => Some(Self::Function),
            (Self::Function, 2) => Some(Self::Parameter),
            (Self::Function, 4) | (Self::Region, 1) => Some(Self::Block),
            (Self::Parameter, 2) | (Self::Block, 1) | (Self::Operation, 3) => Some(Self::Value),
            (Self::Block, 2) => Some(Self::Operation),
            (Self::Block, 3) => Some(Self::Terminator),
            (Self::Operation, 5) => Some(Self::Region),
            _ => None,
        }
    }

    fn span_tag(self) -> Option<u32> {
        match self {
            Self::Function => Some(9),
            Self::Operation => Some(7),
            Self::Terminator => Some(4),
            _ => None,
        }
    }

    fn erases(self, tag: u32) -> bool {
        matches!(
            (self, tag),
            (Self::Package, 11)
                | (Self::Function, 9 | 12)
                | (Self::Value, 3)
                | (Self::Operation, 7 | 8)
                | (Self::Terminator, 4)
        )
    }
}

struct SemanticEncoder {
    bytes: Vec<u8>,
    span: Vec<u8>,
}

impl SemanticEncoder {
    fn project(&mut self, mut input: &[u8], envelope: Envelope) -> Result<(), ProjectionError> {
        let mut span = envelope.span_tag();
        while !input.is_empty() {
            let start = input;
            let (tag, wire_type) = encoding::decode_key(&mut input)?;
            if let Some(span_tag) = span
                && tag >= span_tag
            {
                self.write_span(span_tag);
                span = None;
            }
            if let Some(child) = envelope.child(tag) {
                encoding::check_wire_type(encoding::WireType::LengthDelimited, wire_type)?;
                let length = prost::decode_length_delimiter(&mut input)?;
                let (payload, rest) = input
                    .split_at_checked(length)
                    .ok_or(ProjectionError::Truncated)?;
                self.envelope(tag, payload, child)?;
                input = rest;
            } else {
                let erase = envelope.erases(tag);
                if erase {
                    encoding::check_wire_type(encoding::WireType::LengthDelimited, wire_type)?;
                }
                encoding::skip_field(
                    wire_type,
                    tag,
                    &mut input,
                    encoding::DecodeContext::default(),
                )?;
                if !erase {
                    self.bytes
                        .extend_from_slice(&start[..start.len() - input.len()]);
                }
            }
        }
        if let Some(tag) = span {
            self.write_span(tag);
        }
        Ok(())
    }

    fn write_span(&mut self, tag: u32) {
        encoding::encode_key(tag, encoding::WireType::LengthDelimited, &mut self.bytes);
        encoding::encode_varint(self.span.len() as u64, &mut self.bytes);
        self.bytes.extend_from_slice(&self.span);
    }

    /// Backpatch one semantic child length without allocating a child buffer.
    fn envelope(&mut self, tag: u32, input: &[u8], child: Envelope) -> Result<(), ProjectionError> {
        encoding::encode_key(tag, encoding::WireType::LengthDelimited, &mut self.bytes);
        let prefix = self.bytes.len();
        self.bytes.push(0);
        self.project(input, child)?;
        let end = self.bytes.len();
        let length = u64::try_from(end - prefix - 1).expect("verified payload length fits u64");
        let prefix_len = encoding::encoded_len_varint(length);
        if prefix_len > 1 {
            let new_end = end
                .checked_add(prefix_len - 1)
                .expect("verified semantic payload fits address space");
            self.bytes.resize(new_end, 0);
            self.bytes.copy_within(prefix + 1..end, prefix + prefix_len);
        }
        let mut slot = &mut self.bytes[prefix..prefix + prefix_len];
        encoding::encode_varint(length, &mut slot);
        Ok(())
    }
}
