//! Debug-erased semantic identities for verified `QCore` packages.

use prost::Message;
use sha2::{Digest, Sha256};

use crate::wire;

mod encoding;

const SEMANTIC_URI: &str = "qmi://semantic";

/// Return the historical digest from one checked owner and its canonical image.
pub(crate) fn package_digest(program: &crate::LocallyCheckedProgram) -> [u8; 32] {
    let semantic = encoding::package_bytes(program.canonical_bytes())
        .expect("checked canonical QCore has valid semantic envelopes");
    digest_semantic_bytes(&semantic)
}

fn digest_semantic_bytes(semantic: &[u8]) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(semantic);
    let inner = hash.clone().finalize();
    // package_digest is the final field in the current package schema. Append
    // only that field using the generated codec; the prefix hash state is
    // exactly the historical outer hash's state at this point. The exhaustive
    // package destructuring in the encoder forces review for new fields.
    let suffix = wire::QCorePackageProto {
        package_digest: inner.to_vec(),
        ..Default::default()
    };
    hash.update(suffix.encode_to_vec());
    hash.finalize().into()
}

/// Extend one module identity with its resolved selected callable symbol.
pub(crate) fn selected_digest(module_digest: [u8; 32], symbol: &str) -> [u8; 32] {
    let mut identity = hex_digest(module_digest);
    identity.push(':');
    identity.push_str(symbol);
    Sha256::digest(identity.as_bytes()).into()
}

#[cfg(test)]
fn erase_debug_metadata(package: &mut wire::QCorePackageProto) {
    for function in &mut package.functions {
        function.span = Some(semantic_span());
        function.intent.clear();
        for parameter in &mut function.parameters {
            if let Some(value) = parameter.value.as_mut() {
                value.hint.clear();
            }
        }
        let mut blocks = function.body.iter_mut().collect::<Vec<_>>();
        while let Some(block) = blocks.pop() {
            for argument in &mut block.arguments {
                argument.hint.clear();
            }
            for operation in &mut block.operations {
                operation.span = Some(semantic_span());
                operation.intent.clear();
                for result in &mut operation.results {
                    result.hint.clear();
                }
                for region in &mut operation.regions {
                    blocks.extend(region.blocks.iter_mut());
                }
            }
            if let Some(terminator) = block.terminator.as_mut() {
                terminator.span = Some(semantic_span());
            }
        }
    }
}

fn semantic_span() -> wire::SourceSpanProto {
    wire::SourceSpanProto {
        uri: SEMANTIC_URI.to_owned(),
        start_line: 1,
        end_line: 1,
        ..Default::default()
    }
}

fn hex_digest(digest: [u8; 32]) -> String {
    use std::fmt::Write as _;

    let mut result = String::with_capacity(64);
    for byte in digest {
        write!(result, "{byte:02x}").expect("writing to a String cannot fail");
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn intent_row(name: &str, value: &str) -> wire::AttributeProto {
        wire::AttributeProto {
            name: name.to_owned(),
            value: Some(wire::LiteralProto {
                value: Some(wire::literal_proto::Value::StringValue(value.to_owned())),
            }),
        }
    }

    fn package(with_intent: bool) -> wire::QCorePackageProto {
        let intent = |name: &str| {
            if with_intent {
                vec![intent_row("origin", name), intent_row("doc", "prose")]
            } else {
                Vec::new()
            }
        };
        wire::QCorePackageProto {
            module_name: "identity".to_owned(),
            functions: vec![wire::FunctionProto {
                symbol: "identity.entry".to_owned(),
                intent: intent("identity.entry"),
                body: Some(wire::BlockProto {
                    operations: vec![wire::OperationProto {
                        opcode: "qcore.constant".to_owned(),
                        intent: intent("identity.entry::constant"),
                        ..Default::default()
                    }],
                    ..Default::default()
                }),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    fn assert_historical_encoding(input: &wire::QCorePackageProto) -> [u8; 32] {
        let mut historical = input.clone();
        erase_debug_metadata(&mut historical);
        historical.package_digest.clear();
        let expected = historical.encode_to_vec();
        let semantic = encoding::package_bytes(&input.encode_to_vec()).unwrap();
        assert_eq!(semantic, expected);
        historical.package_digest = Sha256::digest(&expected).to_vec();
        let expected_digest: [u8; 32] = Sha256::digest(historical.encode_to_vec()).into();
        assert_eq!(digest_semantic_bytes(&semantic), expected_digest);
        expected_digest
    }

    #[test]
    fn checked_owner_digest_matches_the_historical_projection() {
        let program = crate::tests::projection_reuse_program();
        let package = wire::QCorePackageProto::decode(program.canonical_bytes()).unwrap();
        assert_eq!(
            program.semantic_digest(),
            assert_historical_encoding(&package)
        );
        assert_eq!(program.semantic_digest(), program.clone().semantic_digest());
        let mut package = package;
        package.artifact_kind = crate::MODULE_KIND.to_owned();
        package.entrypoint.clear();
        let expected = assert_historical_encoding(&package);
        let module =
            crate::VerifiedModule::from_bytes(&crate::seal_package(package).unwrap()).unwrap();
        assert_eq!(
            crate::module_semantic_digest(module.canonical_bytes()).unwrap(),
            expected
        );
        assert_eq!(
            module.selected_semantic_digest("main").unwrap(),
            selected_digest(expected, "native_cleanup.main")
        );
    }

    #[test]
    fn malformed_private_wire_projection_returns_no_partial_image() {
        for payload in [
            &b"\x00"[..],
            &b"\x2a\x02\x00"[..],
            &b"\x28\x00"[..],
            &b"\x2a\x02\x12\x80"[..],
            &b"\x2a\x02\x48\x00"[..],
        ] {
            assert!(encoding::package_bytes(payload).is_err(), "{payload:?}");
        }
    }

    #[test]
    fn intent_rows_change_bytes_but_not_the_semantic_digest() {
        let plain = package(false);
        let annotated = package(true);

        assert_ne!(plain.encode_to_vec(), annotated.encode_to_vec());
        assert_eq!(
            encoding::package_bytes(&plain.encode_to_vec()).unwrap(),
            encoding::package_bytes(&annotated.encode_to_vec()).unwrap()
        );
    }

    #[test]
    fn semantic_projection_and_digest_match_the_historical_codec() {
        let mut source = package(true);
        source.schema_major = 3;
        source.schema_minor = 2;
        source.artifact_kind = "program".into();
        source.entrypoint = "identity.entry".into();
        source.package_digest = vec![73; 32];
        source.constants.push(wire::ConstantProto {
            name: "constant".into(),
            r#type: Some(wire::TypeProto {
                name: "Real".into(),
                ..Default::default()
            }),
            value: Some(wire::LiteralProto {
                value: Some(wire::literal_proto::Value::RealValue(-0.0)),
            }),
        });
        source.const_bindings.push(wire::BindingProto {
            name: "bound".into(),
            value: source.constants[0].value.clone(),
        });
        let value = wire::ValueProto {
            id: 91,
            hint: "a long debug hint 日本語".repeat(20),
            r#type: source.constants[0].r#type.clone(),
            has_region: true,
            region: Some(wire::RegionRefProto {
                root: 8,
                projections: vec!["field".into()],
            }),
        };
        let function = &mut source.functions[0];
        function.asserted_kind = "unitary".into();
        function.external = true;
        function.parameters.push(wire::ParameterProto {
            name: "input".into(),
            value: Some(value.clone()),
            has_default: true,
            default_value: source.constants[0].value.clone(),
        });
        function.result_type = source.constants[0].r#type.clone();
        let block = function.body.as_mut().unwrap();
        block.arguments.push(value.clone());
        block.terminator = Some(wire::TerminatorProto {
            kind: "return".into(),
            operands: vec![91],
            attributes: vec![intent_row("semantic", "preserve")],
            span: None,
        });
        block.operations[0].results.push(value);
        block.operations[0].operands = vec![0, 1, 127, 128, u64::MAX];
        block.operations[0]
            .attributes
            .push(intent_row("meaning", "preserve"));
        let mut nested = block.clone();
        for _ in 0..8 {
            let parent = wire::BlockProto {
                operations: vec![wire::OperationProto {
                    opcode: "qcore.if".into(),
                    operands: vec![1, 2],
                    regions: vec![wire::RegionProto {
                        blocks: vec![nested.clone()],
                    }],
                    span: None,
                    intent: vec![intent_row("doc", "erase")],
                    ..Default::default()
                }],
                ..Default::default()
            };
            nested = parent;
        }
        block.operations[0].regions.push(wire::RegionProto {
            blocks: vec![nested],
        });
        for input in [source, package(false), package(true)] {
            assert_historical_encoding(&input);
        }
    }

    #[test]
    fn borrowed_encoding_preserves_presence_extrema_and_sibling_boundaries() {
        let mut source = package(true);
        source.schema_major = u32::MAX;
        source.schema_minor = u32::MAX;
        source.artifact_kind = "語".into();
        source.module_name.clear();
        source.entrypoint = "entry".into();
        let function = &mut source.functions[0];
        function.parameters = vec![
            wire::ParameterProto::default(),
            wire::ParameterProto {
                value: Some(wire::ValueProto {
                    id: u64::MAX,
                    r#type: Some(wire::TypeProto::default()),
                    region: Some(wire::RegionRefProto::default()),
                    ..Default::default()
                }),
                default_value: Some(wire::LiteralProto::default()),
                ..Default::default()
            },
        ];
        let block = function.body.as_mut().unwrap();
        block.terminator = Some(wire::TerminatorProto::default());
        block.operations.push(wire::OperationProto {
            regions: vec![
                wire::RegionProto::default(),
                wire::RegionProto {
                    blocks: vec![wire::BlockProto::default(), wire::BlockProto::default()],
                },
            ],
            ..Default::default()
        });
        assert_historical_encoding(&source);
        source.functions.push(wire::FunctionProto::default());
        assert_historical_encoding(&source);
    }

    #[test]
    fn borrowed_encoding_matches_length_prefix_boundaries_and_wide_messages() {
        let lengths = (0..256).chain([16_300, 16_383, 16_384, 16_500, 1_048_576]);
        for length in lengths {
            let mut source = package(true);
            let operation = &mut source.functions[0].body.as_mut().unwrap().operations[0];
            operation.attributes = vec![
                intent_row("first", &"a".repeat(length)),
                intent_row("second", "preserve following fields"),
                intent_row("third", &"b".repeat(length)),
            ];
            assert_historical_encoding(&source);
        }
        let mut source = package(false);
        let operations = &mut source.functions[0].body.as_mut().unwrap().operations;
        let operation = operations[0].clone();
        operations.resize(4096, operation);
        assert_historical_encoding(&source);
    }
}
