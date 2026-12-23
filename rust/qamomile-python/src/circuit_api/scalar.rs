//! Read-only scalar views retain checked circuit, definition or predicate owners.
//!
//! Only requested Python fields are copied. No scalar DTO duplicates the native
//! arena, and child views remain valid after their producing wrapper is dropped.

use std::sync::Arc;

use pyo3::prelude::*;
use qamomile_compiler::{
    CircuitDefinition as NativeCircuitDefinition,
    CircuitDispatchPredicate as NativeCircuitDispatchPredicate, CircuitParameterPath,
    CircuitScalarAttribute as NativeCircuitScalarAttribute, CircuitScalarAttributeValue,
    CircuitScalarNode, CircuitScalarType, StaticCircuit as NativeStaticCircuit,
};

/// One typed structural component in a launch parameter path.
#[derive(Clone)]
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyclass)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pyclass(frozen, module = "qamomile._qamomile_native", skip_from_py_object)]
struct CircuitPathComponent {
    #[pyo3(get)]
    kind: String,
    #[pyo3(get)]
    index: Option<u64>,
    #[pyo3(get)]
    field: Option<String>,
}

/// One typed attribute on a native scalar DAG operation.
#[derive(Clone)]
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyclass)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pyclass(frozen, module = "qamomile._qamomile_native", skip_from_py_object)]
struct CircuitScalarAttribute {
    #[pyo3(get)]
    name: String,
    #[pyo3(get)]
    kind: String,
    #[pyo3(get)]
    int_value: Option<i64>,
    #[pyo3(get)]
    string_value: Option<String>,
    #[pyo3(get)]
    string_values: Vec<String>,
}

/// The immutable native producer whose arena a scalar view borrows.
#[derive(Clone)]
pub(super) enum ScalarSource {
    Circuit(Arc<NativeStaticCircuit>),
    Definition(NativeCircuitDefinition),
    Predicate(Arc<NativeCircuitDispatchPredicate>),
}

impl ScalarSource {
    fn nodes(&self) -> &[CircuitScalarNode] {
        match self {
            Self::Circuit(owner) => owner.scalars(),
            Self::Definition(owner) => owner.scalars(),
            Self::Predicate(owner) => owner.scalars(),
        }
    }

    pub(super) fn project(&self) -> Vec<CircuitScalar> {
        (0..self.nodes().len())
            .map(|index| CircuitScalar {
                source: self.clone(),
                index,
            })
            .collect()
    }
}

/// One node from the native circuit's hash-consed scalar DAG.
#[derive(Clone)]
#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pyclass)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pyclass(frozen, module = "qamomile._qamomile_native", skip_from_py_object)]
pub(super) struct CircuitScalar {
    source: ScalarSource,
    index: usize,
}

impl CircuitScalar {
    fn node(&self) -> &CircuitScalarNode {
        &self.source.nodes()[self.index]
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen::derive::gen_stub_pymethods)]
#[pymethods]
impl CircuitScalar {
    #[getter]
    fn kind(&self) -> &'static str {
        match self.node() {
            CircuitScalarNode::CurrentShot => "current_shot",
            CircuitScalarNode::HiddenBinding(_) => "hidden_binding",
            CircuitScalarNode::Indexed { .. } => "indexed",
            CircuitScalarNode::Bool(_) => "bool",
            CircuitScalarNode::Int(_) => "int",
            CircuitScalarNode::RealBits(_) => "real",
            CircuitScalarNode::Measurement(_) => "measurement",
            CircuitScalarNode::LoopIndex(_) => "loop_index",
            CircuitScalarNode::CallValue { .. } => "call_value",
            CircuitScalarNode::Parameter { .. } => "parameter",
            CircuitScalarNode::Apply { .. } => "apply",
        }
    }

    #[getter]
    fn scalar_type(&self) -> &'static str {
        circuit_scalar_type_name(self.node().scalar_type())
    }

    #[getter]
    fn bool_value(&self) -> Option<bool> {
        match self.node() {
            CircuitScalarNode::Bool(value) => Some(*value),
            _ => None,
        }
    }

    #[getter]
    fn int_value(&self) -> Option<i64> {
        match self.node() {
            CircuitScalarNode::Int(value) => Some(*value),
            CircuitScalarNode::HiddenBinding(index) | CircuitScalarNode::LoopIndex(index) => {
                Some(i64::from(*index))
            }
            _ => None,
        }
    }

    #[getter]
    fn real_value(&self) -> Option<f64> {
        match self.node() {
            CircuitScalarNode::RealBits(bits) => Some(f64::from_bits(*bits)),
            _ => None,
        }
    }

    #[getter]
    fn measurement_index(&self) -> Option<u64> {
        match self.node() {
            CircuitScalarNode::Measurement(index) => Some(*index),
            _ => None,
        }
    }

    #[getter]
    fn call_index(&self) -> Option<u64> {
        match self.node() {
            CircuitScalarNode::CallValue { index, .. } => Some(*index),
            _ => None,
        }
    }

    #[getter]
    fn name(&self) -> Option<&str> {
        match self.node() {
            CircuitScalarNode::Parameter { name, .. } => Some(name),
            _ => None,
        }
    }

    #[getter]
    fn path(&self) -> Vec<CircuitPathComponent> {
        let CircuitScalarNode::Parameter { path, .. } = self.node() else {
            return Vec::new();
        };
        path.iter()
            .map(|component| match component {
                CircuitParameterPath::Index(index) => CircuitPathComponent {
                    kind: "index".to_owned(),
                    index: Some(*index),
                    field: None,
                },
                CircuitParameterPath::Field(field) => CircuitPathComponent {
                    kind: "field".to_owned(),
                    index: None,
                    field: Some(field.clone()),
                },
            })
            .collect()
    }

    #[getter]
    fn opcode(&self) -> Option<&str> {
        match self.node() {
            CircuitScalarNode::Apply { opcode, .. } => Some(opcode),
            _ => None,
        }
    }

    #[getter]
    fn attributes(&self) -> Vec<CircuitScalarAttribute> {
        match self.node() {
            CircuitScalarNode::Apply { attributes, .. } => {
                attributes.iter().map(circuit_scalar_attribute).collect()
            }
            _ => Vec::new(),
        }
    }

    #[getter]
    fn operands(&self) -> Vec<u32> {
        match self.node() {
            CircuitScalarNode::Indexed {
                index, elements, ..
            } => std::iter::once(index.index())
                .chain(elements.iter().map(|id| id.index()))
                .collect(),
            CircuitScalarNode::Apply { operands, .. } => {
                operands.iter().map(|id| id.index()).collect()
            }
            _ => Vec::new(),
        }
    }
}

pub(super) const fn circuit_scalar_type_name(scalar_type: CircuitScalarType) -> &'static str {
    match scalar_type {
        CircuitScalarType::Bool => "Bool",
        CircuitScalarType::Int => "Int",
        CircuitScalarType::Real => "Real",
    }
}

fn circuit_scalar_attribute(attribute: &NativeCircuitScalarAttribute) -> CircuitScalarAttribute {
    let (kind, int_value, string_value, string_values) = match attribute.value() {
        CircuitScalarAttributeValue::Int(value) => {
            ("int".to_owned(), Some(*value), None, Vec::new())
        }
        CircuitScalarAttributeValue::String(value) => {
            ("string".to_owned(), None, Some(value.clone()), Vec::new())
        }
        CircuitScalarAttributeValue::Strings(values) => {
            ("strings".to_owned(), None, None, values.to_vec())
        }
    };
    CircuitScalarAttribute {
        name: attribute.name().to_owned(),
        kind,
        int_value,
        string_value,
        string_values,
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<CircuitPathComponent>()?;
    module.add_class::<CircuitScalarAttribute>()?;
    module.add_class::<CircuitScalar>()?;
    Ok(())
}
