//! Read-only feature observations projected into accepted-component space.
//!
//! This module deliberately performs no matching or promotion. It is a
//! provenance-preserving view of observations from frames that already have
//! accepted placement poses.

use crate::{
    BinaryDescriptor, Feature, MosaicEdge, RidgeTopologyEndpoint, RidgeTopologyEvent,
    SimilarityTransform, connected_components,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MetaFeatureKind {
    Descriptor,
    Topology,
    Endpoint,
}

impl MetaFeatureKind {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Descriptor => "descriptor",
            Self::Topology => "topology",
            Self::Endpoint => "endpoint",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MetaFeatureObservation {
    pub component: usize,
    pub frame: usize,
    pub source_index: usize,
    pub kind: MetaFeatureKind,
    pub x: f64,
    pub y: f64,
    pub angle: Option<f64>,
    pub confidence: f64,
    pub topology_kind: Option<&'static str>,
    pub endpoint_class: Option<&'static str>,
    pub directions: Vec<f64>,
    pub descriptor: Option<BinaryDescriptor>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MetaFeatureMap {
    pub observations: Vec<MetaFeatureObservation>,
}

impl MetaFeatureMap {
    /// Build observations only for frames with a pose in an accepted component.
    #[must_use]
    pub fn from_accepted_components(
        features: &[Vec<Feature>],
        topology: &[Vec<RidgeTopologyEvent>],
        endpoints: &[Vec<RidgeTopologyEndpoint>],
        poses: &[Option<SimilarityTransform>],
        edges: &[MosaicEdge],
    ) -> Self {
        let components = connected_components(features.len(), edges);
        let mut component_by_frame = vec![0; features.len()];
        for (component_index, component) in components.iter().enumerate() {
            if component.len() < 2 {
                continue;
            }
            for &frame in component {
                component_by_frame[frame] = component_index + 1;
            }
        }
        let mut observations = Vec::new();
        for frame in 0..features.len() {
            let (Some(pose), component) = (
                poses.get(frame).and_then(|pose| *pose),
                component_by_frame[frame],
            ) else {
                continue;
            };
            if component == 0 {
                continue;
            }
            for (source_index, feature) in features[frame].iter().enumerate() {
                let (x, y) = pose.transform_point(feature.x as f64, feature.y as f64);
                observations.push(MetaFeatureObservation {
                    component,
                    frame,
                    source_index,
                    kind: MetaFeatureKind::Descriptor,
                    x,
                    y,
                    angle: Some((feature.angle + pose.angle).rem_euclid(std::f64::consts::PI)),
                    confidence: feature.coherence.clamp(0.0, 1.0),
                    topology_kind: None,
                    endpoint_class: None,
                    directions: Vec::new(),
                    descriptor: Some(feature.descriptor.clone()),
                });
            }
            for (source_index, event) in topology.get(frame).into_iter().flatten().enumerate() {
                let (x, y) = pose.transform_point(event.x, event.y);
                observations.push(MetaFeatureObservation {
                    component,
                    frame,
                    source_index,
                    kind: MetaFeatureKind::Topology,
                    x,
                    y,
                    angle: event
                        .directions
                        .first()
                        .map(|angle| (angle + pose.angle).rem_euclid(std::f64::consts::PI)),
                    confidence: event.confidence.clamp(0.0, 1.0),
                    topology_kind: Some(match event.kind {
                        crate::RidgeTopologyKind::Ending => "ending",
                        crate::RidgeTopologyKind::Bifurcation => "bifurcation",
                        crate::RidgeTopologyKind::Spur => "spur",
                        crate::RidgeTopologyKind::Gap => "gap",
                    }),
                    endpoint_class: None,
                    directions: event
                        .directions
                        .iter()
                        .map(|angle| (angle + pose.angle).rem_euclid(std::f64::consts::PI))
                        .collect(),
                    descriptor: None,
                });
            }
            for (source_index, endpoint) in endpoints.get(frame).into_iter().flatten().enumerate() {
                let (x, y) = pose.transform_point(endpoint.x, endpoint.y);
                observations.push(MetaFeatureObservation {
                    component,
                    frame,
                    source_index,
                    kind: MetaFeatureKind::Endpoint,
                    x,
                    y,
                    angle: Some(
                        (endpoint.outward_direction + pose.angle).rem_euclid(std::f64::consts::PI),
                    ),
                    confidence: endpoint.confidence.clamp(0.0, 1.0),
                    topology_kind: None,
                    endpoint_class: Some(match endpoint.class {
                        crate::RidgeEndpointClass::Ordinary => "ordinary",
                        crate::RidgeEndpointClass::BorderTruncated => "border_truncated",
                        crate::RidgeEndpointClass::UncertaintyTruncated => "uncertainty_truncated",
                    }),
                    directions: Vec::new(),
                    descriptor: None,
                });
            }
        }
        Self { observations }
    }
}
