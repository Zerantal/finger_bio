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
    pub descriptor: Option<BinaryDescriptor>,
    pub directions: Vec<f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MetaFeatureMap {
    pub observations: Vec<MetaFeatureObservation>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MetaFeatureCluster {
    pub component: usize,
    pub cluster_id: usize,
    pub kind: MetaFeatureKind,
    pub x: f64,
    pub y: f64,
    pub angle: Option<f64>,
    pub confidence: f64,
    pub observation_count: usize,
    pub frame_count: usize,
    pub frames: Vec<usize>,
    pub topology_kind: Option<&'static str>,
    pub endpoint_class: Option<&'static str>,
    pub descriptor: Option<BinaryDescriptor>,
    pub directions: Vec<f64>,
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
                        .map(|angle| (angle + pose.angle).rem_euclid(std::f64::consts::TAU))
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
                        (endpoint.outward_direction + pose.angle).rem_euclid(std::f64::consts::TAU),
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

    /// Merge compatible observations into conservative meta-features.
    #[must_use]
    pub fn clusters(
        &self,
        position_radius: f64,
        descriptor_hamming: usize,
    ) -> Vec<MetaFeatureCluster> {
        let mut clusters = Vec::<MetaFeatureCluster>::new();
        for observation in &self.observations {
            // A boundary exit is a property of the frame crop, not a stable
            // fingerprint feature. Preserve it in `observations`, but never
            // promote it into the reusable merged meta-feature map.
            if observation.endpoint_class == Some("border_truncated") {
                continue;
            }
            let candidate = clusters.iter().position(|cluster| {
                cluster.component == observation.component
                    && cluster.kind == observation.kind
                    && cluster.topology_kind == observation.topology_kind
                    && cluster.endpoint_class == observation.endpoint_class
                    && (cluster.x - observation.x).hypot(cluster.y - observation.y)
                        <= position_radius
                    && descriptor_compatible(cluster, observation, descriptor_hamming)
            });
            if let Some(index) = candidate {
                let cluster = &mut clusters[index];
                let count = cluster.observation_count as f64;
                cluster.x = (cluster.x * count + observation.x) / (count + 1.0);
                cluster.y = (cluster.y * count + observation.y) / (count + 1.0);
                cluster.confidence = cluster.confidence.max(observation.confidence);
                if cluster.kind == MetaFeatureKind::Topology {
                    merge_direction_set(&mut cluster.directions, &observation.directions);
                } else if cluster.kind == MetaFeatureKind::Endpoint {
                    if let Some(angle) = observation.angle {
                        cluster.angle = Some(match cluster.angle {
                            Some(existing) => circular_mean(existing, angle),
                            None => angle,
                        });
                    }
                }
                cluster.observation_count += 1;
                if !cluster.frames.contains(&observation.frame) {
                    cluster.frames.push(observation.frame);
                    cluster.frames.sort_unstable();
                }
                cluster.frame_count = cluster.frames.len();
            } else {
                let cluster_id = clusters.len();
                clusters.push(MetaFeatureCluster {
                    component: observation.component,
                    cluster_id,
                    kind: observation.kind,
                    x: observation.x,
                    y: observation.y,
                    angle: observation.angle,
                    confidence: observation.confidence,
                    observation_count: 1,
                    frame_count: 1,
                    frames: vec![observation.frame],
                    topology_kind: observation.topology_kind,
                    endpoint_class: observation.endpoint_class,
                    descriptor: observation.descriptor.clone(),
                    directions: observation.directions.clone(),
                });
            }
        }
        clusters
    }
}

fn circular_mean(first: f64, second: f64) -> f64 {
    (first.sin() + second.sin())
        .atan2(first.cos() + second.cos())
        .rem_euclid(std::f64::consts::TAU)
}

fn angular_distance(first: f64, second: f64) -> f64 {
    (first - second + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI
}

fn merge_direction_set(existing: &mut [f64], incoming: &[f64]) {
    // Arm order is not semantically stable between frames. Match each incoming
    // arm to its nearest unused existing arm before averaging directions.
    let mut used = vec![false; existing.len()];
    for &direction in incoming {
        let Some((index, _)) = existing
            .iter()
            .enumerate()
            .filter(|(index, _)| !used[*index])
            .map(|(index, &candidate)| (index, angular_distance(candidate, direction).abs()))
            .min_by(|left, right| left.1.total_cmp(&right.1))
        else {
            break;
        };
        used[index] = true;
        existing[index] = circular_mean(existing[index], direction);
    }
}

fn descriptor_compatible(
    cluster: &MetaFeatureCluster,
    observation: &MetaFeatureObservation,
    max_hamming: usize,
) -> bool {
    if cluster.kind != MetaFeatureKind::Descriptor {
        return true;
    }
    cluster
        .descriptor
        .as_ref()
        .zip(observation.descriptor.as_ref())
        .is_some_and(|(left, right)| left.hamming_distance(right) <= max_hamming)
}
