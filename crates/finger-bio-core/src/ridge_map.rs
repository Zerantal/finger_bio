//! Domain model for ridge-course topology.
//!
//! The existing topology pipeline still emits legacy endpoint, bifurcation, and
//! soft-topology event lists. This module provides the graph-shaped model those
//! events can be derived from over time: ordered ridge courses connected through
//! typed nodes, with explicit provenance for observed, extended, interpolated,
//! and projected ridge evidence.

use std::collections::HashMap;

/// Stable identifier for a node in a [`RidgeMap`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct RidgeNodeId(pub u32);

/// Stable identifier for a ridge course in a [`RidgeMap`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct RidgeCourseId(pub u32);

/// Floating-point image-space point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RidgePoint {
    pub x: f64,
    pub y: f64,
}

impl RidgePoint {
    #[must_use]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[must_use]
    pub fn distance_to(self, other: Self) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        dx.hypot(dy)
    }
}

/// Significant point where ridge courses begin, end, meet, or leave the frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RidgeNodeKind {
    /// Ordinary ridge termination inside the foreground.
    Endpoint,
    /// Three or more ridge courses meet or diverge.
    Junction,
    /// Ridge course is clipped by the frame boundary.
    BoundaryExit,
    /// Anchor inserted to connect an inferred/interpolated course.
    InterpolationAnchor,
    /// Anchor inserted for a projected course supported by raster evidence.
    ProjectionAnchor,
}

/// Side of the image where a course exits, when known.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RidgeBoundarySide {
    Top,
    Right,
    Bottom,
    Left,
}

/// How a ridge course was obtained.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RidgeCourseKind {
    /// The course survived binarization and thinning directly.
    ObservedSkeleton,
    /// The course bridges a small gap using image/topology support.
    InterpolatedGap,
}

/// Whether a course should participate in topology decisions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RidgeTopologyRole {
    /// Stable evidence that may generate hard topology events.
    Core,
    /// Strong supporting evidence, but not sufficient for hard topology alone.
    Candidate,
    /// Retained for diagnostics/visualization, not for matching decisions.
    Excluded,
}

/// Optional raster/support evidence attached to a course.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RidgeCourseEvidence {
    pub mean_contrast: Option<f64>,
    pub mean_width: Option<f64>,
    pub mean_contact: Option<f64>,
    pub foreground_confidence: Option<f64>,
    /// Number of source binary/skeleton pixels that directly support the course.
    pub support_pixel_count: usize,
    /// Fraction of the course length that was inferred rather than directly
    /// observed. `0.0` means fully observed; `1.0` means fully inferred.
    pub inferred_fraction: f64,
    /// Per-polyline-sample provenance. `true` means the corresponding sample
    /// was inferred/projected/extended rather than present in the directly
    /// observed skeleton. This is primarily diagnostic; course-level kind/role
    /// remains the coarse decision.
    pub sample_inferred: Vec<bool>,
}

/// A significant graph node in image coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct RidgeNode {
    pub id: RidgeNodeId,
    pub kind: RidgeNodeKind,
    pub position: RidgePoint,
    pub confidence: f64,
    pub boundary_side: Option<RidgeBoundarySide>,
}

/// Ordered ridge centreline/course between two graph nodes.
#[derive(Clone, Debug, PartialEq)]
pub struct RidgeCourse {
    pub id: RidgeCourseId,
    pub from: RidgeNodeId,
    pub to: RidgeNodeId,
    /// Ordered image-space samples along the ridge centreline/course.
    pub polyline: Vec<RidgePoint>,
    pub kind: RidgeCourseKind,
    pub topology_role: RidgeTopologyRole,
    pub confidence: f64,
    pub evidence: RidgeCourseEvidence,
}

/// Tangent measured by walking a ridge course away from one graph node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RidgeCourseTangent {
    pub course_id: RidgeCourseId,
    /// Direction in image coordinates, away from the queried graph node.
    pub direction: f64,
    /// Arclength actually available for the fit/walk, capped by the requested
    /// target distance.
    pub traced_length: f64,
    /// Length-derived confidence. `1.0` means the requested target distance was
    /// available; shorter arms scale down linearly.
    pub confidence: f64,
}

impl RidgeCourse {
    /// Approximate arclength of the course polyline in pixels.
    #[must_use]
    pub fn length(&self) -> f64 {
        self.polyline
            .windows(2)
            .map(|points| points[0].distance_to(points[1]))
            .sum()
    }

    /// Direction from the first to the last polyline sample.
    #[must_use]
    pub fn chord_direction(&self) -> Option<f64> {
        let first = self.polyline.first()?;
        let last = self.polyline.last()?;
        Some((last.y - first.y).atan2(last.x - first.x))
    }

    /// Direction near one end of the course, using up to `max_distance` pixels
    /// of arclength when possible.
    #[must_use]
    pub fn tangent_from_start(&self, from_start: bool, max_distance: f64) -> Option<f64> {
        self.tangent_measurement_from_start(from_start, max_distance)
            .map(|measurement| measurement.direction)
    }

    /// Direction and length near one end of the course, using up to
    /// `max_distance` pixels of arclength when possible.
    #[must_use]
    pub fn tangent_measurement_from_start(
        &self,
        from_start: bool,
        max_distance: f64,
    ) -> Option<RidgeCourseTangent> {
        if self.polyline.len() < 2 {
            return None;
        }
        let samples: Vec<RidgePoint> = if from_start {
            self.polyline.clone()
        } else {
            self.polyline.iter().rev().copied().collect()
        };
        let origin = samples[0];
        let mut total = 0.0;
        let mut endpoint = samples[1];
        for pair in samples.windows(2) {
            let step = pair[0].distance_to(pair[1]);
            total += step;
            endpoint = pair[1];
            if total >= max_distance {
                break;
            }
        }
        let traced_length = total.min(max_distance.max(0.0));
        Some(RidgeCourseTangent {
            course_id: self.id,
            direction: (endpoint.y - origin.y).atan2(endpoint.x - origin.x),
            traced_length,
            confidence: if max_distance <= f64::EPSILON {
                1.0
            } else {
                (traced_length / max_distance).clamp(0.0, 1.0)
            },
        })
    }

    /// Direction and confidence for the course arm leaving `node_id`.
    #[must_use]
    pub fn tangent_from_node(
        &self,
        node_id: RidgeNodeId,
        max_distance: f64,
    ) -> Option<RidgeCourseTangent> {
        if self.from == node_id {
            self.tangent_measurement_from_start(true, max_distance)
        } else if self.to == node_id {
            self.tangent_measurement_from_start(false, max_distance)
        } else {
            None
        }
    }

    #[must_use]
    pub const fn participates_in_hard_topology(&self) -> bool {
        matches!(self.topology_role, RidgeTopologyRole::Core)
    }

    #[must_use]
    pub const fn is_inferred(&self) -> bool {
        matches!(self.kind, RidgeCourseKind::InterpolatedGap)
    }
}

/// Canonical graph-shaped representation of ridge courses extracted from a
/// frame/patch.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RidgeMap {
    pub nodes: Vec<RidgeNode>,
    pub courses: Vec<RidgeCourse>,
}

impl RidgeMap {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            courses: Vec::new(),
        }
    }

    pub fn add_node(
        &mut self,
        kind: RidgeNodeKind,
        position: RidgePoint,
        confidence: f64,
        boundary_side: Option<RidgeBoundarySide>,
    ) -> RidgeNodeId {
        let id = RidgeNodeId(self.nodes.len() as u32);
        self.nodes.push(RidgeNode {
            id,
            kind,
            position,
            confidence,
            boundary_side,
        });
        id
    }

    pub fn add_course(
        &mut self,
        from: RidgeNodeId,
        to: RidgeNodeId,
        polyline: Vec<RidgePoint>,
        kind: RidgeCourseKind,
        topology_role: RidgeTopologyRole,
        confidence: f64,
        evidence: RidgeCourseEvidence,
    ) -> RidgeCourseId {
        let id = RidgeCourseId(self.courses.len() as u32);
        self.courses.push(RidgeCourse {
            id,
            from,
            to,
            polyline,
            kind,
            topology_role,
            confidence,
            evidence,
        });
        id
    }

    #[must_use]
    pub fn node(&self, id: RidgeNodeId) -> Option<&RidgeNode> {
        self.nodes.get(id.0 as usize).filter(|node| node.id == id)
    }

    #[must_use]
    pub fn course(&self, id: RidgeCourseId) -> Option<&RidgeCourse> {
        self.courses
            .get(id.0 as usize)
            .filter(|course| course.id == id)
    }

    #[must_use]
    pub fn incident_courses(&self, node_id: RidgeNodeId) -> Vec<&RidgeCourse> {
        self.courses
            .iter()
            .filter(|course| course.from == node_id || course.to == node_id)
            .collect()
    }

    #[must_use]
    pub fn hard_topology_degree(&self, node_id: RidgeNodeId) -> usize {
        self.courses
            .iter()
            .filter(|course| {
                course.participates_in_hard_topology()
                    && (course.from == node_id || course.to == node_id)
            })
            .count()
    }

    /// Build an adjacency map suitable for traversal algorithms without making
    /// a third-party graph crate part of the public storage model.
    #[must_use]
    pub fn adjacency(&self) -> HashMap<RidgeNodeId, Vec<(RidgeCourseId, RidgeNodeId)>> {
        let mut adjacency: HashMap<RidgeNodeId, Vec<(RidgeCourseId, RidgeNodeId)>> = HashMap::new();
        for course in &self.courses {
            adjacency
                .entry(course.from)
                .or_default()
                .push((course.id, course.to));
            adjacency
                .entry(course.to)
                .or_default()
                .push((course.id, course.from));
        }
        adjacency
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn course_length_and_tangent_use_ordered_polyline() {
        let course = RidgeCourse {
            id: RidgeCourseId(0),
            from: RidgeNodeId(0),
            to: RidgeNodeId(1),
            polyline: vec![
                RidgePoint::new(0.0, 0.0),
                RidgePoint::new(3.0, 4.0),
                RidgePoint::new(6.0, 4.0),
            ],
            kind: RidgeCourseKind::ObservedSkeleton,
            topology_role: RidgeTopologyRole::Core,
            confidence: 1.0,
            evidence: RidgeCourseEvidence::default(),
        };
        assert_eq!(course.length(), 8.0);
        assert_eq!(
            course.tangent_from_start(true, 4.0),
            Some((4.0_f64).atan2(3.0))
        );
        assert_eq!(
            course.tangent_from_start(false, 2.0),
            Some(std::f64::consts::PI)
        );
        let tangent = course.tangent_from_node(RidgeNodeId(0), 4.0).unwrap();
        assert_eq!(tangent.course_id, RidgeCourseId(0));
        assert_eq!(tangent.direction, (4.0_f64).atan2(3.0));
        assert_eq!(tangent.traced_length, 5.0_f64.min(4.0));
        assert_eq!(tangent.confidence, 1.0);

        let short_tangent = course.tangent_from_node(RidgeNodeId(0), 10.0).unwrap();
        assert_eq!(short_tangent.direction, (4.0_f64).atan2(6.0));
        assert!((short_tangent.confidence - 0.8).abs() < 1.0e-9);
    }

    #[test]
    fn hard_degree_ignores_candidate_courses() {
        let mut map = RidgeMap::new();
        let node = map.add_node(
            RidgeNodeKind::Junction,
            RidgePoint::new(10.0, 10.0),
            0.9,
            None,
        );
        let a = map.add_node(
            RidgeNodeKind::Endpoint,
            RidgePoint::new(0.0, 10.0),
            0.9,
            None,
        );
        let b = map.add_node(
            RidgeNodeKind::Endpoint,
            RidgePoint::new(20.0, 10.0),
            0.9,
            None,
        );
        let c = map.add_node(
            RidgeNodeKind::ProjectionAnchor,
            RidgePoint::new(10.0, 20.0),
            0.5,
            None,
        );
        map.add_course(
            node,
            a,
            vec![RidgePoint::new(10.0, 10.0), RidgePoint::new(0.0, 10.0)],
            RidgeCourseKind::ObservedSkeleton,
            RidgeTopologyRole::Core,
            0.9,
            RidgeCourseEvidence::default(),
        );
        map.add_course(
            node,
            b,
            vec![RidgePoint::new(10.0, 10.0), RidgePoint::new(20.0, 10.0)],
            RidgeCourseKind::ObservedSkeleton,
            RidgeTopologyRole::Core,
            0.9,
            RidgeCourseEvidence::default(),
        );
        map.add_course(
            node,
            c,
            vec![RidgePoint::new(10.0, 10.0), RidgePoint::new(10.0, 20.0)],
            RidgeCourseKind::InterpolatedGap,
            RidgeTopologyRole::Candidate,
            0.5,
            RidgeCourseEvidence::default(),
        );
        assert_eq!(map.incident_courses(node).len(), 3);
        assert_eq!(map.hard_topology_degree(node), 2);
    }
}
