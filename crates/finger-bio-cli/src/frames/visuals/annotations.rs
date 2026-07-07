use super::*;

pub(super) fn feature_annotations(features: &[Feature]) -> Vec<GalleryAnnotation> {
    features
        .iter()
        .map(|feature| GalleryAnnotation::Cross {
            x: feature.x as f64,
            y: feature.y as f64,
            color: [255, 196, 64],
            radius: 1.25,
            width: 2,
        })
        .collect()
}

pub(super) fn endpoint_annotations(endpoints: &[RidgeTopologyEndpoint]) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    for endpoint in endpoints {
        let color = match endpoint.class {
            RidgeEndpointClass::Ordinary => [34, 211, 238],
            RidgeEndpointClass::BorderTruncated => [96, 165, 250],
            RidgeEndpointClass::UncertaintyTruncated => [232, 121, 249],
        };
        annotations.push(GalleryAnnotation::Cross {
            x: endpoint.x,
            y: endpoint.y,
            color,
            radius: 1.5,
            width: 2,
        });
        annotations.push(GalleryAnnotation::Arrow {
            x0: endpoint.x,
            y0: endpoint.y,
            x1: endpoint.x + endpoint.outward_direction.cos() * 10.0,
            y1: endpoint.y + endpoint.outward_direction.sin() * 10.0,
            color,
            width: 3,
        });
    }
    annotations
}

pub(super) fn topology_annotations(events: &[RidgeTopologyEvent]) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    for event in events {
        let color = match event.kind {
            RidgeTopologyKind::Ending => [34, 211, 238],
            RidgeTopologyKind::Bifurcation => [244, 63, 94],
            RidgeTopologyKind::Gap => [74, 222, 128],
        };
        if let (Some(other_x), Some(other_y)) = (event.other_x, event.other_y) {
            annotations.push(GalleryAnnotation::Line {
                x0: event.x,
                y0: event.y,
                x1: other_x,
                y1: other_y,
                color,
                width: 2,
            });
        }
        for direction in &event.directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: event.x,
                y0: event.y,
                x1: event.x + direction.cos() * topology_direction_length(event.kind),
                y1: event.y + direction.sin() * topology_direction_length(event.kind),
                color,
                width: 3,
            });
        }
        annotations.push(GalleryAnnotation::Cross {
            x: event.x,
            y: event.y,
            color,
            radius: 2.0,
            width: 2,
        });
    }
    annotations
}

pub(super) fn soft_topology_annotations(events: &[SoftTopologyEvent]) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    for event in events {
        let color = match event.kind {
            SoftTopologyKind::Continuation => [74, 222, 128],
            SoftTopologyKind::Junction => [232, 121, 249],
            SoftTopologyKind::BranchAnomaly => [250, 204, 21],
        };
        if let (Some(other_x), Some(other_y)) = (event.other_x, event.other_y) {
            annotations.push(GalleryAnnotation::Line {
                x0: event.x,
                y0: event.y,
                x1: other_x,
                y1: other_y,
                color,
                width: 2,
            });
        }
        for direction in &event.directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: event.x,
                y0: event.y,
                x1: event.x + direction.cos() * soft_topology_direction_length(event.kind),
                y1: event.y + direction.sin() * soft_topology_direction_length(event.kind),
                color,
                width: 3,
            });
        }
        annotations.push(GalleryAnnotation::Cross {
            x: event.x,
            y: event.y,
            color,
            radius: 2.0,
            width: 2,
        });
    }
    annotations
}

pub(super) fn topology_candidate_annotations(
    candidates: &[RidgeTopologyEvent],
    rejections: &[TopologyJunctionRejection],
    accepted: &[RidgeTopologyEvent],
) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    for event in candidates {
        annotations.push(GalleryAnnotation::Cross {
            x: event.x,
            y: event.y,
            color: [251, 146, 60],
            radius: 3.0,
            width: 2,
        });
        for direction in &event.directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: event.x,
                y0: event.y,
                x1: event.x + direction.cos() * 10.0,
                y1: event.y + direction.sin() * 10.0,
                color: [251, 146, 60],
                width: 2,
            });
        }
    }
    for rejection in rejections {
        annotations.push(GalleryAnnotation::Cross {
            x: rejection.x,
            y: rejection.y,
            color: [249, 115, 22],
            radius: 2.5,
            width: 2,
        });
        for direction in &rejection.sustained_branch_directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: rejection.x,
                y0: rejection.y,
                x1: rejection.x + direction.cos() * 10.0,
                y1: rejection.y + direction.sin() * 10.0,
                color: [249, 115, 22],
                width: 2,
            });
        }
    }
    for event in accepted {
        let color = match event.kind {
            RidgeTopologyKind::Ending => [34, 211, 238],
            RidgeTopologyKind::Bifurcation => [244, 63, 94],
            RidgeTopologyKind::Gap => [74, 222, 128],
        };
        for direction in &event.directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: event.x,
                y0: event.y,
                x1: event.x + direction.cos() * topology_direction_length(event.kind),
                y1: event.y + direction.sin() * topology_direction_length(event.kind),
                color,
                width: 3,
            });
        }
        annotations.push(GalleryAnnotation::Cross {
            x: event.x,
            y: event.y,
            color,
            radius: 2.0,
            width: 2,
        });
    }
    annotations
}

fn topology_direction_length(kind: RidgeTopologyKind) -> f64 {
    match kind {
        RidgeTopologyKind::Ending => 10.0,
        RidgeTopologyKind::Bifurcation => 12.0,
        RidgeTopologyKind::Gap => 8.0,
    }
}

fn soft_topology_direction_length(kind: SoftTopologyKind) -> f64 {
    match kind {
        SoftTopologyKind::Continuation => 10.0,
        SoftTopologyKind::Junction | SoftTopologyKind::BranchAnomaly => 12.0,
    }
}

pub(super) fn topology_orientation_field_annotations(
    width: usize,
    height: usize,
    orientations: &[f64],
    coherence: &[f64],
) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    let step = 8;
    let half_length = 4.0;
    for y in (step / 2..height).step_by(step) {
        for x in (step / 2..width).step_by(step) {
            let index = y * width + x;
            if index >= orientations.len() || index >= coherence.len() || coherence[index] < 0.10 {
                continue;
            }
            let angle = orientations[index];
            annotations.push(GalleryAnnotation::Line {
                x0: x as f64 - angle.cos() * half_length,
                y0: y as f64 - angle.sin() * half_length,
                x1: x as f64 + angle.cos() * half_length,
                y1: y as f64 + angle.sin() * half_length,
                color: [34, 211, 238],
                width: 2,
            });
        }
    }
    annotations
}

pub(super) fn topology_anchor_descriptor_annotations(frame: &FrameInput) -> Vec<GalleryAnnotation> {
    let descriptors = frame_topology_anchor_descriptors(std::slice::from_ref(frame));
    let mut annotations = Vec::new();
    for descriptor in &descriptors {
        let anchor_color = match descriptor.kind {
            TopologyAnchorKind::Ending => [34, 211, 238],
            TopologyAnchorKind::Bifurcation => [244, 63, 94],
        };
        annotations.push(GalleryAnnotation::Cross {
            x: descriptor.x,
            y: descriptor.y,
            color: anchor_color,
            radius: 2.5,
            width: 3,
        });
        for direction in &descriptor.branch_directions {
            annotations.push(GalleryAnnotation::Arrow {
                x0: descriptor.x,
                y0: descriptor.y,
                x1: descriptor.x + direction.cos() * 12.0,
                y1: descriptor.y + direction.sin() * 12.0,
                color: anchor_color,
                width: 3,
            });
        }
        for cell in &descriptor.cells {
            if !cell.valid {
                continue;
            }
            let (sample_x, sample_y) = topology_anchor_sample_position(descriptor, cell);
            annotations.push(GalleryAnnotation::Cross {
                x: sample_x,
                y: sample_y,
                color: [74, 222, 128],
                radius: 0.8,
                width: 1,
            });
            let angle = descriptor.reference_direction + cell.relative_orientation;
            annotations.push(GalleryAnnotation::Line {
                x0: sample_x - angle.cos() * 3.0,
                y0: sample_y - angle.sin() * 3.0,
                x1: sample_x + angle.cos() * 3.0,
                y1: sample_y + angle.sin() * 3.0,
                color: [74, 222, 128],
                width: 2,
            });
        }
    }
    annotations
}

pub(super) fn ridge_course_vector_annotations(frame: &FrameInput) -> Vec<GalleryAnnotation> {
    let mut annotations = Vec::new();
    for sample in ridge_course_vectors(frame) {
        let half_length = 3.0;
        annotations.push(GalleryAnnotation::Line {
            x0: sample.x - sample.angle.cos() * half_length,
            y0: sample.y - sample.angle.sin() * half_length,
            x1: sample.x + sample.angle.cos() * half_length,
            y1: sample.y + sample.angle.sin() * half_length,
            color: [16, 185, 129],
            width: 2,
        });
        annotations.push(GalleryAnnotation::Cross {
            x: sample.x,
            y: sample.y,
            color: [250, 204, 21],
            radius: 0.6,
            width: 1,
        });
    }
    annotations
}
