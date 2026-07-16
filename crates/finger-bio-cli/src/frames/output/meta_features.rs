use std::path::Path;

use finger_bio_core::{MetaFeatureMap, MosaicEdge, SimilarityTransform};

use super::*;

pub(in crate::frames) fn write_frame_meta_feature_map_csv(
    output_dir: &Path,
    frames: &[FrameInput],
    poses: &[Option<SimilarityTransform>],
    edges: &[MosaicEdge],
    topology_feature_source: TopologyFeatureSource,
) -> AppResult<()> {
    let topology = match topology_feature_source {
        TopologyFeatureSource::Legacy => frames
            .iter()
            .map(|frame| frame.topology.clone())
            .collect::<Vec<_>>(),
        TopologyFeatureSource::RidgeMap => frames
            .iter()
            .map(|frame| frame.ridgemap_topology.clone())
            .collect::<Vec<_>>(),
    };
    let endpoints = match topology_feature_source {
        TopologyFeatureSource::Legacy => frames
            .iter()
            .map(|frame| frame.topology_endpoints.clone())
            .collect::<Vec<_>>(),
        TopologyFeatureSource::RidgeMap => frames
            .iter()
            .map(|frame| frame.ridgemap_endpoints.clone())
            .collect::<Vec<_>>(),
    };
    let map = MetaFeatureMap::from_accepted_components(
        &frames
            .iter()
            .map(|frame| frame.features.clone())
            .collect::<Vec<_>>(),
        &topology,
        &endpoints,
        poses,
        edges,
    );
    let mut writer = csv::Writer::from_path(output_dir.join("meta-feature-map.csv"))?;
    writer.write_record([
        "component",
        "frame",
        "source_index",
        "kind",
        "x",
        "y",
        "angle_deg",
        "confidence",
        "topology_kind",
        "endpoint_class",
        "directions_deg",
        "descriptor_hex",
    ])?;
    for observation in map.observations {
        writer.write_record([
            observation.component.to_string(),
            observation.frame.to_string(),
            observation.source_index.to_string(),
            observation.kind.name().to_owned(),
            format!("{:.3}", observation.x),
            format!("{:.3}", observation.y),
            observation
                .angle
                .map_or_else(String::new, |angle| format!("{:.3}", angle.to_degrees())),
            format!("{:.4}", observation.confidence),
            observation.topology_kind.unwrap_or("").to_owned(),
            observation.endpoint_class.unwrap_or("").to_owned(),
            observation
                .directions
                .iter()
                .map(|angle| format!("{:.3}", angle.to_degrees()))
                .collect::<Vec<_>>()
                .join(";"),
            observation
                .descriptor
                .as_ref()
                .map_or_else(String::new, finger_bio_core::BinaryDescriptor::to_hex),
        ])?;
    }
    writer.flush()?;
    Ok(())
}
